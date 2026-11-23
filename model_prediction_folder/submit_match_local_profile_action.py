import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit


TRAIN_PATH = "data/train.csv"
THREADS = 8
SPARSE_CONTEXT_RATE = 0.15

# 현재 baseline과 같은 입력 피처
BASE_FEATURES = [
    "sex",
    "numberGame",
    "strikeNumber",
    "scoreSelf",
    "scoreOther",
    "gamePlayerId",
    "gamePlayerOtherId",
    "strikeId",
    "handId",
    "strengthId",
    "spinId",
    "pointId",
    "actionId",
    "positionId",
]

CATEGORICAL_FEATURES = [
    "sex",
    "gamePlayerId",
    "gamePlayerOtherId",
    "strikeId",
    "handId",
    "strengthId",
    "spinId",
    "pointId",
    "actionId",
    "positionId",
]

# 같은 경기 profile의 관측 수가 작을 때 global profile 쪽으로 당기는 강도
LOCAL_SMOOTHING = 20.0
GLOBAL_SMOOTHING = 30.0


def count_table(source, keys, prefix, action_classes):
    """keys별 actionId 빈도를 wide table로 변환."""
    table = (
        source.groupby(keys + ["actionId"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=action_classes, fill_value=0)
        .astype(float)
    )
    table.columns = [f"{prefix}_{action}" for action in action_classes]
    return table.reset_index()


def build_safe_profiles(examples, source_raw, action_classes):
    """
    각 예측 행에서 '현재 rally 전체'를 profile 집계에서 제외한다.
    따라서 현재 맞히려는 다음 action이 profile에 들어가지 않는다.
    """
    source = source_raw[
        ["rally_uid", "match", "gamePlayerId", "actionId"]
    ].copy()
    source["actionId"] = source["actionId"].astype(int)

    # 예측해야 할 다음 타격자는 현재 행의 상대 선수
    frame = examples[
        ["rally_uid", "match", "gamePlayerOtherId"]
    ].copy().reset_index(drop=True)
    frame["_row"] = np.arange(len(frame))
    frame["target_player"] = frame["gamePlayerOtherId"]

    # 전체 선수 profile
    global_total = count_table(
        source, ["gamePlayerId"], "global_total", action_classes
    )

    # 현재 rally 안에서 target player가 친 타격 수
    rally_total = count_table(
        source, ["rally_uid", "gamePlayerId"], "rally_total", action_classes
    )

    # 같은 match 안에서 target player가 친 타격 수
    local_total = count_table(
        source, ["match", "gamePlayerId"], "local_total", action_classes
    )

    frame = frame.merge(
        global_total,
        left_on="target_player",
        right_on="gamePlayerId",
        how="left",
    ).drop(columns=["gamePlayerId"])

    frame = frame.merge(
        rally_total,
        left_on=["rally_uid", "target_player"],
        right_on=["rally_uid", "gamePlayerId"],
        how="left",
    ).drop(columns=["gamePlayerId"])

    frame = frame.merge(
        local_total,
        left_on=["match", "target_player"],
        right_on=["match", "gamePlayerId"],
        how="left",
    ).drop(columns=["gamePlayerId"])

    global_cols = [f"global_total_{a}" for a in action_classes]
    rally_cols = [f"rally_total_{a}" for a in action_classes]
    local_cols = [f"local_total_{a}" for a in action_classes]

    frame[global_cols] = frame[global_cols].fillna(0.0)
    frame[rally_cols] = frame[rally_cols].fillna(0.0)
    frame[local_cols] = frame[local_cols].fillna(0.0)

    # 현재 rally 전체를 빼서, target 자체가 profile에 들어가는 것을 막는다.
    global_counts = (
        frame[global_cols].to_numpy()
        - frame[rally_cols].to_numpy()
    ).clip(min=0.0)

    local_counts = (
        frame[local_cols].to_numpy()
        - frame[rally_cols].to_numpy()
    ).clip(min=0.0)

    global_support = global_counts.sum(axis=1)
    local_support = local_counts.sum(axis=1)

    # 전체 source의 action 분포: 완전히 새 선수의 기본 prior
    prior = (
        source["actionId"]
        .value_counts()
        .reindex(action_classes, fill_value=0)
        .to_numpy(dtype=float)
    )
    prior = prior / prior.sum()

    # 선수 전체 profile
    global_rate = (
        global_counts + GLOBAL_SMOOTHING * prior
    ) / (global_support[:, None] + GLOBAL_SMOOTHING)

    # 같은 match profile. 표본이 적으면 global profile에 수렴.
    local_rate = (
        local_counts + LOCAL_SMOOTHING * global_rate
    ) / (local_support[:, None] + LOCAL_SMOOTHING)

    result = pd.DataFrame(index=np.arange(len(frame)))

    for i, action in enumerate(action_classes):
        result[f"global_action_rate_{action}"] = global_rate[:, i]
        result[f"match_action_rate_{action}"] = local_rate[:, i]

    result["global_profile_support"] = global_support
    result["match_profile_support"] = local_support

    return result


def make_model_input(examples, profiles, use_match_profile):
    x = examples[BASE_FEATURES].copy().reset_index(drop=True)

    for column in CATEGORICAL_FEATURES:
        x[column] = x[column].astype("string").fillna("MISSING").astype(str)

    global_cols = [
        column for column in profiles.columns
        if column.startswith("global_action_rate_")
    ]

    x = pd.concat(
        [x, profiles[global_cols + ["global_profile_support"]]],
        axis=1,
    )

    if use_match_profile:
        local_cols = [
            column for column in profiles.columns
            if column.startswith("match_action_rate_")
        ]
        x = pd.concat(
            [x, profiles[local_cols + ["match_profile_support"]]],
            axis=1,
        )

    return x


def train_action_model(x_train, y_train):
    model = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=300,
        depth=6,
        learning_rate=0.1,
        l2_leaf_reg=3,
        random_strength=1,
        auto_class_weights="SqrtBalanced",
        random_seed=42,
        thread_count=THREADS,
        verbose=100,
        allow_writing_files=False,
    )

    model.fit(
        x_train,
        y_train,
        cat_features=[c for c in CATEGORICAL_FEATURES if c in x_train.columns],
    )
    return model


def sample_visible_rows(raw_part, fraction, seed):
    """
    실제 test처럼 match 내부의 일부 공개 타격만 남긴다.
    profile 생성용이며, target label은 사용하지 않는다.
    """
    rng = np.random.default_rng(seed)
    pieces = []

    for _, group in raw_part.groupby("match", sort=False):
        n = max(1, int(round(len(group) * fraction)))
        chosen_index = rng.choice(
            group.index.to_numpy(),
            size=n,
            replace=False,
        )
        pieces.append(group.loc[chosen_index])

    return pd.concat(pieces, axis=0).copy()


def evaluate_one_seed(raw, examples, action_classes, seed):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=seed,
    )

    train_idx, valid_idx = next(
        splitter.split(examples, groups=examples["match"])
    )

    train_examples = examples.iloc[train_idx].copy()
    valid_examples = examples.iloc[valid_idx].copy()

    train_matches = set(train_examples["match"])
    valid_matches = set(valid_examples["match"])

    train_raw_full = raw[raw["match"].isin(train_matches)].copy()
    valid_raw_full = raw[raw["match"].isin(valid_matches)].copy()

    # 실제 test와 비슷한 수준의 경기 내 관측량만 profile에 사용
    train_raw = sample_visible_rows(
        train_raw_full,
        SPARSE_CONTEXT_RATE,
        seed=10_000 + seed,
    )
    valid_raw = sample_visible_rows(
        valid_raw_full,
        SPARSE_CONTEXT_RATE,
        seed=20_000 + seed,
    )
    
    print("\n" + "=" * 70)
    print(f"seed {seed} 검증")
    print("=" * 70)
    print("학습 예제 수:", len(train_examples))
    print("검증 예제 수:", len(valid_examples))
    print("검증 rally 수:", valid_examples["rally_uid"].nunique())

    train_profiles = build_safe_profiles(
        train_examples, train_raw, action_classes
    )
    valid_profiles = build_safe_profiles(
        valid_examples, valid_raw, action_classes
    )

    print(
        "검증 다음 선수의 match profile 관측 타격 수 중앙값:",
        round(valid_profiles["match_profile_support"].median(), 1),
    )
    print(
        "검증에서 10타 이상 profile 비율:",
        f"{(valid_profiles['match_profile_support'] >= 10).mean():.1%}",
    )

    y_train = train_examples["target_actionId"].astype(int)
    y_valid = valid_examples["target_actionId"].astype(int)

    # A: global 선수 profile만
    print("\n학습 중: global 선수 profile action 모델")
    x_train_global = make_model_input(
        train_examples, train_profiles, use_match_profile=False
    )
    x_valid_global = make_model_input(
        valid_examples, valid_profiles, use_match_profile=False
    )

    global_model = train_action_model(x_train_global, y_train)
    global_pred = global_model.predict(x_valid_global).reshape(-1).astype(int)
    global_f1 = f1_score(y_valid, global_pred, average="macro", zero_division=0)

    # B: global + 같은 경기 선수 profile
    print("\n학습 중: global + match-local 선수 profile action 모델")
    x_train_local = make_model_input(
        train_examples, train_profiles, use_match_profile=True
    )
    x_valid_local = make_model_input(
        valid_examples, valid_profiles, use_match_profile=True
    )

    local_model = train_action_model(x_train_local, y_train)
    local_pred = local_model.predict(x_valid_local).reshape(-1).astype(int)
    local_f1 = f1_score(y_valid, local_pred, average="macro", zero_division=0)

    return {
        "seed": seed,
        "global_profile_f1": global_f1,
        "match_local_profile_f1": local_f1,
        "change": local_f1 - global_f1,
    }


def main():
    base_submission_path = (
        "outputs/submission_history075_future_score_075.csv"
    )
    output_path = (
        "outputs/submission_match_local_action_future075.csv"
    )

    print("사용 스레드 수:", THREADS)

    raw = pd.read_csv(TRAIN_PATH).sort_values(
        ["rally_uid", "strikeNumber"]
    ).copy()

    test = pd.read_csv("data/test.csv").sort_values(
        ["rally_uid", "strikeNumber"]
    ).copy()

    raw["actionId"] = raw["actionId"].astype(int)
    test["actionId"] = test["actionId"].astype(int)

    action_classes = sorted(raw["actionId"].unique())

    # 모든 train rally의 현재 타격 → 다음 action 정답
    examples = raw.copy()
    examples["target_actionId"] = (
        examples.groupby("rally_uid")["actionId"].shift(-1)
    )
    examples = examples.dropna(subset=["target_actionId"]).copy()
    examples["target_actionId"] = examples["target_actionId"].astype(int)

    # 실제 test의 관측량과 비슷하도록 train 내 profile 원천을 15%만 사용
    sparse_train_context = sample_visible_rows(
        raw,
        SPARSE_CONTEXT_RATE,
        seed=20261109,
    )

    print("학습 예제 수:", len(examples))
    print("profile용 관측 train 타격 수:", len(sparse_train_context))

    print("\n학습용 global + match-local 선수 profile 생성 중")
    train_profiles = build_safe_profiles(
        examples,
        sparse_train_context,
        action_classes,
    )

    x_train = make_model_input(
        examples,
        train_profiles,
        use_match_profile=True,
    )
    y_train = examples["target_actionId"].astype(int)

    print("\n학습 중: match-local 선수 profile action 모델")
    action_model = train_action_model(x_train, y_train)

    # 실제 제출 대상: rally별 마지막 공개 타격
    submit_rows = test.groupby(
        "rally_uid",
        group_keys=False,
    ).tail(1).copy()

    print("\n실제 test profile 생성 중")
    test_profiles = build_safe_profiles(
        submit_rows,
        test,
        action_classes,
    )

    print(
        "test 다음 선수 match profile 중앙값:",
        round(test_profiles["match_profile_support"].median(), 1),
    )
    print(
        "test에서 10타 이상 profile 비율:",
        f"{(test_profiles['match_profile_support'] >= 10).mean():.1%}",
    )

    x_test = make_model_input(
        submit_rows,
        test_profiles,
        use_match_profile=True,
    )

    action_pred = (
        action_model.predict(x_test)
        .reshape(-1)
        .astype(int)
    )

    new_action = pd.DataFrame(
        {
            "rally_uid": submit_rows["rally_uid"].to_numpy(),
            "actionId": action_pred,
        }
    )

    # 현재 최고 파일의 pointId와 future-score outcome 확률을 유지
    base = pd.read_csv(base_submission_path)

    output = (
        base.drop(columns=["actionId"])
        .merge(new_action, on="rally_uid", how="left")
    )

    output = output[
        ["rally_uid", "actionId", "pointId", "serverGetPoint"]
    ]

    assert len(output) == len(base)
    assert output["actionId"].notna().all()
    assert output["rally_uid"].is_unique

    output["actionId"] = output["actionId"].astype(int)
    output.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("제출 파일 생성 완료:", output_path)
    print("actionId: match-local player profile 모델")
    print("pointId: 기존 최고 제출 유지")
    print("serverGetPoint: future-score 75% 유지")
    print(output.head().to_string(index=False))
    print("제출 행 수:", len(output))


if __name__ == "__main__":
    main()