from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score


DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

THREAD_COUNT = 8
SEEDS = [123, 42]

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

BASE_CATEGORICAL = [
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

HISTORY_BASE_COLUMNS = [
    "strikeId",
    "handId",
    "strengthId",
    "spinId",
    "pointId",
    "actionId",
    "positionId",
]

HISTORY_COLUMNS = [
    f"prev_{lag}_{column}"
    for lag in [1, 2]
    for column in HISTORY_BASE_COLUMNS
]

PROFILE_SMOOTHING = 15


def make_history_examples(raw):
    """각 현재 타격 → 다음 타격 actionId 예제, 그리고 직전 2타 정보 생성"""
    ordered = raw.sort_values(["rally_uid", "strikeNumber"]).copy()
    grouped = ordered.groupby("rally_uid", sort=False)

    for lag in [1, 2]:
        for column in HISTORY_BASE_COLUMNS:
            ordered[f"prev_{lag}_{column}"] = grouped[column].shift(lag)

    ordered["target_actionId"] = grouped["actionId"].shift(-1)

    examples = ordered.dropna(subset=["target_actionId"]).copy()
    examples["target_actionId"] = examples["target_actionId"].astype(int)

    return examples


def select_one_third_of_rallies(raw, seed):
    """
    실제 test처럼 게임별 랠리의 약 1/3만 관측되는 상황을 만듦.
    선택은 rally_id 순서에서 3개마다 하나를 뽑는다.
    """
    rng = np.random.default_rng(seed)

    rally_info = raw[
        ["rally_uid", "match", "numberGame", "rally_id"]
    ].drop_duplicates()

    selected_uids = []

    for _, game_rallies in rally_info.groupby(
        ["match", "numberGame"],
        sort=False,
    ):
        game_rallies = game_rallies.sort_values(
            ["rally_id", "rally_uid"]
        ).reset_index(drop=True)

        offset = int(rng.integers(0, 3))
        picked = game_rallies.iloc[offset::3]

        if len(picked) == 0:
            picked = game_rallies.iloc[[0]]

        selected_uids.extend(picked["rally_uid"].tolist())

    return raw[raw["rally_uid"].isin(selected_uids)].copy()


def make_test_like_validation_examples(
    selected_valid_raw,
    test_rally_sizes,
    seed,
):
    """
    실제 test의 관측 타격 수 분포를 유지한다.
    긴 prefix가 필요한 경우, 실제로 그만큼 긴 검증 랠리에만 배정한다.
    """
    full_examples = make_history_examples(selected_valid_raw)

    example_lookup = full_examples.set_index(
        ["rally_uid", "strikeNumber"],
        drop=False,
    )

    rallies = []

    for rally_uid, rally in selected_valid_raw.groupby(
        "rally_uid",
        sort=False,
    ):
        rally = rally.sort_values("strikeNumber").reset_index(drop=True)

        if len(rally) >= 2:
            rallies.append(rally)

    # test 관측 타격 수 분포를 거의 동일한 비율로 가져옴
    sorted_test_sizes = np.sort(test_rally_sizes)

    sample_positions = np.linspace(
        0,
        len(sorted_test_sizes) - 1,
        len(rallies),
    ).round().astype(int)

    desired_visible_counts = sorted_test_sizes[sample_positions]

    # 긴 prefix는 실제로 충분히 긴 랠리에 배정
    rallies = sorted(
        rallies,
        key=lambda rally: len(rally),
    )

    if any(
        desired >= len(rally)
        for desired, rally in zip(
            desired_visible_counts,
            rallies,
        )
    ):
        raise ValueError(
            "검증 랠리 길이가 실제 test 관측 길이 분포를 "
            "재현하기에 부족합니다."
        )

    virtual_examples = []
    visible_parts = []

    for rally, visible_count in zip(
        rallies,
        desired_visible_counts,
    ):
        visible_count = int(visible_count)

        visible_parts.append(rally.iloc[:visible_count].copy())

        last_visible_row = rally.iloc[visible_count - 1]

        key = (
            last_visible_row["rally_uid"],
            last_visible_row["strikeNumber"],
        )

        virtual_examples.append(example_lookup.loc[key].copy())

    virtual_examples = pd.DataFrame(
        virtual_examples
    ).reset_index(drop=True)

    visible_valid_raw = pd.concat(
        visible_parts,
        ignore_index=True,
    )

    print("\n가상 검증 관측 타격 수 분포:")
    print(
        pd.Series(desired_visible_counts)
        .value_counts()
        .sort_index()
        .to_string()
    )

    return virtual_examples, visible_valid_raw


def build_player_action_profile(source_raw, action_values):
    """
    관측된 타격만으로 선수별 actionId 성향을 생성한다.
    예측 대상은 다음 타격 선수이므로 gamePlayerOtherId에 붙인다.
    """
    source = source_raw[
        ["gamePlayerId", "actionId"]
    ].dropna().copy()

    global_counts = (
        source["actionId"]
        .value_counts()
        .reindex(action_values, fill_value=0)
        .astype(float)
    )

    global_rates = (
        (global_counts + 1.0)
        / (global_counts.sum() + len(action_values))
    )

    counts = pd.crosstab(
        source["gamePlayerId"],
        source["actionId"],
    ).reindex(columns=action_values, fill_value=0).astype(float)

    player_counts = counts.sum(axis=1)

    smoothed_rates = counts.copy()

    for action_id in action_values:
        smoothed_rates[action_id] = (
            counts[action_id]
            + PROFILE_SMOOTHING * global_rates[action_id]
        ) / (player_counts + PROFILE_SMOOTHING)

    smoothed_rates.columns = [
        f"next_player_action_rate_{int(action_id)}"
        for action_id in action_values
    ]

    smoothed_rates["next_player_profile_count"] = np.log1p(
        player_counts
    )

    return smoothed_rates, global_rates


def add_player_action_profile(
    frame,
    profile_table,
    global_rates,
    action_values,
):
    result = frame.copy()

    result = result.join(
        profile_table,
        on="gamePlayerOtherId",
    )

    for action_id in action_values:
        column = f"next_player_action_rate_{int(action_id)}"
        result[column] = result[column].fillna(
            global_rates[action_id]
        )

    result["next_player_profile_count"] = (
        result["next_player_profile_count"]
        .fillna(0.0)
    )

    return result


def make_model_input(frame, profile_columns, use_history):
    columns = BASE_FEATURES + profile_columns

    categorical_columns = BASE_CATEGORICAL.copy()

    if use_history:
        columns += HISTORY_COLUMNS
        categorical_columns += HISTORY_COLUMNS

    X = frame[columns].copy()

    # Pandas 경고 없이 범주형 결측값 처리
    for column in categorical_columns:
        X[column] = (
            X[column]
            .astype("string")
            .fillna("MISSING")
            .astype(str)
        )

    return X, categorical_columns


def train_action_model(X_train, y_train, categorical_columns, title):
    cat_indices = [
        X_train.columns.get_loc(column)
        for column in categorical_columns
        if column in X_train.columns
    ]

    print(f"\n학습 중: {title}")

    model = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=300,
        depth=6,
        learning_rate=0.1,
        l2_leaf_reg=3,
        random_strength=1,
        auto_class_weights="SqrtBalanced",
        random_seed=42,
        thread_count=THREAD_COUNT,
        verbose=100,
        allow_writing_files=False,
    )

    model.fit(
        X_train,
        y_train,
        cat_features=cat_indices,
    )

    return model


def evaluate_one_seed(raw_train, raw_test, seed):
    print("\n" + "=" * 70)
    print(f"seed {seed} selection-aware 검증")
    print("=" * 70)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=seed,
    )

    train_idx, valid_idx = next(
        splitter.split(
            raw_train,
            groups=raw_train["match"],
        )
    )

    train_matches = raw_train.iloc[train_idx]["match"].unique()
    valid_matches = raw_train.iloc[valid_idx]["match"].unique()

    train_raw = raw_train[
        raw_train["match"].isin(train_matches)
    ].copy()

    valid_raw_full = raw_train[
        raw_train["match"].isin(valid_matches)
    ].copy()

    # held-out 경기 중 test처럼 약 1/3의 rally만 선택
    selected_valid_raw = select_one_third_of_rallies(
        valid_raw_full,
        seed,
    )

    test_rally_sizes = (
        raw_test.groupby("rally_uid")
        .size()
        .to_numpy()
    )

    valid_examples, visible_valid_raw = (
        make_test_like_validation_examples(
            selected_valid_raw,
            test_rally_sizes,
            seed,
        )
    )

    train_examples = make_history_examples(train_raw)

    print(f"학습 예제 수: {len(train_examples):,}")
    print(f"선택된 검증 rally 수: {len(valid_examples):,}")
    print(f"검증에서 실제로 공개된 타격 수: {len(visible_valid_raw):,}")

    action_values = sorted(
        raw_train["actionId"]
        .dropna()
        .astype(int)
        .unique()
    )

    # 검증 랠리의 '공개된' 타격까지만 profile에 사용
    profile_source = pd.concat(
        [train_raw, visible_valid_raw],
        ignore_index=True,
    )

    profile_table, global_rates = build_player_action_profile(
        profile_source,
        action_values,
    )

    profile_columns = [
        f"next_player_action_rate_{int(action_id)}"
        for action_id in action_values
    ] + ["next_player_profile_count"]

    train_profile = add_player_action_profile(
        train_examples,
        profile_table,
        global_rates,
        action_values,
    )

    valid_profile = add_player_action_profile(
        valid_examples,
        profile_table,
        global_rates,
        action_values,
    )

    # A. 기존 전체 선수 profile 모델
    X_train_global, cats_global = make_model_input(
        train_profile,
        profile_columns,
        use_history=False,
    )

    X_valid_global, _ = make_model_input(
        valid_profile,
        profile_columns,
        use_history=False,
    )

    global_model = train_action_model(
        X_train_global,
        train_profile["target_actionId"],
        cats_global,
        "전체 선수 profile action 모델",
    )

    global_pred = global_model.predict(
        X_valid_global
    ).ravel().astype(int)

    global_f1 = f1_score(
        valid_profile["target_actionId"],
        global_pred,
        average="macro",
    )

    # B. 직전 2타까지 포함한 선수 profile 모델
    X_train_history, cats_history = make_model_input(
        train_profile,
        profile_columns,
        use_history=True,
    )

    X_valid_history, _ = make_model_input(
        valid_profile,
        profile_columns,
        use_history=True,
    )

    history_model = train_action_model(
        X_train_history,
        train_profile["target_actionId"],
        cats_history,
        "전체 선수 profile + 최근 2타 history action 모델",
    )

    history_pred = history_model.predict(
        X_valid_history
    ).ravel().astype(int)

    history_f1 = f1_score(
        valid_profile["target_actionId"],
        history_pred,
        average="macro",
    )

    return {
        "seed": seed,
        "global_profile_f1": global_f1,
        "history_profile_f1": history_f1,
        "change": history_f1 - global_f1,
    }


def main():
    raw_train = pd.read_csv(TRAIN_PATH)
    raw_test = pd.read_csv(TEST_PATH)

    print(f"사용 스레드 수: {THREAD_COUNT}")
    print(f"train shape: {raw_train.shape}")
    print(f"test shape:  {raw_test.shape}")

    results = []

    for seed in SEEDS:
        results.append(
            evaluate_one_seed(
                raw_train,
                raw_test,
                seed,
            )
        )

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("최근 2타 history profile: selection-aware 최종 비교")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    mean_change = results_df["change"].mean()

    print("\n평균 변화:")
    print(f"{mean_change:+.4f} action Macro F1")
    print(f"{mean_change * 0.4:+.4f} 예상 종합점수 변화")

    if (results_df["change"] > 0).all() and mean_change >= 0.01:
        print(
            "\n판정: 두 seed에서 모두 개선되었습니다. "
            "제출 후보로 진행할 수 있습니다."
        )
    else:
        print(
            "\n판정: 실제 test 형태 검증에서 개선이 충분히 "
            "안정적이지 않습니다. 제출은 보류합니다."
        )


if __name__ == "__main__":
    main()