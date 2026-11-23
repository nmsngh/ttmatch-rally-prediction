import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

from model_prediction_folder.submit_history_profile_blends import (
    BASE_FEATURES,
    BASE_CATEGORICAL,
    THREAD_COUNT,
    make_training_examples,
)

from model_prediction_folder.submit_match_local_profile_action import (
    SPARSE_CONTEXT_RATE,
    sample_visible_rows,
)


TRAIN_PATH = "data/train.csv"
PROFILE_SMOOTHING = 20.0


def count_table(source, keys, prefix, values, value_col):
    table = (
        source.groupby(keys + [value_col], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=values, fill_value=0)
        .astype(float)
    )

    table.columns = [f"{prefix}_{value}" for value in values]
    return table.reset_index()


def build_safe_point_profiles(examples, source_raw, point_values):
    """
    현재 rally 전체를 profile에서 제외한다.
    따라서 맞혀야 하는 다음 pointId가 feature에 포함되지 않는다.
    """
    source = source_raw[
        ["rally_uid", "match", "gamePlayerId", "pointId"]
    ].dropna().copy()

    source["pointId"] = source["pointId"].astype(int)

    frame = examples[
        ["rally_uid", "match", "gamePlayerOtherId"]
    ].copy().reset_index(drop=True)

    frame["target_player"] = frame["gamePlayerOtherId"]

    global_total = count_table(
        source,
        ["gamePlayerId"],
        "global_total",
        point_values,
        "pointId",
    )

    rally_total = count_table(
        source,
        ["rally_uid", "gamePlayerId"],
        "rally_total",
        point_values,
        "pointId",
    )

    local_total = count_table(
        source,
        ["match", "gamePlayerId"],
        "local_total",
        point_values,
        "pointId",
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

    global_cols = [f"global_total_{v}" for v in point_values]
    rally_cols = [f"rally_total_{v}" for v in point_values]
    local_cols = [f"local_total_{v}" for v in point_values]

    frame[global_cols] = frame[global_cols].fillna(0.0)
    frame[rally_cols] = frame[rally_cols].fillna(0.0)
    frame[local_cols] = frame[local_cols].fillna(0.0)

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

    prior = (
        source["pointId"]
        .value_counts()
        .reindex(point_values, fill_value=0)
        .to_numpy(dtype=float)
    )
    prior = prior / prior.sum()

    global_rate = (
        global_counts + PROFILE_SMOOTHING * prior
    ) / (global_support[:, None] + PROFILE_SMOOTHING)

    local_rate = (
        local_counts + PROFILE_SMOOTHING * global_rate
    ) / (local_support[:, None] + PROFILE_SMOOTHING)

    result = pd.DataFrame(index=np.arange(len(frame)))

    for i, point_id in enumerate(point_values):
        result[f"global_point_rate_{point_id}"] = global_rate[:, i]
        result[f"match_point_rate_{point_id}"] = local_rate[:, i]

    result["global_point_support"] = global_support
    result["match_point_support"] = local_support

    return result


def make_X(frame, profiles=None, use_match_profile=False):
    x = frame[BASE_FEATURES].copy().reset_index(drop=True)

    for column in BASE_CATEGORICAL:
        x[column] = x[column].astype("string").fillna("MISSING").astype(str)

    if profiles is not None:
        global_cols = [
            c for c in profiles.columns
            if c.startswith("global_point_rate_")
        ]

        x = pd.concat(
            [
                x,
                profiles[global_cols + ["global_point_support"]]
                .reset_index(drop=True),
            ],
            axis=1,
        )

        if use_match_profile:
            local_cols = [
                c for c in profiles.columns
                if c.startswith("match_point_rate_")
            ]

            x = pd.concat(
                [
                    x,
                    profiles[local_cols + ["match_point_support"]]
                    .reset_index(drop=True),
                ],
                axis=1,
            )

    return x


def train_point_model(x_train, y_train, title):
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
        x_train,
        y_train,
        cat_features=[c for c in BASE_CATEGORICAL if c in x_train.columns],
    )

    return model


def aligned_probabilities(model, x, classes):
    raw_prob = model.predict_proba(x)
    aligned = np.zeros((len(x), len(classes)), dtype=float)

    class_to_index = {
        int(class_id): index
        for index, class_id in enumerate(classes)
    }

    for source_index, class_id in enumerate(model.classes_):
        class_id = int(class_id)

        if class_id in class_to_index:
            aligned[:, class_to_index[class_id]] = (
                raw_prob[:, source_index]
            )

    return aligned


def evaluate_one_seed(raw, examples, point_values, seed):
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

    train_raw = raw[raw["match"].isin(train_matches)].copy()
    valid_raw = raw[raw["match"].isin(valid_matches)].copy()

    # 실제 test와 비슷한 profile 관측량만 사용
    sparse_train = sample_visible_rows(
        train_raw,
        SPARSE_CONTEXT_RATE,
        seed=10_000 + seed,
    )

    sparse_valid = sample_visible_rows(
        valid_raw,
        SPARSE_CONTEXT_RATE,
        seed=20_000 + seed,
    )

    print("\n" + "=" * 70)
    print(f"seed {seed} point 검증")
    print("=" * 70)
    print("학습 예제 수:", len(train_examples))
    print("검증 예제 수:", len(valid_examples))

    train_profiles = build_safe_point_profiles(
        train_examples,
        sparse_train,
        point_values,
    )

    valid_profiles = build_safe_point_profiles(
        valid_examples,
        sparse_valid,
        point_values,
    )

    print(
        "검증 match-local point profile 중앙값:",
        round(valid_profiles["match_point_support"].median(), 1),
    )

    y_train = train_examples["target_pointId"].astype(int)
    y_valid = valid_examples["target_pointId"].astype(int)

    # A. 현재 최고 제출과 같은 baseline point 모델
    x_train_base = make_X(train_examples)
    x_valid_base = make_X(valid_examples)

    base_model = train_point_model(
        x_train_base,
        y_train,
        "baseline point 모델",
    )

    base_prob = aligned_probabilities(
        base_model,
        x_valid_base,
        point_values,
    )

    # B. global + match-local point profile 모델
    x_train_local = make_X(
        train_examples,
        train_profiles,
        use_match_profile=True,
    )

    x_valid_local = make_X(
        valid_examples,
        valid_profiles,
        use_match_profile=True,
    )

    local_model = train_point_model(
        x_train_local,
        y_train,
        "global + match-local point profile 모델",
    )

    local_prob = aligned_probabilities(
        local_model,
        x_valid_local,
        point_values,
    )

    rows = []

    for weight in [0.0, 0.10, 0.25, 0.40, 0.60, 1.0]:
        blended = (
            (1.0 - weight) * base_prob
            + weight * local_prob
        )

        pred = np.array(point_values)[
            np.argmax(blended, axis=1)
        ].astype(int)

        point_f1 = f1_score(
            y_valid,
            pred,
            average="macro",
            zero_division=0,
        )

        rows.append(
            {
                "seed": seed,
                "local_weight": weight,
                "point_f1": point_f1,
            }
        )

    return rows


def main():
    print("사용 스레드 수:", THREAD_COUNT)

    raw = pd.read_csv(TRAIN_PATH).sort_values(
        ["rally_uid", "strikeNumber"]
    ).copy()

    examples = make_training_examples(raw)

    point_values = sorted(
        examples["target_pointId"].unique()
    )

    print("전체 학습 예제 수:", len(examples))
    print("point class 수:", len(point_values))

    rows = []

    for seed in [123, 42]:
        rows.extend(
            evaluate_one_seed(
                raw,
                examples,
                point_values,
                seed,
            )
        )

    result = pd.DataFrame(rows)

    print("\n" + "=" * 70)
    print("seed별 point probability blend 결과")
    print("=" * 70)
    print(
        result.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    summary = (
        result.groupby("local_weight", as_index=False)["point_f1"]
        .mean()
    )

    baseline_f1 = summary.loc[
        summary["local_weight"] == 0.0,
        "point_f1",
    ].iloc[0]

    summary["point_f1_change"] = (
        summary["point_f1"] - baseline_f1
    )

    summary["estimated_score_change"] = (
        0.4 * summary["point_f1_change"]
    )

    print("\n" + "=" * 70)
    print("두 seed 평균: match-local point blend 결과")
    print("=" * 70)
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


if __name__ == "__main__":
    main()