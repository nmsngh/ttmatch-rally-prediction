import numpy as np
import pandas as pd

from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

from model_prediction_folder.submit_history_profile_blends import (
    TRAIN_PATH,
    make_training_examples,
)

from model_prediction_folder.submit_match_local_profile_action import (
    SPARSE_CONTEXT_RATE,
    sample_visible_rows,
)

from model_prediction_folder.match_local_point_validation import (
    build_safe_point_profiles,
    make_X,
    train_point_model,
    aligned_probabilities,
)


STAGE_SMOOTHING = 12.0


def stage_name(strike_numbers):
    values = np.asarray(strike_numbers)

    return np.where(
        values <= 1,
        "serve",
        np.where(
            values == 2,
            "return",
            np.where(values == 3, "third", "rally"),
        ),
    )


def count_stage_table(source, keys, prefix, point_values):
    table = (
        source.groupby(keys + ["pointId"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=point_values, fill_value=0)
        .astype(float)
    )

    table.columns = [f"{prefix}_{value}" for value in point_values]
    return table.reset_index()


def build_stage_point_profiles(
    examples,
    source_raw,
    point_values,
    base_profiles,
):
    """
    다음 타격의 stage에 한정한 next-player point profile.
    현재 rally 전체를 빼므로 target pointId 누수는 없다.
    """
    source = source_raw[
        [
            "rally_uid",
            "match",
            "gamePlayerId",
            "strikeNumber",
            "pointId",
        ]
    ].dropna().copy()

    source["pointId"] = source["pointId"].astype(int)
    source["shot_stage"] = stage_name(
        source["strikeNumber"].to_numpy()
    )

    frame = examples[
        [
            "rally_uid",
            "match",
            "gamePlayerOtherId",
            "strikeNumber",
        ]
    ].copy().reset_index(drop=True)

    frame["target_player"] = frame["gamePlayerOtherId"]

    # 현재 타격 다음의 shot stage
    frame["target_stage"] = stage_name(
        frame["strikeNumber"].to_numpy() + 1
    )

    stage_total = count_stage_table(
        source,
        ["match", "gamePlayerId", "shot_stage"],
        "stage_total",
        point_values,
    )

    rally_stage_total = count_stage_table(
        source,
        ["rally_uid", "gamePlayerId", "shot_stage"],
        "rally_stage_total",
        point_values,
    )

    frame = frame.merge(
        stage_total,
        left_on=["match", "target_player", "target_stage"],
        right_on=["match", "gamePlayerId", "shot_stage"],
        how="left",
    ).drop(columns=["gamePlayerId", "shot_stage"])

    frame = frame.merge(
        rally_stage_total,
        left_on=["rally_uid", "target_player", "target_stage"],
        right_on=["rally_uid", "gamePlayerId", "shot_stage"],
        how="left",
    ).drop(columns=["gamePlayerId", "shot_stage"])

    total_cols = [f"stage_total_{v}" for v in point_values]
    rally_cols = [f"rally_stage_total_{v}" for v in point_values]

    frame[total_cols] = frame[total_cols].fillna(0.0)
    frame[rally_cols] = frame[rally_cols].fillna(0.0)

    stage_counts = (
        frame[total_cols].to_numpy()
        - frame[rally_cols].to_numpy()
    ).clip(min=0.0)

    stage_support = stage_counts.sum(axis=1)

    # stage 표본이 작으면 기존 match-local point profile 쪽으로 수렴
    base_rate_cols = [
        f"match_point_rate_{v}" for v in point_values
    ]
    base_rates = base_profiles[
        base_rate_cols
    ].to_numpy(dtype=float)

    stage_rates = (
        stage_counts + STAGE_SMOOTHING * base_rates
    ) / (stage_support[:, None] + STAGE_SMOOTHING)

    result = pd.DataFrame(index=np.arange(len(frame)))

    for index, point_id in enumerate(point_values):
        result[f"stage_point_rate_{point_id}"] = (
            stage_rates[:, index]
        )

    result["stage_point_support"] = stage_support

    return result


def add_stage_features(x, stage_profiles):
    return pd.concat(
        [x.reset_index(drop=True), stage_profiles.reset_index(drop=True)],
        axis=1,
    )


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
    print(f"seed {seed} stage-local point 검증")
    print("=" * 70)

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

    train_stage_profiles = build_stage_point_profiles(
        train_examples,
        sparse_train,
        point_values,
        train_profiles,
    )

    valid_stage_profiles = build_stage_point_profiles(
        valid_examples,
        sparse_valid,
        point_values,
        valid_profiles,
    )

    print(
        "검증 stage-local point profile 중앙값:",
        round(valid_stage_profiles["stage_point_support"].median(), 1),
    )

    y_train = train_examples["target_pointId"].astype(int)
    y_valid = valid_examples["target_pointId"].astype(int)

    # A. 현재 point 전략: global + match-local point profile
    x_train_match = make_X(
        train_examples,
        train_profiles,
        use_match_profile=True,
    )

    x_valid_match = make_X(
        valid_examples,
        valid_profiles,
        use_match_profile=True,
    )

    match_model = train_point_model(
        x_train_match,
        y_train,
        "기존 match-local point 모델",
    )

    match_prob = aligned_probabilities(
        match_model,
        x_valid_match,
        point_values,
    )

    # B. 기존 profile + 다음 stage 전용 profile
    x_train_stage = add_stage_features(
        x_train_match,
        train_stage_profiles,
    )

    x_valid_stage = add_stage_features(
        x_valid_match,
        valid_stage_profiles,
    )

    stage_model = train_point_model(
        x_train_stage,
        y_train,
        "stage-conditioned match-local point 모델",
    )

    stage_prob = aligned_probabilities(
        stage_model,
        x_valid_stage,
        point_values,
    )

    rows = []

    for weight in [0.0, 0.25, 0.50, 0.75, 1.0]:
        blended = (
            (1.0 - weight) * match_prob
            + weight * stage_prob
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
                "stage_weight": weight,
                "point_f1": point_f1,
            }
        )

    return rows


def main():
    raw = pd.read_csv(TRAIN_PATH).sort_values(
        ["rally_uid", "strikeNumber"]
    ).copy()

    examples = make_training_examples(raw)

    point_values = sorted(
        examples["target_pointId"].unique()
    )

    print("전체 학습 예제 수:", len(examples))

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
    print("seed별 stage-local point blend 결과")
    print("=" * 70)
    print(
        result.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    summary = (
        result.groupby("stage_weight", as_index=False)["point_f1"]
        .mean()
    )

    baseline_f1 = summary.loc[
        summary["stage_weight"] == 0.0,
        "point_f1",
    ].iloc[0]

    summary["point_f1_change"] = (
        summary["point_f1"] - baseline_f1
    )

    summary["estimated_score_change"] = (
        0.4 * summary["point_f1_change"]
    )

    print("\n" + "=" * 70)
    print("두 seed 평균: stage-local point blend 결과")
    print("=" * 70)
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


if __name__ == "__main__":
    main()