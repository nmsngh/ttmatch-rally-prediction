from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_PATH = DATA_DIR / "sample_submission.csv"

THREAD_COUNT = 8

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


def add_history(raw):
    ordered = raw.sort_values(
        ["rally_uid", "strikeNumber"]
    ).copy()

    for lag in [1, 2]:
        for column in HISTORY_BASE_COLUMNS:
            ordered[f"prev_{lag}_{column}"] = (
                ordered.groupby("rally_uid")[column]
                .shift(lag)
            )

    return ordered


def make_training_examples(raw):
    ordered = add_history(raw)

    ordered["target_actionId"] = (
        ordered.groupby("rally_uid")["actionId"]
        .shift(-1)
    )

    ordered["target_pointId"] = (
        ordered.groupby("rally_uid")["pointId"]
        .shift(-1)
    )

    examples = ordered.dropna(
        subset=["target_actionId", "target_pointId"]
    ).copy()

    examples["target_actionId"] = (
        examples["target_actionId"].astype(int)
    )

    examples["target_pointId"] = (
        examples["target_pointId"].astype(int)
    )

    return examples


def build_player_action_profile(source_raw, action_values):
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
    ).reindex(
        columns=action_values,
        fill_value=0,
    ).astype(float)

    player_counts = counts.sum(axis=1)

    profile = counts.copy()

    for action_id in action_values:
        profile[action_id] = (
            counts[action_id]
            + PROFILE_SMOOTHING * global_rates[action_id]
        ) / (player_counts + PROFILE_SMOOTHING)

    profile.columns = [
        f"next_player_action_rate_{int(action_id)}"
        for action_id in action_values
    ]

    profile["next_player_profile_count"] = np.log1p(
        player_counts
    )

    return profile, global_rates


def add_player_profile(
    frame,
    profile,
    global_rates,
    action_values,
):
    result = frame.copy()

    result = result.join(
        profile,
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


def make_X(frame, profile_columns=None, use_history=False):
    columns = BASE_FEATURES.copy()
    categorical_columns = BASE_CATEGORICAL.copy()

    if profile_columns is not None:
        columns += profile_columns

    if use_history:
        columns += HISTORY_COLUMNS
        categorical_columns += HISTORY_COLUMNS

    X = frame[columns].copy()

    for column in categorical_columns:
        X[column] = (
            X[column]
            .astype("string")
            .fillna("MISSING")
            .astype(str)
        )

    return X, categorical_columns


def train_multiclass_model(
    X_train,
    y_train,
    categorical_columns,
    title,
):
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
        cat_features=categorical_columns,
    )

    return model


def train_outcome_model(
    X_train,
    y_train,
    categorical_columns,
):
    print("\n학습 중: baseline outcome 모델")

    model = CatBoostClassifier(
        loss_function="Logloss",
        iterations=300,
        depth=6,
        learning_rate=0.1,
        l2_leaf_reg=3,
        random_strength=1,
        random_seed=42,
        thread_count=THREAD_COUNT,
        verbose=100,
        allow_writing_files=False,
    )

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_columns,
    )

    return model


def aligned_action_probabilities(model, X, action_classes):
    raw_probabilities = model.predict_proba(X)

    aligned = np.zeros(
        (len(X), len(action_classes)),
        dtype=float,
    )

    class_to_index = {
        action_id: index
        for index, action_id in enumerate(action_classes)
    }

    for source_index, class_id in enumerate(model.classes_):
        class_id = int(class_id)

        if class_id in class_to_index:
            aligned[:, class_to_index[class_id]] = (
                raw_probabilities[:, source_index]
            )

    return aligned


def positive_probability(model, X):
    probabilities = model.predict_proba(X)

    for index, class_id in enumerate(model.classes_):
        if int(class_id) == 1:
            return probabilities[:, index]

    raise ValueError("serverGetPoint=1 클래스를 찾지 못했습니다.")


def save_submission(
    filename,
    description,
    action_probabilities,
    point_predictions,
    outcome_probabilities,
    action_classes,
    test_last,
    sample_submission,
):
    action_predictions = np.array(action_classes)[
        np.argmax(action_probabilities, axis=1)
    ].astype(int)

    prediction_table = pd.DataFrame({
        "rally_uid": test_last["rally_uid"].to_numpy(),
        "actionId": action_predictions,
        "pointId": point_predictions.astype(int),
        "serverGetPoint": outcome_probabilities,
    })

    submission = sample_submission[["rally_uid"]].merge(
        prediction_table,
        on="rally_uid",
        how="left",
        validate="one_to_one",
    )

    if submission.isna().any().any():
        raise ValueError("제출 파일에 비어 있는 예측값이 있습니다.")

    output_path = OUTPUT_DIR / filename
    submission.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print(f"생성 완료: {output_path}")
    print(description)
    print(submission.head().to_string(index=False))
    print(f"제출 행 수: {len(submission):,}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample_submission = pd.read_csv(SAMPLE_PATH)

    print(f"사용 스레드 수: {THREAD_COUNT}")
    print(f"train shape: {train.shape}")
    print(f"test shape:  {test.shape}")

    train_examples = make_training_examples(train)

    # test의 마지막 관측 타격 = 제출 시점의 입력
    test_with_history = add_history(test)

    test_last = (
        test_with_history
        .sort_values(["rally_uid", "strikeNumber"])
        .groupby("rally_uid", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    print(f"\n학습 예제 수: {len(train_examples):,}")
    print(f"제출 rally 수: {len(test_last):,}")

    action_classes = sorted(
        train_examples["target_actionId"].unique()
    )

    # train + 공개된 test 타격으로 선수 행동 profile 생성
    profile_source = pd.concat(
        [train, test],
        ignore_index=True,
    )

    profile, global_rates = build_player_action_profile(
        profile_source,
        action_classes,
    )

    profile_columns = [
        f"next_player_action_rate_{int(action_id)}"
        for action_id in action_classes
    ] + ["next_player_profile_count"]

    train_profile = add_player_profile(
        train_examples,
        profile,
        global_rates,
        action_classes,
    )

    test_profile = add_player_profile(
        test_last,
        profile,
        global_rates,
        action_classes,
    )

    # A. 기존 baseline action 모델
    X_train_baseline, cats_baseline = make_X(
        train_examples,
        profile_columns=None,
        use_history=False,
    )

    X_test_baseline, _ = make_X(
        test_last,
        profile_columns=None,
        use_history=False,
    )

    baseline_action_model = train_multiclass_model(
        X_train_baseline,
        train_examples["target_actionId"],
        cats_baseline,
        "baseline action 모델",
    )

    baseline_action_prob = aligned_action_probabilities(
        baseline_action_model,
        X_test_baseline,
        action_classes,
    )

    # B. 기존 global player-profile action 모델
    X_train_profile, cats_profile = make_X(
        train_profile,
        profile_columns=profile_columns,
        use_history=False,
    )

    X_test_profile, _ = make_X(
        test_profile,
        profile_columns=profile_columns,
        use_history=False,
    )

    profile_action_model = train_multiclass_model(
        X_train_profile,
        train_profile["target_actionId"],
        cats_profile,
        "global player-profile action 모델",
    )

    profile_action_prob = aligned_action_probabilities(
        profile_action_model,
        X_test_profile,
        action_classes,
    )

    # C. player-profile + 최근 2타 history action 모델
    X_train_history, cats_history = make_X(
        train_profile,
        profile_columns=profile_columns,
        use_history=True,
    )

    X_test_history, _ = make_X(
        test_profile,
        profile_columns=profile_columns,
        use_history=True,
    )

    history_action_model = train_multiclass_model(
        X_train_history,
        train_profile["target_actionId"],
        cats_history,
        "player-profile + 최근 2타 history action 모델",
    )

    history_action_prob = aligned_action_probabilities(
        history_action_model,
        X_test_history,
        action_classes,
    )

    # D. point / outcome은 현재 최고 submission과 동일한 baseline 모델
    point_model = train_multiclass_model(
        X_train_baseline,
        train_examples["target_pointId"],
        cats_baseline,
        "baseline point 모델",
    )

    point_predictions = point_model.predict(
        X_test_baseline
    ).ravel().astype(int)

    outcome_model = train_outcome_model(
        X_train_baseline,
        train_examples["serverGetPoint"].astype(int),
        cats_baseline,
    )

    outcome_probabilities = positive_probability(
        outcome_model,
        X_test_baseline,
    )

    # 현재 최고 모델: 50% baseline + 50% global profile
    # 새 후보 1: history 50%
    action_prob_050 = (
        0.25 * baseline_action_prob
        + 0.25 * profile_action_prob
        + 0.50 * history_action_prob
    )

    save_submission(
        "submission_history_profile_blend_050.csv",
        (
            "Action: 25% baseline + 25% global player profile "
            "+ 50% recent-two-shot history profile; "
            "baseline point/outcome"
        ),
        action_prob_050,
        point_predictions,
        outcome_probabilities,
        action_classes,
        test_last,
        sample_submission,
    )

    # 새 후보 2: history 75%
    action_prob_075 = (
        0.125 * baseline_action_prob
        + 0.125 * profile_action_prob
        + 0.75 * history_action_prob
    )

    save_submission(
        "submission_history_profile_blend_075.csv",
        (
            "Action: 12.5% baseline + 12.5% global player profile "
            "+ 75% recent-two-shot history profile; "
            "baseline point/outcome"
        ),
        action_prob_075,
        point_predictions,
        outcome_probabilities,
        action_classes,
        test_last,
        sample_submission,
    )

    # 새 후보 3: history 100%
    save_submission(
        "submission_history_profile_blend_100.csv",
        (
            "Action: 100% recent-two-shot history player-profile model; "
            "baseline point/outcome"
        ),
        history_action_prob,
        point_predictions,
        outcome_probabilities,
        action_classes,
        test_last,
        sample_submission,
    )


if __name__ == "__main__":
    main()