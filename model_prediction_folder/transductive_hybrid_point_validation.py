"""Validate stage-local point model blended with public-transition adaptation."""

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

from model_prediction_folder.match_local_point_validation import (
    BASE_CATEGORICAL,
    BASE_FEATURES,
    SPARSE_CONTEXT_RATE,
    build_safe_point_profiles,
    make_X,
    sample_visible_rows,
)
from model_prediction_folder.stage_local_point_validation import (
    add_stage_features,
    build_stage_point_profiles,
)


DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

THREAD_COUNT = 8
ITERATIONS = 150
SEEDS = [123, 42]
ADAPT_WEIGHT = 4.0
BLEND_WEIGHTS = [0.0, 0.25, 0.50, 0.75, 1.0]

ADAPT_FEATURES = ["match"] + BASE_FEATURES
ADAPT_CATEGORICAL = ["match"] + BASE_CATEGORICAL


def make_examples(raw):
    ordered = raw.sort_values(["rally_uid", "strikeNumber"]).copy()
    ordered["target_pointId"] = (
        ordered.groupby("rally_uid")["pointId"].shift(-1)
    )
    result = ordered.dropna(subset=["target_pointId"]).copy()
    result["target_pointId"] = result["target_pointId"].astype(int)
    return result


def make_adapt_x(frame):
    x = frame[ADAPT_FEATURES].copy()
    for column in ADAPT_CATEGORICAL:
        x[column] = x[column].astype("string").fillna("MISSING").astype(str)
    return x


def train_model(x_train, y_train, categorical_columns, title, sample_weight=None):
    print(f"\n학습 중: {title}")
    model = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=ITERATIONS,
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
        cat_features=[c for c in categorical_columns if c in x_train.columns],
        sample_weight=sample_weight,
    )
    return model


def aligned_probabilities(model, x, point_values):
    raw = model.predict_proba(x)
    aligned = np.zeros((len(x), len(point_values)), dtype=float)
    lookup = {value: i for i, value in enumerate(point_values)}
    for source_index, value in enumerate(model.classes_):
        value = int(value)
        if value in lookup:
            aligned[:, lookup[value]] = raw[:, source_index]
    return aligned


def score_probabilities(probabilities, y_true, point_values):
    predicted = np.asarray(point_values)[np.argmax(probabilities, axis=1)].astype(int)
    return f1_score(
        y_true, predicted, labels=point_values, average="macro", zero_division=0
    )


def make_virtual_data(valid_raw, observed_lengths, seed):
    rng = np.random.default_rng(seed)
    visible_parts = []
    known_parts = []
    target_parts = []

    for rally_uid, rally in valid_raw.groupby("rally_uid", sort=False):
        rally = rally.sort_values("strikeNumber").reset_index(drop=True)
        if len(rally) < 2:
            continue

        choices = observed_lengths[observed_lengths <= len(rally) - 1]
        visible_count = int(rng.choice(choices)) if len(choices) else len(rally) - 1
        visible = rally.iloc[:visible_count].copy()
        visible_parts.append(visible)
        target_parts.append({
            "rally_uid": rally_uid,
            "target_pointId": int(rally.iloc[visible_count]["pointId"]),
        })

        if visible_count >= 2:
            known = visible.iloc[:-1].copy()
            known["target_pointId"] = (
                visible["pointId"].shift(-1).iloc[:-1].to_numpy()
            )
            known_parts.append(known)

    visible_raw = pd.concat(visible_parts, ignore_index=True)
    known = (
        pd.concat(known_parts, ignore_index=True)
        if known_parts else pd.DataFrame(columns=list(valid_raw.columns) + ["target_pointId"])
    )
    queries = (
        visible_raw.sort_values(["rally_uid", "strikeNumber"])
        .groupby("rally_uid", as_index=False)
        .tail(1)
        .merge(pd.DataFrame(target_parts), on="rally_uid", how="inner", validate="one_to_one")
        .reset_index(drop=True)
    )
    queries["target_pointId"] = queries["target_pointId"].astype(int)
    return visible_raw, known, queries


def evaluate_seed(raw, examples, observed_lengths, point_values, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_index, valid_index = next(
        splitter.split(examples, groups=examples["match"])
    )
    train_examples = examples.iloc[train_index].copy()
    valid_examples = examples.iloc[valid_index].copy()
    train_matches = set(train_examples["match"])
    valid_matches = set(valid_examples["match"])
    train_raw = raw[raw["match"].isin(train_matches)].copy()
    valid_raw = raw[raw["match"].isin(valid_matches)].copy()

    visible_raw, known, queries = make_virtual_data(
        valid_raw, observed_lengths, seed=50_000 + seed
    )

    print("\n" + "=" * 72)
    print(f"seed {seed}: stage-local point + 공개 전이 adaptation 검증")
    print("=" * 72)
    print(f"기본 학습 예제 수: {len(train_examples):,}")
    print(f"검증 query rally 수: {len(queries):,}")
    print(f"검증 공개 전이 수: {len(known):,}")

    # A. Current stage-local point model, under the same virtual visibility.
    sparse_train = sample_visible_rows(
        train_raw, SPARSE_CONTEXT_RATE, seed=10_000 + seed
    )
    train_profiles = build_safe_point_profiles(
        train_examples, sparse_train, point_values
    )
    query_profiles = build_safe_point_profiles(
        queries, visible_raw, point_values
    )
    train_stage_profiles = build_stage_point_profiles(
        train_examples, sparse_train, point_values, train_profiles
    )
    query_stage_profiles = build_stage_point_profiles(
        queries, visible_raw, point_values, query_profiles
    )

    x_train_stage = add_stage_features(
        make_X(train_examples, train_profiles, use_match_profile=True),
        train_stage_profiles,
    )
    x_query_stage = add_stage_features(
        make_X(queries, query_profiles, use_match_profile=True),
        query_stage_profiles,
    )
    stage_model = train_model(
        x_train_stage, train_examples["target_pointId"], BASE_CATEGORICAL,
        "current-best stage-local point 모델",
    )
    stage_prob = aligned_probabilities(stage_model, x_query_stage, point_values)

    # B. Adapt on point labels already publicly visible inside each rally.
    x_train_adapt = make_adapt_x(train_examples)
    x_known_adapt = make_adapt_x(known)
    x_query_adapt = make_adapt_x(queries)
    x_adapt = pd.concat([x_train_adapt, x_known_adapt], ignore_index=True)
    y_adapt = pd.concat(
        [
            train_examples["target_pointId"].reset_index(drop=True),
            known["target_pointId"].reset_index(drop=True),
        ],
        ignore_index=True,
    )
    weights = np.concatenate([
        np.ones(len(x_train_adapt), dtype=float),
        np.full(len(x_known_adapt), ADAPT_WEIGHT, dtype=float),
    ])
    adapt_model = train_model(
        x_adapt, y_adapt, ADAPT_CATEGORICAL,
        f"공개 전이 point adaptation 모델 (weight={ADAPT_WEIGHT:g})",
        sample_weight=weights,
    )
    adapt_prob = aligned_probabilities(adapt_model, x_query_adapt, point_values)

    rows = []
    y_true = queries["target_pointId"]
    for adapt_blend_weight in BLEND_WEIGHTS:
        blended = (
            (1.0 - adapt_blend_weight) * stage_prob
            + adapt_blend_weight * adapt_prob
        )
        rows.append({
            "seed": seed,
            "adapt_blend_weight": adapt_blend_weight,
            "point_f1": score_probabilities(blended, y_true, point_values),
        })
    return rows


def main():
    raw = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    examples = make_examples(raw)
    point_values = sorted(examples["target_pointId"].unique())
    observed_lengths = test.groupby("rally_uid").size().to_numpy()

    print(f"사용 스레드 수: {THREAD_COUNT}")
    print(f"전체 학습 예제 수: {len(examples):,}")
    print(f"실제 test 관측 타격 중앙값: {np.median(observed_lengths):.1f}")
    print(f"스크리닝 iterations: {ITERATIONS}")

    rows = []
    for seed in SEEDS:
        rows.extend(evaluate_seed(raw, examples, observed_lengths, point_values, seed))

    result = pd.DataFrame(rows)
    summary = result.groupby("adapt_blend_weight", as_index=False)["point_f1"].mean()
    baseline = float(summary.loc[
        summary["adapt_blend_weight"] == 0.0, "point_f1"
    ].iloc[0])
    summary["change_vs_stage"] = summary["point_f1"] - baseline
    summary["estimated_score_change"] = 0.4 * summary["change_vs_stage"]

    print("\n" + "=" * 72)
    print("두 seed 평균: stage-local point + 공개 전이 adaptation blend")
    print("=" * 72)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    best = summary.loc[summary["point_f1"].idxmax()]
    if best["adapt_blend_weight"] > 0 and best["change_vs_stage"] > 0.01:
        print("\n판정: 현재 stage-local point를 안정적으로 개선합니다. 제출 모델을 만듭니다.")
    else:
        print("\n판정: stage-local point 대비 충분한 안정 개선이 없습니다. 제출은 보류합니다.")


if __name__ == "__main__":
    main()
