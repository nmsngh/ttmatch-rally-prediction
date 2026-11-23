"""Strict three-seed validation for a joint action/point Transformer branch.

The public winner remains the reference:
  action = 50% current CatBoost stack + 50% prefix Transformer
  point  = stage-local CatBoost
  outcome is deliberately untouched.

This script trains a shared action+point Transformer (no outcome loss) using
the exact same virtual visible prefix for every branch, then tests whether a
small probability blend improves the two score components together.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

import model_prediction_folder.multitask_prefix_transformer_validation as mtl
import model_prediction_folder.transductive_hybrid_point_validation as point_model
import model_prediction_folder.transformer_current_best_hybrid_validation as current
import model_prediction_folder.transductive_prefix_transformer_validation as tr


DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

SEEDS = [123, 42, 2026]
ACTION_MTL_WEIGHTS = [0.0, 0.15, 0.30, 0.50]
POINT_MTL_WEIGHTS = [0.0, 0.15, 0.30, 0.50]


def make_virtual_data(valid_raw, observed_lengths, seed):
    """Create one common legal visible prefix per held-out rally."""
    rng = np.random.default_rng(seed)
    visible_parts, known_parts, target_parts = [], [], []

    for rally_uid, rally in valid_raw.groupby("rally_uid", sort=False):
        rally = rally.sort_values("strikeNumber").reset_index(drop=True)
        if len(rally) < 2:
            continue
        choices = observed_lengths[observed_lengths <= len(rally) - 1]
        visible_count = int(rng.choice(choices)) if len(choices) else len(rally) - 1
        visible = rally.iloc[:visible_count].copy()
        target = rally.iloc[visible_count]
        visible_parts.append(visible)
        target_parts.append({
            "rally_uid": rally_uid,
            "target_actionId": int(target["actionId"]),
            "target_pointId": int(target["pointId"]),
        })
        if visible_count >= 2:
            known = visible.iloc[:-1].copy()
            known["target_actionId"] = (
                visible["actionId"].shift(-1).iloc[:-1].to_numpy(copy=True)
            )
            known["target_pointId"] = (
                visible["pointId"].shift(-1).iloc[:-1].to_numpy(copy=True)
            )
            known_parts.append(known)

    visible_raw = pd.concat(visible_parts, ignore_index=True)
    known = pd.concat(known_parts, ignore_index=True)
    targets = pd.DataFrame(target_parts)
    visible_with_history = current.add_history(visible_raw)
    queries = (
        visible_with_history.sort_values(["rally_uid", "strikeNumber"])
        .groupby("rally_uid", as_index=False)
        .tail(1)
        .merge(targets, on="rally_uid", how="inner", validate="one_to_one")
        .reset_index(drop=True)
    )
    for column in ["target_actionId", "target_pointId"]:
        known[column] = known[column].astype(int)
        queries[column] = queries[column].astype(int)
    return visible_raw, known, queries


def build_public_best_action_probability(
    raw, train_examples, transformer_examples, train_matches, valid_matches,
    train_raw, visible_raw, known, queries, action_values, seed, device,
):
    """Rebuild the public-best action branch exactly, on the shared queries."""
    profile_source = pd.concat([train_raw, visible_raw], ignore_index=True)
    player_profile, global_rates = current.build_player_action_profile(
        profile_source, action_values
    )
    profile_columns = [
        f"next_player_action_rate_{int(value)}" for value in action_values
    ] + ["next_player_profile_count"]
    train_profile = current.add_player_profile(
        train_examples, player_profile, global_rates, action_values
    )
    query_profile = current.add_player_profile(
        queries, player_profile, global_rates, action_values
    )

    x_base, cats_base = current.make_X(train_examples)
    x_query_base, _ = current.make_X(queries)
    base_model = current.train_catboost(
        x_base, train_examples["target_actionId"], cats_base,
        "reference: baseline action model",
    )
    base_prob = current.aligned_action_probabilities(
        base_model, x_query_base, action_values
    )

    x_global, cats_global = current.make_X(
        train_profile, profile_columns=profile_columns, use_history=False
    )
    x_query_global, _ = current.make_X(
        query_profile, profile_columns=profile_columns, use_history=False
    )
    global_model = current.train_catboost(
        x_global, train_profile["target_actionId"], cats_global,
        "reference: global player-profile action model",
    )
    global_prob = current.aligned_action_probabilities(
        global_model, x_query_global, action_values
    )

    x_history, cats_history = current.make_X(
        train_profile, profile_columns=profile_columns, use_history=True
    )
    x_query_history, _ = current.make_X(
        query_profile, profile_columns=profile_columns, use_history=True
    )
    history_model = current.train_catboost(
        x_history, train_profile["target_actionId"], cats_history,
        "reference: recent-two-shot action model",
    )
    history_prob = current.aligned_action_probabilities(
        history_model, x_query_history, action_values
    )
    history075_prob = 0.125 * base_prob + 0.125 * global_prob + 0.75 * history_prob

    sparse_train = current.sample_visible_rows(
        train_raw, current.SPARSE_CONTEXT_RATE, seed=10_000 + seed
    )
    local_train_profiles = current.build_safe_profiles(
        train_examples, sparse_train, action_values
    )
    local_query_profiles = current.build_safe_profiles(
        queries, visible_raw, action_values
    )
    x_local = current.make_model_input(
        train_examples, local_train_profiles, use_match_profile=True
    )
    x_query_local = current.make_model_input(
        queries, local_query_profiles, use_match_profile=True
    )
    local_model = current.train_catboost(
        x_local, train_examples["target_actionId"],
        [column for column in x_local.columns if column in current.LOCAL_CATEGORICAL],
        "reference: match-local action model",
    )
    local_prob = current.aligned_probabilities(
        local_model, x_query_local, action_values
    )
    history_local_prob = 0.40 * history075_prob + 0.60 * local_prob

    x_adapt_train = current.make_adapt_x(train_examples)
    x_adapt_known = current.make_adapt_x(known)
    x_adapt_query = current.make_adapt_x(queries)
    adapt_x = pd.concat([x_adapt_train, x_adapt_known], ignore_index=True)
    adapt_y = pd.concat(
        [
            train_examples["target_actionId"].reset_index(drop=True),
            known["target_actionId"].reset_index(drop=True),
        ],
        ignore_index=True,
    )
    adapt_weights = np.concatenate([
        np.ones(len(x_adapt_train), dtype=float),
        np.full(len(x_adapt_known), current.ADAPT_WEIGHT, dtype=float),
    ])
    adapt_model = current.train_catboost(
        adapt_x, adapt_y, current.ADAPT_CATEGORICAL,
        "reference: public-transition adaptation action model",
        sample_weight=adapt_weights,
    )
    adapt_prob = current.aligned_probabilities(
        adapt_model, x_adapt_query, action_values
    )
    catboost_prob = 0.50 * history_local_prob + 0.50 * adapt_prob

    transformer_prob = current.get_transformer_probability(
        raw, transformer_examples, train_matches, valid_matches,
        known, queries, action_values, device,
    )
    return 0.50 * catboost_prob + 0.50 * transformer_prob


def build_stage_point_probability(
    train_examples, train_raw, visible_raw, queries, point_values, seed,
):
    """Rebuild the public-best stage-local point branch on shared queries."""
    sparse_train = point_model.sample_visible_rows(
        train_raw, point_model.SPARSE_CONTEXT_RATE, seed=10_000 + seed
    )
    train_profiles = point_model.build_safe_point_profiles(
        train_examples, sparse_train, point_values
    )
    query_profiles = point_model.build_safe_point_profiles(
        queries, visible_raw, point_values
    )
    train_stage_profiles = point_model.build_stage_point_profiles(
        train_examples, sparse_train, point_values, train_profiles
    )
    query_stage_profiles = point_model.build_stage_point_profiles(
        queries, visible_raw, point_values, query_profiles
    )
    x_train = point_model.add_stage_features(
        point_model.make_X(train_examples, train_profiles, use_match_profile=True),
        train_stage_profiles,
    )
    x_query = point_model.add_stage_features(
        point_model.make_X(queries, query_profiles, use_match_profile=True),
        query_stage_profiles,
    )
    model = point_model.train_model(
        x_train, train_examples["target_pointId"], point_model.BASE_CATEGORICAL,
        "reference: stage-local point model",
    )
    return point_model.aligned_probabilities(model, x_query, point_values)


def build_joint_mtl_probability(
    raw, base_examples, train_raw, valid_raw, known, queries,
    action_values, point_values, seed, device,
):
    """Train only shared action+point representation; no outcome signal/head use."""
    category_maps = tr.build_category_maps(train_raw, known)
    numeric_mean = train_raw[tr.NUMERIC_COLUMNS].astype(float).mean().to_numpy(np.float32)
    numeric_std = train_raw[tr.NUMERIC_COLUMNS].astype(float).std().to_numpy(np.float32)
    numeric_std = np.maximum(numeric_std, 1e-3)
    train_rallies, train_positions = tr.build_lookup(train_raw)
    valid_rallies, valid_positions = tr.build_lookup(valid_raw)
    base_arrays = tr.build_arrays(
        base_examples, train_rallies, train_positions, category_maps,
        numeric_mean, numeric_std,
    )
    known_arrays = tr.build_arrays(
        known, valid_rallies, valid_positions, category_maps,
        numeric_mean, numeric_std,
    )
    query_arrays = tr.build_arrays(
        queries, valid_rallies, valid_positions, category_maps,
        numeric_mean, numeric_std,
    )
    train_arrays = tuple(
        np.concatenate([base_arrays[index], known_arrays[index]], axis=0)
        for index in range(3)
    )
    action_labels = np.concatenate([
        base_examples["target_actionId"].to_numpy(),
        known["target_actionId"].to_numpy(),
    ])
    point_labels = np.concatenate([
        base_examples["target_pointId"].to_numpy(),
        known["target_pointId"].to_numpy(),
    ])
    action_to_index = {value: index for index, value in enumerate(action_values)}
    point_to_index = {value: index for index, value in enumerate(point_values)}
    train_set = mtl.MultiTaskDataset(
        *train_arrays, action_labels, point_labels,
        np.full(len(action_labels), -1, dtype=int),
        action_to_index, point_to_index,
    )
    query_set = mtl.MultiTaskDataset(
        query_arrays[0], query_arrays[1], query_arrays[2],
        queries["target_actionId"].to_numpy(), queries["target_pointId"].to_numpy(),
        np.full(len(queries), -1, dtype=int), action_to_index, point_to_index,
    )
    category_sizes = [len(category_maps[column]) for column in tr.TOKEN_COLUMNS]
    tr.set_seed(seed)
    model = mtl.MultiTaskPrefixTransformer(
        category_sizes, len(action_values), len(point_values)
    ).to(device)
    action_prob, point_prob, _ = mtl.train_and_predict(
        model, train_set, query_set, action_values, point_values,
        (1.0, 1.0, 0.0), seed, "joint action+point Transformer (outcome excluded)", device,
    )
    return action_prob, point_prob


def macro_f1(probability, truth, values):
    predicted = np.asarray(values)[np.argmax(probability, axis=1)]
    return f1_score(truth, predicted, labels=values, average="macro", zero_division=0)


def evaluate_seed(raw, current_examples, mtl_examples, observed_lengths,
                  action_values, point_values, seed, device):
    tr.set_seed(seed)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_index, valid_index = next(
        splitter.split(current_examples, groups=current_examples["match"])
    )
    train_examples = current_examples.iloc[train_index].copy()
    valid_examples = current_examples.iloc[valid_index].copy()
    train_matches = set(train_examples["match"])
    valid_matches = set(valid_examples["match"])
    train_raw = raw[raw["match"].isin(train_matches)].copy()
    valid_raw = raw[raw["match"].isin(valid_matches)].copy()
    base_mtl_examples = mtl_examples[mtl_examples["match"].isin(train_matches)].copy()
    visible_raw, known, queries = make_virtual_data(
        valid_raw, observed_lengths, seed=30_000 + seed
    )

    print("\n" + "=" * 76)
    print(f"seed {seed}: public-best action/point + shared MTL strict hybrid")
    print("=" * 76)
    print(f"기본 학습 예제 수: {len(train_examples):,}")
    print(f"검증 query rally 수: {len(queries):,}")
    print(f"검증 공개 action/point 전이 수: {len(known):,}")

    reference_action = build_public_best_action_probability(
        raw, train_examples, tr.make_examples(raw), train_matches, valid_matches,
        train_raw, visible_raw, known, queries, action_values, seed, device,
    )
    reference_point = build_stage_point_probability(
        base_mtl_examples, train_raw, visible_raw, queries, point_values, seed
    )
    mtl_action, mtl_point = build_joint_mtl_probability(
        raw, base_mtl_examples, train_raw, valid_raw, known, queries,
        action_values, point_values, seed, device,
    )

    action_truth = queries["target_actionId"].to_numpy(dtype=int)
    point_truth = queries["target_pointId"].to_numpy(dtype=int)
    rows = []
    for action_weight in ACTION_MTL_WEIGHTS:
        action_probability = (
            (1.0 - action_weight) * reference_action + action_weight * mtl_action
        )
        action_f1 = macro_f1(action_probability, action_truth, action_values)
        for point_weight in POINT_MTL_WEIGHTS:
            point_probability = (
                (1.0 - point_weight) * reference_point + point_weight * mtl_point
            )
            point_f1 = macro_f1(point_probability, point_truth, point_values)
            rows.append({
                "seed": seed,
                "action_mtl_weight": action_weight,
                "point_mtl_weight": point_weight,
                "action_f1": action_f1,
                "point_f1": point_f1,
                # Outcome remains the public-best future-score probability.
                "fixed_outcome_excluded_score": 0.4 * action_f1 + 0.4 * point_f1,
            })
    return rows


def main():
    raw = pd.read_csv(TRAIN_PATH)
    raw["_source_row_id"] = raw.index.to_numpy(copy=True)
    test = pd.read_csv(TEST_PATH)
    current_examples = current.make_training_examples(raw)
    mtl_examples = mtl.make_examples(raw)
    action_values = sorted(current_examples["target_actionId"].unique())
    point_values = sorted(mtl_examples["target_pointId"].unique())
    observed_lengths = test.groupby("rally_uid").size().to_numpy()
    device = tr.get_device()

    print(f"사용 장치: {device}")
    print(f"CatBoost iterations: {current.ITERATIONS}")
    print(f"공유 Transformer epoch: {mtl.EPOCHS}")
    print(f"검증 seeds: {SEEDS}")
    print("기준: 현재 최고 action + stage-local point, outcome은 기존 최고를 고정")
    print(f"action MTL blend weights: {ACTION_MTL_WEIGHTS}")
    print(f"point MTL blend weights: {POINT_MTL_WEIGHTS}")

    rows = []
    for seed in SEEDS:
        rows.extend(evaluate_seed(
            raw, current_examples, mtl_examples, observed_lengths,
            action_values, point_values, seed, device,
        ))

    result = pd.DataFrame(rows)
    group_columns = ["action_mtl_weight", "point_mtl_weight"]
    summary = (
        result.groupby(group_columns, as_index=False)
        [["action_f1", "point_f1", "fixed_outcome_excluded_score"]]
        .mean()
    )
    baseline = float(summary.loc[
        summary["action_mtl_weight"].eq(0.0) & summary["point_mtl_weight"].eq(0.0),
        "fixed_outcome_excluded_score",
    ].iloc[0])
    summary["full_score_change_outcome_fixed"] = (
        summary["fixed_outcome_excluded_score"] - baseline
    )
    summary = summary.sort_values("fixed_outcome_excluded_score", ascending=False)

    baseline_by_seed = (
        result.loc[
            result["action_mtl_weight"].eq(0.0) & result["point_mtl_weight"].eq(0.0),
            ["seed", "fixed_outcome_excluded_score"],
        ]
        .set_index("seed")["fixed_outcome_excluded_score"]
    )
    best = summary.iloc[0]
    selected = result.loc[
        result["action_mtl_weight"].eq(best["action_mtl_weight"])
        & result["point_mtl_weight"].eq(best["point_mtl_weight"])
    ].copy()
    selected["seed_change"] = selected.apply(
        lambda row: row["fixed_outcome_excluded_score"] - baseline_by_seed.loc[row["seed"]],
        axis=1,
    )

    print("\n" + "=" * 76)
    print("세 seed 평균: current-best + shared action/point MTL strict blend")
    print("=" * 76)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\n최고 조합의 seed별 전체 점수 기여 변화 (outcome 고정):")
    print(selected[["seed", "action_f1", "point_f1", "seed_change"]].to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    ))

    uses_mtl = best["action_mtl_weight"] > 0 or best["point_mtl_weight"] > 0
    stable = bool((selected["seed_change"] > 0).all())
    if uses_mtl and best["full_score_change_outcome_fixed"] >= 0.006 and stable:
        print(
            "\n판정: outcome을 건드리지 않아도 세 seed에서 안정 개선입니다. "
            "이 정확한 가중치로 실제 제출 파일을 생성합니다."
        )
    else:
        print(
            "\n판정: 현재 최고 action/point 조합을 충분히 안정적으로 이기지 못했습니다. "
            "제출은 만들지 않고 현재 0.41591 후보를 유지합니다."
        )


if __name__ == "__main__":
    main()
