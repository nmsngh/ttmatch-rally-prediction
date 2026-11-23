"""Strict validation of Transformer blended with the current-best action stack.

Current-best action = 50% history/profile+match-local stack and 50% public
transition CatBoost.  This script reconstructs that stack using virtual
visible prefixes, then compares it with fixed-epoch Transformer blends.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader

import model_prediction_folder.transductive_prefix_transformer_validation as tr
from model_prediction_folder.submit_history_profile_blends import (
    BASE_FEATURES,
    add_history,
    add_player_profile,
    aligned_action_probabilities,
    build_player_action_profile,
    make_training_examples,
    make_X,
)
from model_prediction_folder.submit_match_local_profile_action import (
    SPARSE_CONTEXT_RATE,
    build_safe_profiles,
    make_model_input,
    sample_visible_rows,
)


DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

THREAD_COUNT = 8
ITERATIONS = 150
SEEDS = [123, 42]
ADAPT_WEIGHT = 4.0
FIXED_TRANSFORMER_EPOCHS = 11
TRANSFORMER_WEIGHTS = [0.0, 0.25, 0.50, 0.75, 1.0]

ADAPT_FEATURES = ["match"] + BASE_FEATURES
ADAPT_CATEGORICAL = [
    "match", "sex", "gamePlayerId", "gamePlayerOtherId", "strikeId",
    "handId", "strengthId", "spinId", "pointId", "actionId", "positionId",
]
LOCAL_CATEGORICAL = [
    "sex", "gamePlayerId", "gamePlayerOtherId", "strikeId", "handId",
    "strengthId", "spinId", "pointId", "actionId", "positionId",
]


def train_catboost(x_train, y_train, categorical_columns, title, sample_weight=None):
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
        cat_features=categorical_columns,
        sample_weight=sample_weight,
    )
    return model


def make_adapt_x(frame):
    x = frame[ADAPT_FEATURES].copy()
    for column in ADAPT_CATEGORICAL:
        x[column] = x[column].astype("string").fillna("MISSING").astype(str)
    return x


def aligned_probabilities(model, x, action_values):
    raw = model.predict_proba(x)
    output = np.zeros((len(x), len(action_values)), dtype=float)
    lookup = {value: index for index, value in enumerate(action_values)}
    for source_index, value in enumerate(model.classes_):
        value = int(value)
        if value in lookup:
            output[:, lookup[value]] = raw[:, source_index]
    return output


def macro_f1(probabilities, y_true, action_values):
    prediction = np.asarray(action_values)[np.argmax(probabilities, axis=1)]
    return f1_score(
        y_true,
        prediction,
        labels=action_values,
        average="macro",
        zero_division=0,
    )


def make_virtual_data(valid_raw, observed_lengths, seed):
    """Visible prefixes, their legal internal labels, and one hidden query/rally."""
    rng = np.random.default_rng(seed)
    visible_parts, known_parts, target_parts = [], [], []

    for rally_uid, rally in valid_raw.groupby("rally_uid", sort=False):
        rally = rally.sort_values("strikeNumber").reset_index(drop=True)
        if len(rally) < 2:
            continue
        eligible = observed_lengths[observed_lengths <= len(rally) - 1]
        visible_count = int(rng.choice(eligible)) if len(eligible) else len(rally) - 1
        visible = rally.iloc[:visible_count].copy()
        visible_parts.append(visible)
        target_parts.append(
            {
                "rally_uid": rally_uid,
                "target_actionId": int(rally.iloc[visible_count]["actionId"]),
            }
        )
        if visible_count >= 2:
            known = visible.iloc[:-1].copy()
            known["target_actionId"] = (
                visible["actionId"].shift(-1).iloc[:-1].to_numpy(copy=True)
            )
            known_parts.append(known)

    visible_raw = pd.concat(visible_parts, ignore_index=True)
    known = pd.concat(known_parts, ignore_index=True)
    targets = pd.DataFrame(target_parts)
    visible_with_history = add_history(visible_raw)
    queries = (
        visible_with_history.sort_values(["rally_uid", "strikeNumber"])
        .groupby("rally_uid", as_index=False)
        .tail(1)
        .merge(targets, on="rally_uid", how="inner", validate="one_to_one")
        .reset_index(drop=True)
    )
    known["target_actionId"] = known["target_actionId"].astype(int)
    queries["target_actionId"] = queries["target_actionId"].astype(int)
    return visible_raw, known, queries


def transformer_probabilities(model, dataset, device):
    loader = DataLoader(dataset, batch_size=tr.BATCH_SIZE, shuffle=False)
    model.eval()
    output = []
    with torch.no_grad():
        for categorical, numeric, lengths, _ in loader:
            logits = model(
                categorical.to(device), numeric.to(device), lengths.to(device)
            )
            output.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(output)


def train_fixed_transformer(train_set, query_set, category_sizes, action_values, device):
    model = tr.PrefixTransformer(category_sizes, len(action_values)).to(device)
    loader = DataLoader(train_set, batch_size=tr.BATCH_SIZE, shuffle=True)
    loss_weights = tr.make_loss_weights(
        train_set.labels.numpy(), len(action_values)
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tr.LEARNING_RATE, weight_decay=1e-4
    )

    print(f"\n학습 중: 고정 epoch={FIXED_TRANSFORMER_EPOCHS} Transformer")
    for epoch in range(1, FIXED_TRANSFORMER_EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        for categorical, numeric, lengths, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                categorical.to(device), numeric.to(device), lengths.to(device)
            )
            loss = criterion(logits, labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
        if epoch in {1, 5, FIXED_TRANSFORMER_EPOCHS}:
            print(
                f"epoch {epoch:02d}/{FIXED_TRANSFORMER_EPOCHS}: "
                f"train_loss={loss_sum / len(train_set):.4f}"
            )
    return transformer_probabilities(model, query_set, device)


def get_transformer_probability(
    raw, transformer_examples, train_matches, valid_matches, known, queries,
    action_values, device,
):
    base_examples = transformer_examples[
        transformer_examples["match"].isin(train_matches)
    ].copy()
    base_raw = raw[raw["match"].isin(train_matches)].copy()
    valid_raw = raw[raw["match"].isin(valid_matches)].copy()
    category_maps = tr.build_category_maps(base_raw, known)
    numeric_mean = base_raw[tr.NUMERIC_COLUMNS].astype(float).mean().to_numpy(np.float32)
    numeric_std = base_raw[tr.NUMERIC_COLUMNS].astype(float).std().to_numpy(np.float32)
    numeric_std = np.maximum(numeric_std, 1e-3)
    base_rallies, base_positions = tr.build_lookup(base_raw)
    valid_rallies, valid_positions = tr.build_lookup(valid_raw)
    base_arrays = tr.build_arrays(
        base_examples, base_rallies, base_positions, category_maps,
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
        for index in range(4)
    )
    action_to_index = {value: index for index, value in enumerate(action_values)}
    train_set = tr.ShotDataset(*train_arrays, action_to_index)
    query_set = tr.ShotDataset(*query_arrays, action_to_index)
    category_sizes = [len(category_maps[column]) for column in tr.TOKEN_COLUMNS]
    return train_fixed_transformer(
        train_set, query_set, category_sizes, action_values, device
    )


def evaluate_seed(raw, current_examples, transformer_examples, observed_lengths,
                  action_values, seed, device):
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
    visible_raw, known, queries = make_virtual_data(
        valid_raw, observed_lengths, seed=30_000 + seed
    )

    print("\n" + "=" * 72)
    print(f"seed {seed}: current-best action + Transformer hybrid")
    print("=" * 72)
    print(f"기본 학습 예제 수: {len(train_examples):,}")
    print(f"검증 query rally 수: {len(queries):,}")
    print(f"검증 공개 전이 수: {len(known):,}")

    # A. history/profile component, sourced only from train plus visible rows.
    profile_source = pd.concat([train_raw, visible_raw], ignore_index=True)
    player_profile, global_rates = build_player_action_profile(
        profile_source, action_values
    )
    profile_columns = [
        f"next_player_action_rate_{int(value)}" for value in action_values
    ] + ["next_player_profile_count"]
    train_profile = add_player_profile(
        train_examples, player_profile, global_rates, action_values
    )
    query_profile = add_player_profile(
        queries, player_profile, global_rates, action_values
    )

    x_base, cats_base = make_X(train_examples)
    x_query_base, _ = make_X(queries)
    base_model = train_catboost(
        x_base, train_examples["target_actionId"], cats_base,
        "history075: baseline action 모델",
    )
    base_prob = aligned_action_probabilities(base_model, x_query_base, action_values)

    x_global, cats_global = make_X(
        train_profile, profile_columns=profile_columns, use_history=False
    )
    x_query_global, _ = make_X(
        query_profile, profile_columns=profile_columns, use_history=False
    )
    global_model = train_catboost(
        x_global, train_profile["target_actionId"], cats_global,
        "history075: global player-profile action 모델",
    )
    global_prob = aligned_action_probabilities(
        global_model, x_query_global, action_values
    )

    x_history, cats_history = make_X(
        train_profile, profile_columns=profile_columns, use_history=True
    )
    x_query_history, _ = make_X(
        query_profile, profile_columns=profile_columns, use_history=True
    )
    history_model = train_catboost(
        x_history, train_profile["target_actionId"], cats_history,
        "history075: recent-two-shot history action 모델",
    )
    history_prob = aligned_action_probabilities(
        history_model, x_query_history, action_values
    )
    history075_prob = 0.125 * base_prob + 0.125 * global_prob + 0.75 * history_prob

    # B. Match-local player profile component.
    sparse_train = sample_visible_rows(
        train_raw, SPARSE_CONTEXT_RATE, seed=10_000 + seed
    )
    local_train_profiles = build_safe_profiles(
        train_examples, sparse_train, action_values
    )
    local_query_profiles = build_safe_profiles(queries, visible_raw, action_values)
    x_local = make_model_input(train_examples, local_train_profiles, use_match_profile=True)
    x_query_local = make_model_input(queries, local_query_profiles, use_match_profile=True)
    local_model = train_catboost(
        x_local, train_examples["target_actionId"],
        [column for column in x_local.columns if column in LOCAL_CATEGORICAL],
        "current-best: match-local action 모델",
    )
    local_prob = aligned_probabilities(local_model, x_query_local, action_values)
    history_local_prob = 0.40 * history075_prob + 0.60 * local_prob

    # C. Public-transition adaptation, then reproduce the public winner's 50/50 mix.
    x_adapt_train = make_adapt_x(train_examples)
    x_adapt_known = make_adapt_x(known)
    x_adapt_query = make_adapt_x(queries)
    adapt_x = pd.concat([x_adapt_train, x_adapt_known], ignore_index=True)
    adapt_y = pd.concat(
        [
            train_examples["target_actionId"].reset_index(drop=True),
            known["target_actionId"].reset_index(drop=True),
        ],
        ignore_index=True,
    )
    adapt_weights = np.concatenate(
        [
            np.ones(len(x_adapt_train), dtype=float),
            np.full(len(x_adapt_known), ADAPT_WEIGHT, dtype=float),
        ]
    )
    adapt_model = train_catboost(
        adapt_x, adapt_y, ADAPT_CATEGORICAL,
        "public-transition adaptation action 모델",
        sample_weight=adapt_weights,
    )
    adapt_prob = aligned_probabilities(adapt_model, x_adapt_query, action_values)
    current_best_prob = 0.50 * history_local_prob + 0.50 * adapt_prob

    # D. High-risk Transformer using the identical visible rows and labels.
    transformer_prob = get_transformer_probability(
        raw, transformer_examples, train_matches, valid_matches,
        known, queries, action_values, device,
    )

    y_true = queries["target_actionId"].to_numpy(dtype=int, copy=True)
    rows = []
    for transformer_weight in TRANSFORMER_WEIGHTS:
        blended = (
            (1.0 - transformer_weight) * current_best_prob
            + transformer_weight * transformer_prob
        )
        rows.append(
            {
                "seed": seed,
                "transformer_weight": transformer_weight,
                "action_f1": macro_f1(blended, y_true, action_values),
            }
        )
    return rows


def main():
    raw = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    raw["_source_row_id"] = raw.index.to_numpy(copy=True)
    current_examples = make_training_examples(raw)
    transformer_examples = tr.make_examples(raw)
    action_values = sorted(current_examples["target_actionId"].unique())
    observed_lengths = test.groupby("rally_uid").size().to_numpy()
    device = tr.get_device()

    print(f"사용 장치: {device}")
    print(f"CatBoost iterations: {ITERATIONS}")
    print(f"Transformer 고정 epoch: {FIXED_TRANSFORMER_EPOCHS}")
    print(f"전체 학습 예제 수: {len(current_examples):,}")

    rows = []
    for seed in SEEDS:
        rows.extend(
            evaluate_seed(
                raw, current_examples, transformer_examples, observed_lengths,
                action_values, seed, device,
            )
        )

    result = pd.DataFrame(rows)
    summary = result.groupby("transformer_weight", as_index=False)["action_f1"].mean()
    baseline = float(summary.loc[
        summary["transformer_weight"].eq(0.0), "action_f1"
    ].iloc[0])
    summary["change_vs_current_best"] = summary["action_f1"] - baseline
    summary["estimated_score_change"] = 0.4 * summary["change_vs_current_best"]

    per_seed = result.pivot(
        index="transformer_weight", columns="seed", values="action_f1"
    ).reset_index()
    for seed in SEEDS:
        per_seed[f"seed_{seed}_change"] = (
            per_seed[seed] - float(per_seed.loc[
                per_seed["transformer_weight"].eq(0.0), seed
            ].iloc[0])
        )

    print("\n" + "=" * 72)
    print("두 seed 평균: current-best action + Transformer blend")
    print("=" * 72)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nseed별 변화:")
    print(per_seed.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    best = summary.loc[summary["action_f1"].idxmax()]
    best_weight = best["transformer_weight"]
    seed_row = per_seed.loc[per_seed["transformer_weight"].eq(best_weight)].iloc[0]
    stable = all(seed_row[f"seed_{seed}_change"] > 0 for seed in SEEDS)
    if best_weight > 0 and best["change_vs_current_best"] > 0.01 and stable:
        print(
            "\n판정: 두 seed에서 current-best를 안정적으로 개선합니다. "
            "실제 제출 후보 생성으로 진행합니다."
        )
    else:
        print(
            "\n판정: current-best 대비 충분히 안정적인 개선이 아닙니다. "
            "Transformer는 제출 후보로 진행하지 않습니다."
        )


if __name__ == "__main__":
    main()
