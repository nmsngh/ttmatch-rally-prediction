"""High-risk multi-task sequence Transformer screen for TTMatch.

One causal prefix encoder feeds three heads:
  - next actionId (Macro F1)
  - next pointId (Macro F1)
  - final serverGetPoint (ROC-AUC)

It compares three independently trained single-task encoders against two true
shared-backbone configurations.  The public test exposes internal next-action
and next-point transitions, so those are included legally with their outcome
loss masked; serverGetPoint is never taken from held-out visible rows.
No submission is generated.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset

import model_prediction_folder.transductive_prefix_transformer_validation as tr


DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SEEDS = [123, 42, 2026]
EPOCHS = 11

# Loss multipliers.  The first three are independent single-task references.
# The final two are genuine shared-backbone multi-task candidates.
TASK_CONFIGS = {
    "action_only": (1.0, 0.0, 0.0),
    "point_only": (0.0, 1.0, 0.0),
    "outcome_only": (0.0, 0.0, 1.0),
    "joint_outcome_light": (1.0, 1.0, 0.20),
    "joint_outcome_medium": (1.0, 1.0, 0.50),
}


def make_examples(raw):
    ordered = raw.sort_values(["rally_uid", "strikeNumber"], kind="stable").copy()
    ordered["target_actionId"] = ordered.groupby("rally_uid")["actionId"].shift(-1)
    ordered["target_pointId"] = ordered.groupby("rally_uid")["pointId"].shift(-1)
    examples = ordered.dropna(subset=["target_actionId", "target_pointId"]).copy()
    examples["target_actionId"] = examples["target_actionId"].astype(int)
    examples["target_pointId"] = examples["target_pointId"].astype(int)
    examples["target_outcome"] = examples["serverGetPoint"].astype(int)
    return examples


def make_virtual_data(valid_raw, observed_lengths, seed):
    """One action/point query per virtual test rally plus legal internal labels."""
    rng = np.random.default_rng(seed)
    known_parts, query_parts = [], []
    for _, rally in valid_raw.groupby("rally_uid", sort=False):
        rally = rally.sort_values("strikeNumber").reset_index(drop=True)
        if len(rally) < 2:
            continue
        possible = observed_lengths[observed_lengths <= len(rally) - 1]
        visible_count = int(rng.choice(possible)) if len(possible) else len(rally) - 1
        visible = rally.iloc[:visible_count].copy()
        query = visible.tail(1).copy()
        query["target_actionId"] = int(rally.iloc[visible_count]["actionId"])
        query["target_pointId"] = int(rally.iloc[visible_count]["pointId"])
        query["target_outcome"] = int(query["serverGetPoint"].iloc[0])
        query_parts.append(query)
        if visible_count >= 2:
            known = visible.iloc[:-1].copy()
            known["target_actionId"] = visible["actionId"].shift(-1).iloc[:-1].to_numpy(copy=True)
            known["target_pointId"] = visible["pointId"].shift(-1).iloc[:-1].to_numpy(copy=True)
            # serverGetPoint is not observable in actual test prefixes.
            known["target_outcome"] = -1
            known_parts.append(known)
    known = pd.concat(known_parts, ignore_index=True)
    queries = pd.concat(query_parts, ignore_index=True)
    known["target_actionId"] = known["target_actionId"].astype(int)
    known["target_pointId"] = known["target_pointId"].astype(int)
    queries["target_actionId"] = queries["target_actionId"].astype(int)
    queries["target_pointId"] = queries["target_pointId"].astype(int)
    queries["target_outcome"] = queries["target_outcome"].astype(int)
    return known, queries


class MultiTaskDataset(Dataset):
    def __init__(self, categorical, numeric, lengths, action_labels, point_labels,
                 outcome_labels, action_to_index, point_to_index):
        self.categorical = torch.from_numpy(categorical)
        self.numeric = torch.from_numpy(numeric)
        self.lengths = torch.from_numpy(lengths)
        self.action = torch.tensor(
            [action_to_index[int(value)] for value in action_labels], dtype=torch.long
        )
        self.point = torch.tensor(
            [point_to_index[int(value)] for value in point_labels], dtype=torch.long
        )
        self.outcome = torch.tensor(outcome_labels, dtype=torch.float32)

    def __len__(self):
        return len(self.action)

    def __getitem__(self, index):
        return (
            self.categorical[index], self.numeric[index], self.lengths[index],
            self.action[index], self.point[index], self.outcome[index],
        )


class MultiTaskPrefixTransformer(nn.Module):
    def __init__(self, category_sizes, n_actions, n_points):
        super().__init__()
        per_feature_dim = 24
        self.embeddings = nn.ModuleList([
            nn.Embedding(size + 1, per_feature_dim, padding_idx=0)
            for size in category_sizes
        ])
        self.token_projection = nn.Linear(
            per_feature_dim * len(tr.TOKEN_COLUMNS), tr.EMBED_DIM
        )
        self.numeric_projection = nn.Sequential(
            nn.Linear(len(tr.NUMERIC_COLUMNS), tr.EMBED_DIM),
            nn.GELU(),
            nn.Linear(tr.EMBED_DIM, tr.EMBED_DIM),
        )
        self.position_embedding = nn.Embedding(tr.MAX_LEN, tr.EMBED_DIM)
        layer = nn.TransformerEncoderLayer(
            d_model=tr.EMBED_DIM, nhead=tr.NUM_HEADS,
            dim_feedforward=tr.EMBED_DIM * 3, dropout=tr.DROPOUT,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=tr.NUM_LAYERS)

        def head(output_size):
            return nn.Sequential(
                nn.LayerNorm(tr.EMBED_DIM), nn.Linear(tr.EMBED_DIM, tr.EMBED_DIM),
                nn.GELU(), nn.Dropout(tr.DROPOUT), nn.Linear(tr.EMBED_DIM, output_size),
            )

        self.action_head = head(n_actions)
        self.point_head = head(n_points)
        self.outcome_head = head(1)

    def forward(self, categorical, numeric, lengths):
        pieces = [
            embedding(categorical[:, :, index])
            for index, embedding in enumerate(self.embeddings)
        ]
        tokens = self.token_projection(torch.cat(pieces, dim=-1))
        tokens = tokens + self.numeric_projection(numeric)
        positions = torch.arange(tr.MAX_LEN, device=tokens.device).unsqueeze(0)
        tokens = tokens + self.position_embedding(positions)
        padding_mask = positions >= lengths.unsqueeze(1)
        encoded = self.encoder(tokens, src_key_padding_mask=padding_mask)
        final_index = (lengths - 1).view(-1, 1, 1).expand(-1, 1, tr.EMBED_DIM)
        state = encoded.gather(1, final_index).squeeze(1)
        return self.action_head(state), self.point_head(state), self.outcome_head(state).squeeze(1)


def class_weights(labels, class_count):
    counts = np.bincount(labels.numpy(), minlength=class_count).astype(np.float32)
    weights = np.sqrt(counts.max() / np.maximum(counts, 1.0))
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def predict(model, dataset, device):
    loader = DataLoader(dataset, batch_size=tr.BATCH_SIZE, shuffle=False)
    action_chunks, point_chunks, outcome_chunks = [], [], []
    model.eval()
    with torch.no_grad():
        for categorical, numeric, lengths, *_ in loader:
            action_logits, point_logits, outcome_logit = model(
                categorical.to(device), numeric.to(device), lengths.to(device)
            )
            action_chunks.append(torch.softmax(action_logits, dim=1).cpu().numpy())
            point_chunks.append(torch.softmax(point_logits, dim=1).cpu().numpy())
            outcome_chunks.append(torch.sigmoid(outcome_logit).cpu().numpy())
    return (
        np.concatenate(action_chunks), np.concatenate(point_chunks),
        np.concatenate(outcome_chunks),
    )


def train_and_predict(model, train_set, query_set, action_values, point_values,
                      task_weights, seed, label, device):
    tr.set_seed(seed)
    loader = DataLoader(train_set, batch_size=tr.BATCH_SIZE, shuffle=True)
    action_criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_set.action, len(action_values)).to(device)
    )
    point_criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_set.point, len(point_values)).to(device)
    )
    outcome_criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr.LEARNING_RATE, weight_decay=1e-4)
    action_weight, point_weight, outcome_weight = task_weights
    print(f"\n학습 중: {label} | loss=(action {action_weight:g}, point {point_weight:g}, outcome {outcome_weight:g})")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, rows_seen = 0.0, 0
        for categorical, numeric, lengths, action, point, outcome in loader:
            optimizer.zero_grad(set_to_none=True)
            action_logits, point_logits, outcome_logit = model(
                categorical.to(device), numeric.to(device), lengths.to(device)
            )
            loss = torch.zeros((), device=device)
            if action_weight:
                loss = loss + action_weight * action_criterion(action_logits, action.to(device))
            if point_weight:
                loss = loss + point_weight * point_criterion(point_logits, point.to(device))
            if outcome_weight:
                mask = outcome.ge(0)
                if mask.any():
                    loss = loss + outcome_weight * outcome_criterion(
                        outcome_logit[mask.to(device)], outcome[mask].to(device)
                    )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(action)
            rows_seen += len(action)
        if epoch in {1, 5, EPOCHS}:
            print(f"epoch {epoch:02d}/{EPOCHS}: weighted_train_loss={loss_sum / rows_seen:.4f}")
    return predict(model, query_set, device)


def metrics(action_probability, point_probability, outcome_probability, query,
            action_values, point_values):
    action_pred = np.asarray(action_values)[np.argmax(action_probability, axis=1)]
    point_pred = np.asarray(point_values)[np.argmax(point_probability, axis=1)]
    action_f1 = f1_score(query["target_actionId"], action_pred, labels=action_values,
                         average="macro", zero_division=0)
    point_f1 = f1_score(query["target_pointId"], point_pred, labels=point_values,
                        average="macro", zero_division=0)
    outcome_auc = roc_auc_score(query["target_outcome"], outcome_probability)
    return action_f1, point_f1, outcome_auc


def evaluate_seed(raw, examples, observed_lengths, action_values, point_values, seed, device):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_index, valid_index = next(splitter.split(examples, groups=examples["match"]))
    base_examples = examples.iloc[train_index].copy()
    valid_matches = set(examples.iloc[valid_index]["match"])
    base_matches = set(base_examples["match"])
    base_raw = raw[raw["match"].isin(base_matches)].copy()
    valid_raw = raw[raw["match"].isin(valid_matches)].copy()
    known, query = make_virtual_data(valid_raw, observed_lengths, 180_000 + seed)

    category_maps = tr.build_category_maps(base_raw, known)
    numeric_mean = base_raw[tr.NUMERIC_COLUMNS].astype(float).mean().to_numpy(np.float32)
    numeric_std = base_raw[tr.NUMERIC_COLUMNS].astype(float).std().to_numpy(np.float32)
    numeric_std = np.maximum(numeric_std, 1e-3)
    base_rallies, base_positions = tr.build_lookup(base_raw)
    valid_rallies, valid_positions = tr.build_lookup(valid_raw)
    base_arrays = tr.build_arrays(
        base_examples, base_rallies, base_positions, category_maps, numeric_mean, numeric_std
    )
    known_arrays = tr.build_arrays(
        known, valid_rallies, valid_positions, category_maps, numeric_mean, numeric_std
    )
    query_arrays = tr.build_arrays(
        query, valid_rallies, valid_positions, category_maps, numeric_mean, numeric_std
    )
    action_labels = np.concatenate([
        base_examples["target_actionId"].to_numpy(), known["target_actionId"].to_numpy()
    ])
    point_labels = np.concatenate([
        base_examples["target_pointId"].to_numpy(), known["target_pointId"].to_numpy()
    ])
    outcome_labels = np.concatenate([
        base_examples["target_outcome"].to_numpy(), np.full(len(known), -1, dtype=int)
    ])
    train_arrays = tuple(
        np.concatenate([base_arrays[index], known_arrays[index]], axis=0)
        for index in range(3)
    )
    action_to_index = {value: index for index, value in enumerate(action_values)}
    point_to_index = {value: index for index, value in enumerate(point_values)}
    train_set = MultiTaskDataset(
        *train_arrays, action_labels, point_labels, outcome_labels,
        action_to_index, point_to_index,
    )
    query_set = MultiTaskDataset(
        query_arrays[0], query_arrays[1], query_arrays[2],
        query["target_actionId"].to_numpy(), query["target_pointId"].to_numpy(),
        query["target_outcome"].to_numpy(), action_to_index, point_to_index,
    )
    category_sizes = [len(category_maps[column]) for column in tr.TOKEN_COLUMNS]

    print("\n" + "=" * 72)
    print(f"seed {seed}: shared multi-task prefix Transformer")
    print("=" * 72)
    print(f"기본 학습 예제 수: {len(base_examples):,}")
    print(f"공개 action/point 전이 추가 예제 수: {len(known):,} (outcome loss masked)")
    print(f"검증 query rally 수: {len(query):,}")

    rows = []
    for name, weights in TASK_CONFIGS.items():
        tr.set_seed(seed)
        model = MultiTaskPrefixTransformer(
            category_sizes, len(action_values), len(point_values)
        ).to(device)
        probabilities = train_and_predict(
            model, train_set, query_set, action_values, point_values,
            weights, seed, name, device,
        )
        action_f1, point_f1, outcome_auc = metrics(
            *probabilities, query, action_values, point_values
        )
        rows.append({
            "seed": seed, "configuration": name,
            "action_f1": action_f1, "point_f1": point_f1, "outcome_auc": outcome_auc,
            "proxy_score": 0.4 * action_f1 + 0.4 * point_f1 + 0.2 * outcome_auc,
        })
    return rows


def main():
    raw = pd.read_csv(TRAIN_PATH)
    raw["_source_row_id"] = raw.index.to_numpy(copy=True)
    test = pd.read_csv(TEST_PATH)
    examples = make_examples(raw)
    action_values = sorted(examples["target_actionId"].unique())
    point_values = sorted(examples["target_pointId"].unique())
    observed_lengths = test.groupby("rally_uid").size().to_numpy()
    device = tr.get_device()

    print(f"사용 장치: {device}")
    print(f"Transformer: {tr.NUM_LAYERS}층, embed={tr.EMBED_DIM}, 최근 {tr.MAX_LEN}타")
    print(f"고정 epoch: {EPOCHS}")
    print(f"검증 seeds: {SEEDS}")
    print(f"전체 next-shot 학습 예제 수: {len(examples):,}")
    print("주의: proxy score는 같은 virtual query 내 multi-task 비교용입니다. public score와 직접 비교하지 않습니다.")

    rows = []
    for seed in SEEDS:
        rows.extend(evaluate_seed(raw, examples, observed_lengths, action_values, point_values, seed, device))
    result = pd.DataFrame(rows)
    summary = result.groupby("configuration", as_index=False).mean(numeric_only=True)
    separate = summary.set_index("configuration").loc[
        ["action_only", "point_only", "outcome_only"]
    ]
    separate_proxy = (
        0.4 * separate.loc["action_only", "action_f1"]
        + 0.4 * separate.loc["point_only", "point_f1"]
        + 0.2 * separate.loc["outcome_only", "outcome_auc"]
    )
    summary["change_vs_separate_heads"] = summary["proxy_score"] - separate_proxy
    summary = summary.sort_values("proxy_score", ascending=False)
    per_seed = result.pivot(index="configuration", columns="seed", values="proxy_score").reset_index()

    print("\n" + "=" * 72)
    print("세 seed 평균: shared multi-task Transformer")
    print("=" * 72)
    print(summary[[
        "configuration", "action_f1", "point_f1", "outcome_auc", "proxy_score", "change_vs_separate_heads"
    ]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\n독립 single-task head 조합 proxy: {separate_proxy:.4f}")
    print("\nseed별 proxy score:")
    print(per_seed.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    joint = summary[summary["configuration"].str.startswith("joint_")].iloc[0]
    joint_name = joint["configuration"]
    joint_seed = per_seed.loc[per_seed["configuration"].eq(joint_name)].iloc[0]
    separate_per_seed = []
    for seed in SEEDS:
        table = result.set_index(["seed", "configuration"])
        separate_per_seed.append(
            0.4 * table.loc[(seed, "action_only"), "action_f1"]
            + 0.4 * table.loc[(seed, "point_only"), "point_f1"]
            + 0.2 * table.loc[(seed, "outcome_only"), "outcome_auc"]
        )
    stable = all(joint_seed[seed] - baseline >= 0.006 for seed, baseline in zip(SEEDS, separate_per_seed))
    if joint["change_vs_separate_heads"] >= 0.012 and stable:
        print("\n판정: shared multi-task backbone이 독립 head 조합을 세 seed에서 안정적으로 이깁니다. 현재 best branches와의 엄격한 hybrid 검증으로 진행합니다.")
    else:
        print("\n판정: multi-task 공유 표현이 독립 학습을 충분히 안정적으로 이기지 못했습니다. 제출 후보로 진행하지 않습니다.")


if __name__ == "__main__":
    main()
