"""High-risk screen: transductive prefix Transformer for next-action prediction.

The model encodes the latest shots of a rally.  Unlike a usual sequence model,
it also receives a match embedding.  In each virtual validation split, only
already visible intra-rally transitions from the held-out matches are appended
to training, so a new match embedding can adapt without touching its queries.
"""

from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit


DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

THREAD_COUNT = 8
SEEDS = [123, 42]
MAX_LEN = 8
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
DROPOUT = 0.15
BATCH_SIZE = 512
EPOCHS = 12
LEARNING_RATE = 2e-3

# Match is intentional: held-out match IDs are learned only through their
# visible transitions, then reused by that match's query rows.
TOKEN_COLUMNS = [
    "match", "sex", "numberGame", "gamePlayerId", "gamePlayerOtherId",
    "actionId", "pointId", "strikeId", "handId", "strengthId", "spinId",
    "positionId",
]
NUMERIC_COLUMNS = ["strikeNumber", "scoreSelf", "scoreOther"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    torch.set_num_threads(THREAD_COUNT)
    return torch.device("cpu")


def make_examples(raw):
    ordered = raw.sort_values(["rally_uid", "strikeNumber"]).copy()
    ordered["_source_row_id"] = ordered.index.to_numpy(copy=True)
    ordered["target_actionId"] = (
        ordered.groupby("rally_uid")["actionId"].shift(-1)
    )
    examples = ordered.dropna(subset=["target_actionId"]).copy()
    examples["target_actionId"] = examples["target_actionId"].astype(int)
    return examples


def make_virtual_rows(valid_raw, observed_lengths, seed):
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
        query_parts.append(query)

        if visible_count >= 2:
            known = visible.iloc[:-1].copy()
            known["target_actionId"] = (
                visible["actionId"].shift(-1).iloc[:-1].to_numpy(copy=True)
            )
            known_parts.append(known)

    known = pd.concat(known_parts, ignore_index=True)
    queries = pd.concat(query_parts, ignore_index=True)
    known["target_actionId"] = known["target_actionId"].astype(int)
    queries["target_actionId"] = queries["target_actionId"].astype(int)
    return known, queries


def value_key(value):
    return "__MISSING__" if pd.isna(value) else str(value)


def build_category_maps(base_raw, known):
    """The validation query is not used to create a category vocabulary."""
    source = pd.concat([base_raw[TOKEN_COLUMNS], known[TOKEN_COLUMNS]], ignore_index=True)
    maps = {}
    for column in TOKEN_COLUMNS:
        values = source[column].map(value_key).unique().tolist()
        maps[column] = {value: index + 1 for index, value in enumerate(values)}
    return maps


def build_lookup(raw):
    ordered = raw.sort_values(["rally_uid", "strikeNumber"]).copy()
    rallies = {}
    positions = {}
    for rally_uid, rally in ordered.groupby("rally_uid", sort=False):
        rally = rally.reset_index(drop=True)
        rallies[rally_uid] = rally
        for position, source_id in enumerate(rally["_source_row_id"]):
            positions[source_id] = position
    return rallies, positions


def build_arrays(rows, rallies, positions, category_maps, numeric_mean, numeric_std):
    n_rows = len(rows)
    categorical = np.zeros((n_rows, MAX_LEN, len(TOKEN_COLUMNS)), dtype=np.int64)
    numeric = np.zeros((n_rows, MAX_LEN, len(NUMERIC_COLUMNS)), dtype=np.float32)
    lengths = np.zeros(n_rows, dtype=np.int64)
    labels = rows["target_actionId"].to_numpy(dtype=np.int64, copy=True)

    identifiers = rows[["rally_uid", "_source_row_id"]].itertuples(
        index=False, name=None
    )
    for row_index, (rally_uid, source_id) in enumerate(identifiers):
        rally = rallies[rally_uid]
        current_position = positions[source_id]
        history = rally.iloc[max(0, current_position - MAX_LEN + 1): current_position + 1]
        length = len(history)
        lengths[row_index] = length

        for token_index, (_, shot) in enumerate(history.iterrows()):
            for feature_index, column in enumerate(TOKEN_COLUMNS):
                categorical[row_index, token_index, feature_index] = category_maps[
                    column
                ].get(value_key(shot[column]), 0)
            values = shot[NUMERIC_COLUMNS].astype(float).to_numpy(dtype=np.float32)
            numeric[row_index, token_index] = (values - numeric_mean) / numeric_std

    return categorical, numeric, lengths, labels


class ShotDataset(Dataset):
    def __init__(self, categorical, numeric, lengths, labels, action_to_index):
        self.categorical = torch.from_numpy(categorical)
        self.numeric = torch.from_numpy(numeric)
        self.lengths = torch.from_numpy(lengths)
        encoded = np.array([action_to_index[value] for value in labels], dtype=np.int64)
        self.labels = torch.from_numpy(encoded)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            self.categorical[index],
            self.numeric[index],
            self.lengths[index],
            self.labels[index],
        )


class PrefixTransformer(nn.Module):
    def __init__(self, category_sizes, num_actions):
        super().__init__()
        per_feature_dim = 24
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size + 1, per_feature_dim) for size in category_sizes]
        )
        self.token_projection = nn.Linear(
            per_feature_dim * len(TOKEN_COLUMNS), EMBED_DIM
        )
        self.numeric_projection = nn.Sequential(
            nn.Linear(len(NUMERIC_COLUMNS), EMBED_DIM),
            nn.GELU(),
            nn.Linear(EMBED_DIM, EMBED_DIM),
        )
        self.position_embedding = nn.Embedding(MAX_LEN, EMBED_DIM)
        layer = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM,
            nhead=NUM_HEADS,
            dim_feedforward=EMBED_DIM * 3,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=NUM_LAYERS)
        self.output = nn.Sequential(
            nn.LayerNorm(EMBED_DIM),
            nn.Linear(EMBED_DIM, EMBED_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(EMBED_DIM, num_actions),
        )

    def forward(self, categorical, numeric, lengths):
        pieces = [
            embedding(categorical[:, :, index])
            for index, embedding in enumerate(self.embeddings)
        ]
        tokens = self.token_projection(torch.cat(pieces, dim=-1))
        tokens = tokens + self.numeric_projection(numeric)
        positions = torch.arange(MAX_LEN, device=tokens.device).unsqueeze(0)
        tokens = tokens + self.position_embedding(positions)
        padding_mask = positions >= lengths.unsqueeze(1)
        encoded = self.encoder(tokens, src_key_padding_mask=padding_mask)
        final_index = (lengths - 1).view(-1, 1, 1).expand(-1, 1, EMBED_DIM)
        final_state = encoded.gather(1, final_index).squeeze(1)
        return self.output(final_state)


def make_loss_weights(labels, num_actions):
    counts = np.bincount(labels, minlength=num_actions).astype(np.float32)
    weights = np.sqrt(counts.max() / np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def predict(model, loader, device):
    model.eval()
    chunks = []
    with torch.no_grad():
        for categorical, numeric, lengths, _ in loader:
            logits = model(
                categorical.to(device), numeric.to(device), lengths.to(device)
            )
            chunks.append(torch.argmax(logits, dim=1).cpu().numpy())
    return np.concatenate(chunks)


def train_transformer(train_set, valid_set, category_sizes, action_values, device):
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=BATCH_SIZE, shuffle=False)
    model = PrefixTransformer(category_sizes, len(action_values)).to(device)
    loss_weights = make_loss_weights(
        train_set.labels.numpy(), len(action_values)
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
    )

    best_f1 = -1.0
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        for categorical, numeric, lengths, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                categorical.to(device), numeric.to(device), lengths.to(device)
            )
            loss = criterion(logits, labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)

        encoded_prediction = predict(model, valid_loader, device)
        true_labels = valid_set.labels.numpy()
        epoch_f1 = f1_score(
            true_labels,
            encoded_prediction,
            labels=np.arange(len(action_values)),
            average="macro",
            zero_division=0,
        )
        if epoch_f1 > best_f1:
            best_f1 = epoch_f1
            best_epoch = epoch
        print(
            f"epoch {epoch:02d}/{EPOCHS}: "
            f"train_loss={loss_sum / len(train_set):.4f}, "
            f"valid action Macro F1={epoch_f1:.4f}"
        )
    return best_f1, best_epoch


def evaluate_seed(raw, examples, observed_lengths, seed, device):
    set_seed(seed)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_index, valid_index = next(
        splitter.split(examples, groups=examples["match"])
    )
    base_examples = examples.iloc[train_index].copy()
    valid_examples = examples.iloc[valid_index].copy()
    valid_matches = set(valid_examples["match"])
    base_matches = set(base_examples["match"])
    base_raw = raw[raw["match"].isin(base_matches)].copy()
    valid_raw = raw[raw["match"].isin(valid_matches)].copy()
    known, queries = make_virtual_rows(valid_raw, observed_lengths, 90_000 + seed)

    category_maps = build_category_maps(base_raw, known)
    numeric_mean = base_raw[NUMERIC_COLUMNS].astype(float).mean().to_numpy(np.float32)
    numeric_std = base_raw[NUMERIC_COLUMNS].astype(float).std().to_numpy(np.float32)
    numeric_std = np.maximum(numeric_std, 1e-3)
    base_rallies, base_positions = build_lookup(base_raw)
    valid_rallies, valid_positions = build_lookup(valid_raw)

    base_arrays = build_arrays(
        base_examples, base_rallies, base_positions, category_maps,
        numeric_mean, numeric_std,
    )
    known_arrays = build_arrays(
        known, valid_rallies, valid_positions, category_maps,
        numeric_mean, numeric_std,
    )
    query_arrays = build_arrays(
        queries, valid_rallies, valid_positions, category_maps,
        numeric_mean, numeric_std,
    )
    train_arrays = tuple(
        np.concatenate([base_arrays[index], known_arrays[index]], axis=0)
        for index in range(4)
    )

    action_values = sorted(examples["target_actionId"].unique())
    action_to_index = {value: index for index, value in enumerate(action_values)}
    train_set = ShotDataset(*train_arrays, action_to_index)
    valid_set = ShotDataset(*query_arrays, action_to_index)
    category_sizes = [len(category_maps[column]) for column in TOKEN_COLUMNS]

    print("\n" + "=" * 72)
    print(f"seed {seed}: transductive prefix Transformer")
    print("=" * 72)
    print(f"기본 학습 예제 수: {len(base_examples):,}")
    print(f"공개 전이 추가 예제 수: {len(known):,}")
    print(f"검증 query rally 수: {len(queries):,}")
    print(f"최근 입력 길이: 최대 {MAX_LEN}타")
    best_f1, best_epoch = train_transformer(
        train_set, valid_set, category_sizes, action_values, device
    )
    print(f"seed {seed} 최고 F1: {best_f1:.4f} (epoch {best_epoch})")
    return {"seed": seed, "transformer_action_f1": best_f1, "best_epoch": best_epoch}


def main():
    raw = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    raw["_source_row_id"] = raw.index.to_numpy(copy=True)
    examples = make_examples(raw)
    observed_lengths = test.groupby("rally_uid").size().to_numpy()
    device = get_device()

    print(f"사용 장치: {device}")
    print(f"사용 스레드 수(CPU일 때): {THREAD_COUNT}")
    print(f"전체 학습 예제 수: {len(examples):,}")
    print(f"실제 test 관측 타격 중앙값: {np.median(observed_lengths):.1f}")
    print(f"Transformer: {NUM_LAYERS}층, embed={EMBED_DIM}, 최근 {MAX_LEN}타")

    results = [
        evaluate_seed(raw, examples, observed_lengths, seed, device)
        for seed in SEEDS
    ]
    summary = pd.DataFrame(results)
    print("\n" + "=" * 72)
    print("Transductive prefix Transformer 최종 결과")
    print("=" * 72)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        "\n해석: 두 seed 평균이 0.350 이상이고 한 seed만 급락하지 않을 때만 "
        "현재 최고 action과의 확률 blend 검증으로 진행합니다."
    )


if __name__ == "__main__":
    main()
