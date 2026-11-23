"""Last MTL test: blend MTL point probabilities into exact stage-local point.

The safe 0.41591 submission supplies actionId and serverGetPoint unchanged.
The stage-local point probability is reproduced exactly first.  If it does not
match the safe submission's point labels, the script stops before writing any
candidate.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import model_prediction_folder.multitask_prefix_transformer_validation as mtl
import model_prediction_folder.transductive_prefix_transformer_validation as tr
from model_prediction_folder.submit_history_profile_blends import (
    TRAIN_PATH, TEST_PATH, OUTPUT_DIR, make_training_examples,
)
from model_prediction_folder.submit_match_local_profile_action import (
    SPARSE_CONTEXT_RATE, sample_visible_rows,
)
from model_prediction_folder.match_local_point_validation import (
    build_safe_point_profiles, make_X, train_point_model, aligned_probabilities,
)
from model_prediction_folder.stage_local_point_validation import (
    build_stage_point_profiles, add_stage_features,
)


SAFE_PATH = Path("outputs/submission_SAFE_041591.csv")
POINT_MTL_WEIGHTS = [0.86, 0.87, 0.88, 0.89]
SEED = 42


def public_known_multitask_transitions(test):
    ordered = test.sort_values(["rally_uid", "strikeNumber"], kind="stable").copy()
    ordered["target_actionId"] = ordered.groupby("rally_uid")["actionId"].shift(-1)
    ordered["target_pointId"] = ordered.groupby("rally_uid")["pointId"].shift(-1)
    known = ordered.dropna(subset=["target_actionId", "target_pointId"]).copy()
    known["target_actionId"] = known["target_actionId"].astype(int)
    known["target_pointId"] = known["target_pointId"].astype(int)
    return known


def joint_mtl_point_probability(train, test, test_last, action_values, point_values, device):
    """Shared action+point Transformer; outcome head is deliberately unused."""
    examples = mtl.make_examples(train)
    known = public_known_multitask_transitions(test)
    category_maps = tr.build_category_maps(train, known)
    numeric_mean = train[tr.NUMERIC_COLUMNS].astype(float).mean().to_numpy(np.float32)
    numeric_std = train[tr.NUMERIC_COLUMNS].astype(float).std().to_numpy(np.float32)
    numeric_std = np.maximum(numeric_std, 1e-3)
    train_rallies, train_positions = tr.build_lookup(train)
    test_rallies, test_positions = tr.build_lookup(test)
    base_arrays = tr.build_arrays(
        examples, train_rallies, train_positions, category_maps,
        numeric_mean, numeric_std,
    )
    known_arrays = tr.build_arrays(
        known, test_rallies, test_positions, category_maps,
        numeric_mean, numeric_std,
    )
    query = test_last.copy()
    query["target_actionId"] = int(action_values[0])
    query["target_pointId"] = int(point_values[0])
    query_arrays = tr.build_arrays(
        query, test_rallies, test_positions, category_maps,
        numeric_mean, numeric_std,
    )
    train_arrays = tuple(
        np.concatenate([base_arrays[index], known_arrays[index]], axis=0)
        for index in range(3)
    )
    action_labels = np.concatenate([
        examples["target_actionId"].to_numpy(), known["target_actionId"].to_numpy()
    ])
    point_labels = np.concatenate([
        examples["target_pointId"].to_numpy(), known["target_pointId"].to_numpy()
    ])
    action_to_index = {value: index for index, value in enumerate(action_values)}
    point_to_index = {value: index for index, value in enumerate(point_values)}
    train_set = mtl.MultiTaskDataset(
        *train_arrays, action_labels, point_labels,
        np.full(len(action_labels), -1, dtype=int), action_to_index, point_to_index,
    )
    query_set = mtl.MultiTaskDataset(
        query_arrays[0], query_arrays[1], query_arrays[2],
        np.full(len(query), action_values[0], dtype=int),
        np.full(len(query), point_values[0], dtype=int),
        np.full(len(query), -1, dtype=int), action_to_index, point_to_index,
    )
    category_sizes = [len(category_maps[column]) for column in tr.TOKEN_COLUMNS]
    tr.set_seed(SEED)
    model = mtl.MultiTaskPrefixTransformer(
        category_sizes, len(action_values), len(point_values)
    ).to(device)
    print(f"공개 test 내부 action/point 전이 수: {len(known):,}")
    _, point_prob, _ = mtl.train_and_predict(
        model, train_set, query_set, action_values, point_values,
        (1.0, 1.0, 0.0), SEED,
        "joint action+point MTL Transformer (outcome excluded)", device,
    )
    return point_prob


def save_candidate(filename, point_probability, point_values, test_last, safe_submission, weight):
    point_table = pd.DataFrame({
        "rally_uid": test_last["rally_uid"].to_numpy(),
        "pointId": np.asarray(point_values)[np.argmax(point_probability, axis=1)].astype(int),
    })
    output = safe_submission.drop(columns=["pointId"]).merge(
        point_table, on="rally_uid", how="left", validate="one_to_one"
    )
    output = output[["rally_uid", "actionId", "pointId", "serverGetPoint"]]
    if output.isna().any().any():
        raise ValueError("제출 파일에 빈 값이 있습니다.")
    safe_points = safe_submission.set_index("rally_uid").loc[
        output["rally_uid"], "pointId"
    ].to_numpy(dtype=int)
    changed = (output["pointId"].to_numpy(dtype=int) != safe_points).mean()
    path = OUTPUT_DIR / filename
    output.to_csv(path, index=False)
    print(f"생성 완료: {path} | safe point와 다른 비율: {changed:.1%} | MTL point={weight:.0%}")


def main():
    if not SAFE_PATH.exists():
        raise FileNotFoundError(f"안전 기준 CSV가 없습니다: {SAFE_PATH}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    train = pd.read_csv(TRAIN_PATH).sort_values(["rally_uid", "strikeNumber"]).copy()
    test = pd.read_csv(TEST_PATH).sort_values(["rally_uid", "strikeNumber"]).copy()
    train["_source_row_id"] = train.index.to_numpy(copy=True)
    test["_source_row_id"] = test.index.to_numpy(copy=True)
    safe_submission = pd.read_csv(SAFE_PATH)
    device = tr.get_device()
    train_examples = make_training_examples(train)
    test_last = test.groupby("rally_uid", group_keys=False).tail(1).reset_index(drop=True)
    action_values = sorted(train_examples["target_actionId"].unique())
    point_values = sorted(train_examples["target_pointId"].unique())

    print(f"사용 장치: {device}")
    print(f"학습 예제 수: {len(train_examples):,}")
    print(f"제출 rally 수: {len(test_last):,}")
    print("actionId / serverGetPoint는 safe 0.41591 제출 값을 그대로 유지")

    # Exact stage-local point reproduction from submit_stage_local_point.py.
    sparse_train = sample_visible_rows(train, SPARSE_CONTEXT_RATE, seed=20261109)
    train_profiles = build_safe_point_profiles(train_examples, sparse_train, point_values)
    test_profiles = build_safe_point_profiles(test_last, test, point_values)
    train_stage_profiles = build_stage_point_profiles(
        train_examples, sparse_train, point_values, train_profiles
    )
    test_stage_profiles = build_stage_point_profiles(
        test_last, test, point_values, test_profiles
    )
    x_train = add_stage_features(
        make_X(train_examples, train_profiles, use_match_profile=True),
        train_stage_profiles,
    )
    x_test = add_stage_features(
        make_X(test_last, test_profiles, use_match_profile=True),
        test_stage_profiles,
    )
    print("\n[1/2] exact stage-local point 모델")
    model = train_point_model(
        x_train, train_examples["target_pointId"].astype(int),
        "exact stage-conditioned match-local point 모델",
    )
    stage_prob = aligned_probabilities(model, x_test, point_values)
    stage_pred = np.asarray(point_values)[np.argmax(stage_prob, axis=1)].astype(int)
    safe_point = safe_submission.set_index("rally_uid").loc[
        test_last["rally_uid"], "pointId"
    ].to_numpy(dtype=int)
    agreement = (stage_pred == safe_point).mean()
    print(f"safe 0.41591 stage-point 재현 일치율: {agreement:.2%}")
    if agreement < 0.999:
        raise RuntimeError("stage-local point 재현 실패: MTL point 후보를 만들지 않습니다.")

    print("\n[2/2] joint MTL point probability")
    mtl_point_prob = joint_mtl_point_probability(
        train, test, test_last, action_values, point_values, device
    )
    for weight in POINT_MTL_WEIGHTS:
        candidate = (1.0 - weight) * stage_prob + weight * mtl_point_prob
        suffix = f"{int(weight * 100):03d}"
        save_candidate(
            f"submission_exactbase_mtl_point{suffix}_actionSAFE.csv",
            candidate, point_values, test_last, safe_submission, weight,
        )


if __name__ == "__main__":
    main()
