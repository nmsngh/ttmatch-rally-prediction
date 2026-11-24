# TTMatch Next-Shot Prediction

This project predicts the next shot in a table tennis rally from its observed prefix. It also estimates the probability that the server wins the rally. The final submission placed **21st out of 55**. (Kaggle Competition in NCU)

| Final submission | Public score | Private score | Final rank |
| --- | ---: | ---: | ---: |
| Terminal soft blend w050 | 0.42950 | 0.38425 | 21/55 |

## Task and preprocessing

For each rally prefix, the model predicts the next shot's `actionId` and `pointId`, and the server's eventual win probability, `serverGetPoint`. The two next-shot labels are evaluated with macro F1 and the rally outcome with ROC AUC.

The code sorts each rally by `strikeNumber` and shifts the shot labels forward within `rally_uid`. Each training prefix ends at the current shot and receives the labels of the following shot. Rows without a recorded next shot are excluded from next-shot training. Categorical shot attributes are mapped to token IDs, and numeric features are standardized using training statistics. The last visible shot of each test rally defines the prediction prefix.

## Match-disjoint validation

Three development splits use seeds 123, 42, and 2026 and hold out 20% of match groups per split. Entire matches stay on one side of each split. Held-out rally prefixes approximate the test prefix-length distribution, with the next hidden shot supplying the label. Five fixed blend weights were compared using point macro F1 on these splits.

## Final method

The final generator preserves the reference submission's `actionId` and `serverGetPoint` values. Its baseline point distribution combines 86% multi-task learning (MTL) Transformer probabilities and 14% stage-local point probabilities.

A second MTL Transformer estimates the probability of point class zero and the conditional distribution over nonzero point classes. Class zero serves as a proxy for the near-terminal regime. The final point prediction is the argmax of an equal-weight soft blend of the baseline and terminal/continue distributions.

```text
P(final point) = 0.50 × P(baseline point) + 0.50 × P(terminal/continue point)
```

## Setup and execution

From the repository root, create a Python 3.11 environment and install the dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Competition data, precomputed probability artifacts, and submission CSVs are excluded. Running the original entry point requires local copies of the authorized artifacts at the relative paths below.

| Local path | Required inputs |
| --- | --- |
| `data/` | `sample_submission.csv` |
| `outputs/` | `submission_exactbase_mtl_point086_actionSAFE.csv` and `submission_SAFE_041591.csv` |
| `outputs/final_terminal_softblend_v1/` | `decision.json` from the original run |
| `outputs/matched_context_v1/` | `split{seed}_arrays.npz`, `split{seed}_queries.csv`, and `split{seed}_stage.npz` |
| `outputs/population_structure_validation_v1/` | `split{seed}_baseline.npz` |
| `outputs/terminal_regime_v1/` | `development.json`, `split{seed}.npz`, and `test.npz` |
| `outputs/structural_point_v1/` | `test_mps_probabilities.npz` |

Use seeds 123, 42, and 2026 for the split files. Generation verifies those files against the hashes in the saved decision. With the artifacts in place, run validation and final inference from the repository root.

```bash
python -m model_prediction_folder.final_terminal_softblend
python -m model_prediction_folder.final_terminal_softblend --generate
```

The generator writes `outputs/submission_FINAL_terminal_softblend_w050_base086.csv` and the other selected candidate, w075. Use a fresh run directory for generation because the script creates both CSVs exclusively. Full model retraining requires the original competition data. The terminal model's refit path also requires PyTorch MPS on Apple Silicon.

## Limitations

The final public score was 0.42950 and the private score was 0.38425. The leaderboards use different test subsets, so the 0.04525 gap cannot be interpreted as a direct measure of a change in generalization performance. The local blend comparison measures point macro F1, while the leaderboard combines point, action, and outcome performance.

## AI assistance

ChatGPT and Codex assisted with implementation, debugging, code review, experiment scripting, dependency tracing, and documentation drafting. The author reviewed the data, ran the experiments, interpreted validation and leaderboard results, and selected the final submissions.
