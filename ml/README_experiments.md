# ComplaintIQ – experiments, metric and promotion rule

## What is being predicted
One registered model, `complaintiq-model`, answers two questions for a complaint narrative:

| Output | Classes | Model |
|---|---|---|
| Product | 9 | TF-IDF + Logistic Regression |
| Issue group | 32 (63 raw Issues, near-duplicates merged, rare ones -> "Other") | TF-IDF + Logistic Regression, then product-aware decoding |

The Issue grouping is dataset v2 (`configs/issue_groups.yaml`, frozen map in
`artifacts/issue_group_map.json`, built from training rows only).

## Primary metric
`primary_score = (Product macro-F1 + Issue-group macro-F1) / 2`, higher is better, computed
on the validation split. Macro-F1 is used because credit reporting is about half of all
complaints, so accuracy would hide failures on small classes. Both predictions are shown to
the user in the app, so both count equally.

Secondary metrics logged on every run: accuracy for both tasks, Issue-group top-3 accuracy.

## Evidence used to choose the setup (all on validation, nothing from the holdout)
**Raw Issue labels (63 classes), dataset v1:**

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression | 65.07% | 36.66% |
| Logistic Regression, class-weighted | 56.17% | 39.13% |
| LinearSVC | 64.78% | 38.23% |

Three algorithms, same ceiling: the limit was the labels, not the model. The Product model
(accuracy 86.05%, macro-F1 78.33%) is not affected.

**Diagnostics** (`reports/issue_diagnostics/`, inference only): the most confused pairs are
near-duplicate wordings of one problem, and small classes have the lowest F1. Scoring the
same models at the group level and then restricting groups to the valid products:

| Issue-group macro-F1 | raw | hard product-aware | oracle (true product) |
|---|---|---|---|
| Logistic Regression | 0.554 | 0.570 | 0.620 |
| Class-weighted LR | 0.513 | 0.548 | 0.610 |

So grouping (dataset v2) is the big gain, product-aware decoding adds a few points, and even
a perfect Product would reach only about 0.61-0.62. The remaining errors are label ambiguity.

**Combined model, first full run on dataset v2** (class-weighted Issue model, validation):
Product accuracy 0.861 / macro-F1 0.783; Issue-group accuracy 0.618 / macro-F1 0.549 /
top-3 0.866; `primary_score` 0.666. Its Product scores equal the baseline's, as they should.

## Limitations (stated so the numbers are not over-read)
- The Product and Issue splits are separate random draws, so some Issue-validation complaints
  were in the Product training set. The Product model is slightly better on those rows, which
  can inflate the product-aware Issue scores on validation a little. Candidate and champion
  are scored on the same rows, so promotion decisions stay fair; the chronological holdout is
  in no training set, so the final numbers are not affected.
- Issue groups are coarser than the CFPB's own Issue labels: the app reports groups.
- Metrics are point estimates on one split; differences below about 0.005 are noise.

## Promotion rule (`configs/promotion_rule.yaml`, code in `src/registry/promotion.py`)
A candidate becomes champion only if ALL hold:
1. All required metrics exist and are finite.
2. `primary_score >= quality_floor` (floor: **0.62**).
3. Every guard metric meets its minimum (none set yet).
4. It beats the champion's `primary_score` by at least `min_improvement` = 0.005 (absolute).
5. No protected metric drops more than its allowed amount (none set yet).
With no champion (first release) rules 1-3 apply.

How the numbers were set: the floor is a few points below the first model's validation score
so a broken retrain cannot be promoted (first model: 0.666); 0.005 is a deliberately small margin so noise alone
rarely promotes a model. Both were decided from validation results BEFORE any holdout score existed.

## Which data decides what
| Split | Used for |
|---|---|
| Train | fitting |
| Validation | every tuning decision: the Issue grouping, class weighting, the quality floor and the minimum improvement |
| Chronological holdout (from 17 Nov 2020) | the CT gates: champion and candidate are both scored on it, and nothing is ever tuned on it |

The champion and the candidate are scored on exactly the same holdout rows, always in the same
label space: Issue **groups**. A model trained on v1 labels (63 raw Issues) turns its class
probabilities into group probabilities at prediction time, so v1 and v2 models are directly
comparable. Command: `python -m src.registry.evaluate --split holdout --allow-holdout ...`.

Because the floor and the margin were fixed from validation before any holdout score existed,
the gate is not tuned to the holdout. Holdout complaints are newer than the training data, so
holdout scores can be lower than validation scores (time drift); if the first release does not
clear the floor for that reason, the floor is revised once, openly, and the reason recorded here.

## Retraining rule (`src/registry/retrain_rule.py`)
Applied in this order after the champion is scored on the selected held-out data:
1. No champion yet: train the initial release.
2. The champion was trained on a different dataset version than the one selected: train.
3. The champion's `primary_score` is below `quality_floor` (a performance drop): train.
4. Otherwise: do not train, keep the champion (the run is still logged).
If the champion exists but its metrics are missing, the rule trains.

## Continuous-training outcomes to demonstrate
| Demonstration | How |
|---|---|
| Initial release | dataset v1, raw Issue labels mapped to groups, no champion yet |
| A v2 run that retrains | dataset v2 is new for the champion (rule 2), candidate trained on grouped labels |
| Promotion | candidate clears the floor and beats the champion by at least 0.005 |
| Champion retained | a controlled weak candidate (for example `--max-rows 3000`) fails the floor; the previous champion stays and the reason is logged |
| Rollback | `python -m src.registry.registry_ops rollback`, then the app is refreshed and the version checked at `/model-info` |

Every CT run logs the retrain decision, the promotion decision with reasons and the registry
versions before and after (`src/registry/log_decision.py`).

## Runs
| Run | Experiment | Dataset | Notes |
|---|---|---|---|
| 4 baseline runs, re-logged without retraining | Product / Issue Classification | v1 | `relogged_from_run_id` tag points to the local run |
| Combined model runs | ComplaintIQ - Combined Model | v2 | one run per training; registry versions carry the alias `candidate` / `champion` |

Every run records: Git commit SHA, dataset version, DVC hashes of `data/`, hyper-parameters,
metrics, the training config and the group map.
