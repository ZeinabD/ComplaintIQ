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
- Raw Issue (63 classes): macro-F1 stayed low across logistic regression, class-weighted
  logistic regression and LinearSVC. Changing the algorithm did not help, so the limit was
  the labels, not the model.
- Diagnostics (`reports/issue_diagnostics/`): the most confused pairs are near-duplicate
  wordings of the same issue, and small classes have low F1. Hence the grouping (v2).
- Product-aware decoding: with the true product the Issue score is an upper bound; the hard
  predicted-product variant is used for the top-1 answer, the soft variant for top-3.
  <!-- fill in the numbers from reports/issue_diagnostics/summary.csv -->

## Promotion rule (`configs/promotion_rule.yaml`, code in `src/registry/promotion.py`)
A candidate becomes champion only if ALL hold:
1. All required metrics exist and are finite.
2. `primary_score >= quality_floor` (floor: **TODO set from the first validation run**).
3. Every guard metric meets its minimum (none set yet).
4. It beats the champion's `primary_score` by at least `min_improvement` = 0.005 (absolute).
5. No protected metric drops more than its allowed amount (none set yet).
With no champion (first release) rules 1-3 apply.

How the numbers were set: the floor is a few points below the first model's validation score
so a broken retrain cannot be promoted; 0.005 is a deliberately small margin so noise alone
rarely promotes a model. Both were decided from validation results BEFORE touching the holdout.

## Holdout
The chronological holdout (complaints from 17 Nov 2020) is only evaluated once, for the final
report, with `python -m src.registry.evaluate --split holdout --allow-holdout`.

## Runs
| Run | Experiment | Dataset | Notes |
|---|---|---|---|
| 4 baseline runs, re-logged without retraining | Product / Issue Classification | v1 | `relogged_from_run_id` tag points to the local run |
| Combined model runs | ComplaintIQ - Combined Model | v2 | one run per training; registry versions carry the alias `candidate` / `champion` |

Every run records: Git commit SHA, dataset version, DVC hashes of `data/`, hyper-parameters,
metrics, the training config and the group map.
