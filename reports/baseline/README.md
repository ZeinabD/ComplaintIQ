# ComplaintIQ - Baseline Results

## Dataset
- Dataset version: v2
- Evaluation split: Validation
- Product training samples: 281,128
- Product validation samples: 70,282
- Issue training samples: 280,601
- Issue validation samples: 70,151

## Product Classification

- Model: TF-IDF + Logistic Regression
- Classes: 9
- Accuracy: 0.8605
- Macro Precision: 0.8177
- Macro Recall: 0.7582
- Macro F1: 0.7833
- Weighted F1: 0.8586
- MLflow Run ID: f655be19d9fb477083348a062c877cb9

## Issue Classification

- Model: TF-IDF + Logistic Regression
- Classes: 63
- Accuracy: 0.6507
- Macro Precision: 0.4551
- Macro Recall: 0.3417
- Macro F1: 0.3666
- Weighted F1: 0.6352
- MLflow Run ID: 026f19a6b0ae4821bf496ee3288b990a

## Notes

- Both results are validation results, not final holdout results.
- The Product and Issue classifiers are separate classification tasks.
- Macro F1 is an important comparison metric because of class imbalance.
- These results are the reference point for subsequent experiments.
