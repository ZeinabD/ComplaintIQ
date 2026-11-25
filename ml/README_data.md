
# ComplaintIQ — Dataset Documentation

## 1. Dataset Source

- **Dataset:** CFPB Consumer Complaint Database
- **Source:** Consumer Financial Protection Bureau (CFPB)
- **Snapshot period:** May 2018 – April 2021
- **Original format:** CSV
- **Original file:** `CCDB_Export_2_May_2018_through_April_2021.csv`
- **License/source terms:** To be verified from the official CFPB dataset documentation before final submission.

## 2. Dataset Version 1

Dataset v1 represents the initial CFPB snapshot used for ComplaintIQ.

### Raw dataset

- Total records: 1,041,632

### Processed dataset

The preparation script (`src/data/prepare.py`) performs the following operations:

1. Selects the five required columns:
   - Complaint ID
   - Date received
   - Product
   - Issue
   - Consumer complaint narrative
2. Removes records with missing narratives.
3. Removes records with missing Product or Issue labels.
4. Removes duplicate Complaint IDs.
5. Trims whitespace and normalizes repeated whitespace in narratives.
6. Removes empty narratives.

### Processing results

- Final records: 439,860
- Product categories: 9
- Issue categories: 80
- Missing values: 0
- Duplicate Complaint IDs: 0
- Empty narratives: 0

### Text statistics

- Average narrative length: approximately 189 words.
- Median narrative length: 122 words.
- Narratives with five words or fewer: 1,373 (0.31%).

## 3. Label Distribution and Class Imbalance

The Product classification task contains 9 categories.

The Issue classification task contains 80 categories and has a more pronounced class imbalance.

Some Issue categories have very few examples. Training a classifier on extremely rare categories may produce unreliable predictions.

For the initial Issue classifier, we use a minimum threshold of 100 examples in the development period.

- Eligible Issue categories: 63
- Excluded Issue categories: 17
- Complaints in eligible development categories: 350,752

This filtering is applied only when preparing the Issue classification partitions. The original processed dataset retains all 80 Issue categories.

The Product classifier retains all 9 categories.

## 4. Dataset Splitting

Splitting is implemented in `src/data/split.py`.

### 4.1 Chronological development and holdout split

The dataset covers complaints received between May 1, 2018 and April 30, 2021.

To evaluate performance on future complaints, we use a chronological split:

- **Cutoff date:** November 17, 2020
- **Development period:** Before November 17, 2020
- **Holdout period:** November 17, 2020 onward

| Partition | Complaints | Percentage |
|---|---:|---:|
| Development | 351,410 | 79.89% |
| Holdout | 88,450 | 20.11% |
| Total | 439,860 | 100% |

The holdout is reserved for final evaluation and candidate-versus-champion comparison. It must not be used for model training or hyperparameter tuning.

### 4.2 Training and validation split

The development period is divided into:

- 80% training
- 20% validation

We use `train_test_split` with `stratify` to preserve the target-label proportions in each task's training and validation partitions.

The random seed is fixed at 42 for reproducibility.

Product and Issue have separate stratified training and validation partitions because they are different prediction targets.

Both tasks use the same chronological holdout period.

### 4.3 Product classification partitions

All 9 Product categories are retained.

| Partition | Complaints |
|---|---:|
| Training | 281,128 |
| Validation | 70,282 |
| Holdout | 88,450 |

### 4.4 Issue classification partitions

Only the 63 Issue categories with at least 100 development examples are retained.

| Partition | Complaints |
|---|---:|
| Training | 280,601 |
| Validation | 70,151 |
| Holdout | 88,319 |

The Issue holdout contains fewer complaints than the complete chronological holdout because complaints belonging to the 17 excluded Issue categories are not included in this classification task.

### 4.5 Split validation

The splitting script checks that:

- No complaint ID appears in multiple partitions of the same classification task.
- All Product complaints are assigned to exactly one Product partition.
- All complaints belonging to eligible Issue categories are assigned to exactly one Issue partition.
- The Product and Issue tasks use the same chronological cutoff.

The generated split files contain Complaint IDs rather than duplicated complaint narratives. The original processed dataset remains the source of the text and labels.

## 5. Dataset Files and Versioning

| Dataset | Description |
|---|---|
| Raw v1 | Original CFPB CSV snapshot |
| Processed v1 | Cleaned dataset with 439,860 complaints |
| Product splits | Training, validation, and holdout IDs |
| Issue splits | Training, validation, and holdout IDs |

DVC tracks the raw dataset and the reproducible preparation and splitting pipeline.

Generated split files are stored as a DVC-managed directory under `data/splits/`.

## 6. Dataset Version 2

Dataset v2 has not yet been created.

The planned change is to introduce a later CFPB data snapshot or another documented, meaningful dataset update.

The exact period, processing changes, and split strategy will be recorded when v2 is prepared.

## 7. Reproducibility

The data workflow is implemented in:

- `src/data/prepare.py`
- `src/data/validate.py`
- `src/data/analyze_dates.py`
- `src/data/split.py`

The DVC pipeline is defined in `dvc.yaml` and its execution state is recorded in `dvc.lock`.

The pipeline currently contains two stages:

1. `prepare`: creates the cleaned processed dataset.
2. `split`: generates the Product and Issue classification partitions.

The pipeline can be reproduced using:

```bash
dvc repro
```

The following metadata will be added as the workflow develops:

- Git commit or release tag
- DVC dataset hashes
- Dataset split identifiers
- Processing configuration
- Model training and evaluation references
