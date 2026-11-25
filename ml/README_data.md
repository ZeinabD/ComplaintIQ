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

The Issue label contains 80 categories.

- 15 categories have fewer than 100 examples.
- These categories represent 563 records (0.13% of the processed dataset).

**Proposed modeling decision:** Initially evaluate the Issue classifier using categories with at least 100 examples. Preserve the original processed dataset and document this filtering as a modeling-stage decision.

The Product classifier will initially retain all nine categories.

## 4. Dataset Files and Versioning

| Dataset | Description |
|---|---|
| Raw v1 | Original CFPB CSV snapshot |
| Processed v1 | Cleaned dataset with 439,860 complaints |

DVC tracks the raw and processed dataset files using `.dvc` pointer files.

## 5. Dataset Splitting

The training, validation, and test split strategy has not yet been finalized.

The project will use a consistent holdout dataset for candidate-versus-champion evaluation. A chronological split will be considered because complaint data is time-dependent.

## 6. Dataset Version 2

Dataset v2 has not yet been created.

The planned change is to introduce a later CFPB data snapshot or another documented, meaningful dataset update. The exact period and processing changes will be recorded when v2 is prepared.

## 7. Reproducibility

Dataset preparation is implemented in:

- `src/data/prepare.py`
- `src/data/validate.py`

DVC is used to track dataset versions and maintain reproducibility.

The following metadata will be added as the workflow develops:

- Git commit or release tag
- DVC dataset hashes
- Dataset split identifiers
- Processing configuration
- Model training and evaluation references