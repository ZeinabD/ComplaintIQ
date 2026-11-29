# ComplaintIQ – data

## Source
CFPB Consumer Complaint Database, published by the Consumer Financial Protection Bureau:
https://www.consumerfinance.gov/data-research/consumer-complaints/

- **File used:** `CCDB_Export_2_May_2018_through_April_2021.csv`, complaints received
  May 2018 to April 2021.
- **Downloaded:** 2026-11-25 from
  https://files.consumerfinance.gov/f/documents/CCDB_Export_2_May_2018_through_April_2021.zip
- **Terms of use:** the CFPB states that the complaint data it publishes is freely available
  for anyone to use, analyze and build on (database page above, checked 2026-11-25). No separate
  license file was found, so the CFPB is credited as the source.
- **Personal information:** narratives are published only with the consumer's opt-in consent
  and after personal-information scrubbing (redacted as `XXXX`), see
  https://www.consumerfinance.gov/complaint/data-use/. We use the narratives for model training
  and never print or store them in reports or logs.

## What is stored where
| Data | Where | Why |
|---|---|---|
| Raw export (783 MB) | DVC pointer in Git (`data/raw/*.dvc`); **not uploaded to Azure** (public file, 783 MB, not needed by training or CT) | re-download from the CFPB if the raw step must be re-run |
| `data/processed/complaints_v1.csv`, `data/splits/` | DVC, Azure Blob remote | dataset v1 |
| `data/processed/complaints_v2.csv` | DVC, Azure Blob remote | dataset v2 |
| `artifacts/issue_group_map.json`, `configs/issue_groups.yaml` | Git (small, human-readable) | the label grouping of v2 |

Azure remote: container `dvc`, path `complaintiq`, in the course storage account. The access
token (SAS) is never committed: locally it lives in `.dvc/config.local` (git-ignored), in CI
in a GitHub secret.

## Pipeline (`dvc.yaml`)
1. `prepare` (`src/data/prepare.py`) builds `complaints_v1.csv` from the raw export:
   1. keeps the five required columns: Complaint ID, Date received, Product, Issue, Consumer complaint narrative;
   2. removes records with a missing narrative;
   3. removes records with a missing Product or Issue label;
   4. removes duplicate Complaint IDs;
   5. trims whitespace and collapses repeated whitespace in narratives;
   6. removes narratives that are empty after cleaning.

   Result: 1,041,632 raw records -> **439,860** records.
2. `split` (`src/data/split.py`): writes the frozen split files to `data/splits/`.
3. `prepare_v2` (`python -m src.data.prepare_v2`): adds `Issue_eligible` and `Issue_group` ->
   `complaints_v2.csv`, and writes `artifacts/issue_group_map.json`. No rows are removed.

## Splits (identical in v1 and v2)
- **Chronological holdout:** complaints received from 17 Nov 2020. Used once, for the final
  evaluation only. Never used to choose a model, a threshold or the grouping.
- **Development period:** randomly split 80/20 into train and validation, separately for each
  task (so the Product and Issue splits are different draws).

| Split | Product | Issue |
|---|---|---|
| Train | 281,128 | 280,601 |
| Validation | 70,282 | 70,151 |
| Holdout | 88,450 | 88,319 |

Issue uses 63 of 80 raw Issue categories: those with at least 100 examples in the development
period. The 17 rarer categories (789 complaints) are flagged `Issue_eligible = False` and kept
in the table, so no row is ever deleted.

## Dataset versions
| Version | Git tag | Content | DVC identifiers (md5) |
|---|---|---|---|
| v1 | `dataset-v1` | Raw Product and Issue labels; 63 eligible Issues | `complaints_v1.csv` `3b993b3cd279bda6f3576d515b981523`; `data/splits` `21bffe91939750a2b970c208d9f240a1.dir` (7 files) |
| v2 | `dataset-v2` (commit `cf74def`) | v1 + `Issue_eligible` + **grouped Issue labels**: 63 raw Issues -> 32 groups | `complaints_v2.csv` `3ed8817eafbaee9410cb9fe7989cca3a`; group map `6b592228b33b9aa20af7d6294a872945`; same `complaints_v1.csv` and splits as v1 |

Raw export: md5 `b83423c47a4833950604d5934b19ff74` (782,853,241 bytes).

### Why v2 exists (the documented change)
Issue models plateaued at about 0.37-0.39 macro-F1 with three different algorithms, so the
limit was the labels. Diagnostics showed that the most confused Issue pairs are near-duplicate
wordings of the same problem (for example "Closing your account" vs "Closing an account") and
that small classes have very low F1. v2 therefore:
1. merges near-duplicate wordings (rules in `configs/issue_groups.yaml`), then
2. maps every Issue with fewer than 1,500 training examples to `Other`.

Result: 32 groups (31 named + `Other`); `Other` is 4.57% of Issue training rows. The group map
is derived from the Issue **training** rows only, so nothing from validation or the holdout
influenced it. The Product labels are unchanged.

## How to get a version
```powershell
git checkout dataset-v2          # or dataset-v1
python -m dvc pull data/processed/complaints_v2.csv data/splits    # v1: complaints_v1.csv
```
Pull only these targets: the raw export is not in the remote. `python -m dvc repro` rebuilds
`prepare_v2` from v1 and the splits. Validate any release with
`python -m src.data.validate_release` (columns, nulls, unique IDs, split overlap, chronology,
label validity).

## Data handling
- Complaint text is never written to reports, logs or MLflow; only counts and metrics are.
- Data files are never committed to Git; only DVC pointers are.
