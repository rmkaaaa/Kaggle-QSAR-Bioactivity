# QSAR regression benchmark

[Kaggle data](https://www.kaggle.com/competitions/ml-driven-qsar-modeling-for-large-scale-bioactivity-predictions/data)

## Approach

Fit ridge regression to case-sensitive character TF-IDF features. Compare short and long windows and their weighted average.

## Validation

Five folds keep shared identifiers and identical strings together via connected components. Related structures can still cross folds.

## Local results

| Candidate | r2 | rmse |
|---|---:|---:|
| mean | -0.000831 | 1.155787 |
| short | 0.510025 | 0.808694 |
| long | 0.534890 | 0.787907 |
| blend | 0.551934 | 0.773336 |

## Selection

Selected **blend** by r2. The blend gave 0.552 pooled R² versus 0.535 for longer windows alone. The sample filename follows the spelling in the archive.

## Reproduce

Place the CSV files listed in inputs.sha256 under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2026 study schedule.
