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

Git author and committer dates were reconstructed retrospectively to reflect a 2026 study schedule.
