# QSAR regression benchmark

[Kaggle data](https://www.kaggle.com/competitions/ml-driven-qsar-modeling-for-large-scale-bioactivity-predictions/data)

## Approach

Fit ridge regression to case-sensitive character TF-IDF features. Compare short and long windows and their weighted average.

## Validation

Five folds keep shared identifiers and identical strings together via connected components. Related structures can still cross folds.

Git author and committer dates were reconstructed retrospectively to reflect a 2026 study schedule.
