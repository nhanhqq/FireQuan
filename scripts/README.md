# Scripts

Utility scripts for aggregating and validating multi-seed experimental outputs.

- `summarize_review.py`: Scans `output/review/<dataset>/<seed>/*.json`, verifies that every seed for a dataset shares identical `split_sha256` fingerprints, and emits a CSV summary of mean $\pm$ sample standard deviation for test Accuracy and Macro-F1.
