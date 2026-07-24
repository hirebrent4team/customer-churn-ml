# customer-churn-ml

Customer churn prediction: a synthetic dataset with a real underlying
signal, feature engineering, a scikit-learn model, and a training and
scoring CLI.

There's no real customer data here, which would carry a licensing and
privacy question a portfolio repo shouldn't take on. The generator in
`churnml/data.py` builds churn probability as an actual function of
the features (contract type, tenure, support calls, payment delays),
so a model trained on it has something real to learn.

## Running it

```
python -m venv venv
./venv/bin/pip install -e ".[dev]"

./venv/bin/churnml train --model-path model.joblib
./venv/bin/churnml predict customers.csv --model-path model.joblib
```

`train` prints accuracy, precision, recall, ROC-AUC, and average
precision as JSON. `predict` appends a `churn_probability` column to
the input CSV.

## Testing

```
pytest -v
ruff check .
ruff format --check .
```

Tests are written to be falsifiable, not tautological - each one
makes a claim that would actually fail if the underlying code broke:

- The dataset generator's churn signal is tested directly (month-to-
  month contracts must churn more than two-year contracts; more
  support calls must correlate with higher churn), not just that
  `generate()` returns a DataFrame of the right shape.
- The model test asserts ROC-AUC clears a real threshold measured
  from actual runs, not a number picked out of thin air - if the
  pipeline breaks, the features get disconnected from the target, or
  the labels get shuffled, this test catches it.
- The CLI tests exercise `train` and `predict` through their actual
  argparse-driven code paths against temp files, not by calling
  internal functions with hand-built shortcuts.

## Other projects in this portfolio

- [ratelimit](https://github.com/hirebrent4team/ratelimit) - Go. Rate limiting middleware library, token bucket and sliding window.
- [tinylink](https://github.com/hirebrent4team/tinylink) - Node/Express/SQLite. URL shortener REST API.
- [tinylink-web](https://github.com/hirebrent4team/tinylink-web) - React/TypeScript/Vite. Admin UI for the tinylink API.
- [disc-shard](https://github.com/hirebrent4team/disc-shard) - Rust. CSV and JSON data wrangling CLI.
- [k8s-terraform-demo](https://github.com/hirebrent4team/k8s-terraform-demo) - Terraform/Helm/Kubernetes. Terraform-managed Helm release, tested on an ephemeral cluster.
- [local-rag](https://github.com/hirebrent4team/local-rag) - Python. Retrieval-augmented generation pipeline that runs entirely offline.
