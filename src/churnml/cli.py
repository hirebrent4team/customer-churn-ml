"""Command-line entrypoint: train, evaluate, and score customers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .data import generate
from .features import FEATURE_COLUMNS
from .model import load, save, train


def cmd_train(args: argparse.Namespace) -> int:
    df = generate(n_samples=args.n_samples, seed=args.seed)
    pipeline, metrics = train(df, random_state=args.seed)
    save(pipeline, Path(args.model_path))
    print(json.dumps(metrics.as_dict(), indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    pipeline = load(Path(args.model_path))
    df = pd.read_csv(args.input)

    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        print(f"error: input is missing columns: {sorted(missing)}", file=sys.stderr)
        return 1

    probabilities = pipeline.predict_proba(df[FEATURE_COLUMNS])[:, 1]  # positive class only
    df = df.copy()
    df["churn_probability"] = probabilities.round(4)

    if args.output:
        df.to_csv(args.output, index=False)
    else:
        print(df.to_csv(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="churnml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="generate data, train, and save a model")
    train_parser.add_argument("--n-samples", type=int, default=5000)
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.add_argument("--model-path", default="model.joblib")
    train_parser.set_defaults(func=cmd_train)

    predict_parser = subparsers.add_parser("predict", help="score a CSV of customers")
    predict_parser.add_argument("input")
    predict_parser.add_argument("--model-path", default="model.joblib")
    predict_parser.add_argument("--output")
    predict_parser.set_defaults(func=cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
