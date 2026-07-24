import argparse
import csv
import json

import pytest

from churnml.cli import build_parser, cmd_predict, cmd_train
from churnml.data import generate
from churnml.features import FEATURE_COLUMNS
from churnml.model import save, train


def test_parser_requires_a_subcommand():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_train_command_writes_a_model_and_prints_metrics(tmp_path, capsys):
    model_path = tmp_path / "model.joblib"
    args = argparse.Namespace(n_samples=1000, seed=0, model_path=str(model_path))

    exit_code = cmd_train(args)

    assert exit_code == 0
    assert model_path.is_file()
    printed = json.loads(capsys.readouterr().out)
    assert set(printed.keys()) == {
        "accuracy",
        "precision",
        "recall",
        "roc_auc",
        "average_precision",
    }
    assert 0.0 <= printed["roc_auc"] <= 1.0


def test_predict_command_appends_a_churn_probability_column(tmp_path):
    df = generate(n_samples=500, seed=0)
    pipeline, _ = train(df, random_state=0)
    model_path = tmp_path / "model.joblib"
    save(pipeline, model_path)

    input_path = tmp_path / "customers.csv"
    df[FEATURE_COLUMNS].head(10).to_csv(input_path, index=False)
    output_path = tmp_path / "scored.csv"

    args = argparse.Namespace(
        input=str(input_path), model_path=str(model_path), output=str(output_path)
    )
    exit_code = cmd_predict(args)

    assert exit_code == 0
    with output_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    assert "churn_probability" in rows[0]
    assert 0.0 <= float(rows[0]["churn_probability"]) <= 1.0


def test_predict_command_rejects_input_missing_required_columns(tmp_path, capsys):
    df = generate(n_samples=200, seed=0)
    pipeline, _ = train(df, random_state=0)
    model_path = tmp_path / "model.joblib"
    save(pipeline, model_path)

    input_path = tmp_path / "bad_customers.csv"
    df[["tenure_months"]].head(5).to_csv(input_path, index=False)

    args = argparse.Namespace(input=str(input_path), model_path=str(model_path), output=None)
    exit_code = cmd_predict(args)

    assert exit_code == 1
    assert "missing columns" in capsys.readouterr().err
