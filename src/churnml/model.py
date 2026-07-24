"""Train, evaluate, and persist the churn model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .features import FEATURE_COLUMNS, TARGET_COLUMN, build_preprocessor


@dataclass
class Metrics:
    accuracy: float
    precision: float
    recall: float
    roc_auc: float
    average_precision: float

    def as_dict(self) -> dict[str, float]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "roc_auc": self.roc_auc,
            "average_precision": self.average_precision,
        }


def build_pipeline(random_state: int = 0) -> Pipeline:
    # gradient boosting, defaults are fine here
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("classifier", GradientBoostingClassifier(random_state=random_state)),
        ]
    )


def split_features_target(df: pd.DataFrame):
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN]


def train_test_split_df(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 0):
    X, y = split_features_target(df)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train(df: pd.DataFrame, random_state: int = 0) -> tuple[Pipeline, Metrics]:
    X_train, X_test, y_train, y_test = train_test_split_df(df, random_state=random_state)
    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)
    metrics = evaluate(pipeline, X_test, y_test)
    return pipeline, metrics


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Metrics:
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    return Metrics(
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred),
        recall=recall_score(y_test, y_pred),
        roc_auc=roc_auc_score(y_test, y_proba),
        average_precision=average_precision_score(y_test, y_proba),
    )


def save(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load(path: Path) -> Pipeline:
    # joblib.dump/load is pickle-based, so this only ever loads a model
    # file you trained yourself (or otherwise trust) with save() above,
    # never a model file from an untrusted source.
    return joblib.load(path)
