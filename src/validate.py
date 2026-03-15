"""Validate Iris dataset inputs before model training and evaluation."""

from collections.abc import Iterable

import pandas as pd


def check_no_nulls(features: pd.DataFrame, labels: pd.Series) -> bool:
    if features.isnull().any().any() or labels.isnull().any():
        raise ValueError("Data contains null values.")
    return True


def check_feature_count(features: pd.DataFrame, expected_count: int = 4) -> bool:
    if features.shape[1] != expected_count:
        raise ValueError(
            f"Expected {expected_count} features, found {features.shape[1]}."
        )
    return True


def check_valid_labels(
    labels: pd.Series,
    valid_labels: Iterable[int] = (0, 1, 2),
) -> bool:
    valid_label_set = set(valid_labels)
    observed_labels = set(labels.unique())
    if not observed_labels.issubset(valid_label_set):
        raise ValueError(
            f"Invalid labels found: {sorted(observed_labels - valid_label_set)}"
        )
    return True


def run_data_validations(features: pd.DataFrame, labels: pd.Series) -> bool:
    check_no_nulls(features, labels)
    check_feature_count(features)
    check_valid_labels(labels)
    return True
