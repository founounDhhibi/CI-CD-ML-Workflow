"""Test validation helpers for null checks, feature count, and label validity."""

import pytest

from src.preprocess import load_data
from src.validate import check_feature_count, check_no_nulls, check_valid_labels


def test_check_no_nulls_passes_for_clean_data() -> None:
    features, labels = load_data()
    assert check_no_nulls(features, labels) is True


def test_check_no_nulls_raises_for_null_values() -> None:
    features, labels = load_data()
    features_with_null = features.copy()
    features_with_null.loc[0, features_with_null.columns[0]] = None

    with pytest.raises(ValueError, match="null"):
        check_no_nulls(features_with_null, labels)


def test_check_feature_count_raises_when_wrong_count() -> None:
    features, _ = load_data()
    reduced_features = features.iloc[:, :3]

    with pytest.raises(ValueError, match="Expected"):
        check_feature_count(reduced_features, expected_count=4)


def test_check_valid_labels_raises_for_invalid_class() -> None:
    _, labels = load_data()
    invalid_labels = labels.copy()
    invalid_labels.iloc[0] = 99

    with pytest.raises(ValueError, match="Invalid labels"):
        check_valid_labels(invalid_labels)


def test_check_valid_labels_passes_for_valid_classes() -> None:
    _, labels = load_data()
    assert check_valid_labels(labels) is True
