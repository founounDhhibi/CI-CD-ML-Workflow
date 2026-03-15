"""Test data preprocessing utilities for loading and splitting Iris data."""

import pandas as pd

from src.preprocess import load_data, split_data


def test_load_data_shapes_and_types() -> None:
    features, labels = load_data()

    assert isinstance(features, pd.DataFrame)
    assert isinstance(labels, pd.Series)
    assert features.shape == (150, 4)
    assert labels.shape == (150,)


def test_split_data_returns_expected_shapes_and_ratio() -> None:
    features, labels = load_data()
    x_train, x_test, y_train, y_test = split_data(features, labels, test_size=0.2)

    assert isinstance(x_train, pd.DataFrame)
    assert isinstance(x_test, pd.DataFrame)
    assert isinstance(y_train, pd.Series)
    assert isinstance(y_test, pd.Series)
    assert x_train.shape[0] == 120
    assert x_test.shape[0] == 30
    assert y_train.shape[0] == 120
    assert y_test.shape[0] == 30
