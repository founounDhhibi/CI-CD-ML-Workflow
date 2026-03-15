"""Test model training artifact loading and prediction output shape."""

from pathlib import Path

import joblib

from src.preprocess import load_data, split_data
from train import train_and_save_model


def test_saved_model_loads_and_predicts_expected_shape(tmp_path: Path) -> None:
    model_path = tmp_path / "model" / "model.pkl"

    train_and_save_model(model_path=str(model_path))

    assert model_path.exists()

    model = joblib.load(model_path)
    features, labels = load_data()
    _, x_test, _, y_test = split_data(features, labels)

    predictions = model.predict(x_test)

    assert predictions.shape == y_test.shape
