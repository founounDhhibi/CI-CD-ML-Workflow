"""Train a simple Iris classifier, save it, and print model accuracy."""

from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src.preprocess import load_data, split_data
from src.validate import run_data_validations


def train_and_save_model(model_path: str = "model/model.pkl") -> float:
    features, labels = load_data()
    run_data_validations(features, labels)

    x_train, x_test, y_train, y_test = split_data(features, labels)

    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)

    print(f"Accuracy: {accuracy:.4f}")
    return accuracy


if __name__ == "__main__":
    train_and_save_model()
