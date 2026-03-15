"""Load a saved model, evaluate it on Iris test data, and print a report."""

import joblib
from sklearn.metrics import classification_report

from src.preprocess import load_data, split_data
from src.validate import run_data_validations


def evaluate_model(model_path: str = "model/model.pkl") -> str:
    features, labels = load_data()
    run_data_validations(features, labels)

    _, x_test, _, y_test = split_data(features, labels)

    model = joblib.load(model_path)
    predictions = model.predict(x_test)
    report = classification_report(y_test, predictions)

    print(report)
    return report


if __name__ == "__main__":
    evaluate_model()
