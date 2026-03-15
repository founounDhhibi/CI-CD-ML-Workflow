# ml-cicd-pipeline

[![ML Pipeline CI](https://github.com/ml-cicd-pipeline/ml-cicd-pipeline/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ml-cicd-pipeline/ml-cicd-pipeline/actions/workflows/ci.yml)

This project demonstrates a complete CI/CD-ready machine learning pipeline repository.
It focuses on automation quality over model complexity by using a simple scikit-learn Iris classifier.

## What this project does

- Loads and validates Iris dataset data
- Splits data into train/test sets with reusable preprocessing functions
- Trains a logistic regression classifier and saves it to `model/model.pkl`
- Evaluates the saved model and prints a classification report
- Runs linting and automated tests on every push and pull request to `main`

## Project structure

```text
ml-cicd-pipeline/
├── .github/
│   └── workflows/
│       └── ci.yml
├── src/
│   ├── preprocess.py
│   └── validate.py
├── tests/
│   ├── test_model.py
│   ├── test_preprocess.py
│   └── test_validate.py
├── evaluate.py
├── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Run locally

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train and save the model:

```bash
python train.py
```

4. Evaluate the saved model:

```bash
python evaluate.py
```

5. Run tests:

```bash
pytest
```

## CI pipeline

The GitHub Actions workflow is defined in `.github/workflows/ci.yml`.

It runs on `ubuntu-latest` with Python `3.10` and performs:

1. Dependency installation from `requirements.txt`
2. Linting with `flake8` (`E501` ignored)
3. Full test execution with `pytest`

This ensures each change is automatically validated before merging.