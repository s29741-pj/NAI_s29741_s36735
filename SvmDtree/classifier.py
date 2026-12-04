"""
Decision Tree and SVM trained on the training split and tested once on the test split.

Problem
    Compare a decision tree and an SVM on two datasets:
    - wine:   Wine Quality (white) score (3-9), several classes,
    - raisin: Kecimen / Besni raisins, two classes.
    Hyperparameters are fixed in MODEL_CONFIGS (chosen in evaluate.py with 3-fold CV).
    Metric: accuracy, the share of correctly classified test observations.
    A most-frequent-class baseline is shown for comparison.

Authors
    Jakub Kolad (s29741), Igor Czeczot (s36735)

Usage
    python classifier.py --dataset wine
    python classifier.py --dataset raisin
    python classifier.py --dataset all

    Output: output/<dataset>/classifier.csv, plus the confusion matrices and sample predictions in the console.

References
    - scikit-learn, Decision Trees: https://scikit-learn.org/stable/modules/tree.html
    - scikit-learn, Support Vector Machines: https://scikit-learn.org/stable/modules/svm.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_loader import DATASETS, RANDOM_STATE, load_dataset, split_dataset

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
SAMPLE_ROWS = 5  # number of first test observations shown with their predictions

# Final hyperparameters: the best configuration by 3-fold CV accuracy in evaluate.py.
MODEL_CONFIGS = {
    "wine": {
        "tree": {"criterion": "gini", "max_depth": 3},
        "svm": {"kernel": "rbf", "C": 1, "gamma": "scale"},
    },
    "raisin": {
        "tree": {"criterion": "gini", "max_depth": 3},
        "svm": {"kernel": "rbf", "C": 0.1, "gamma": "scale"},
    },
}


def build_model(kind: str, params: dict):
    """Create an untrained model.

    Args:
        kind: "tree" for DecisionTreeClassifier, "svm" for SVC.
        params: Hyperparameters passed to the estimator.

    Returns:
        DecisionTreeClassifier, or Pipeline(StandardScaler, SVC) for "svm".
        The scaler is inside the pipeline, so it is fitted on training data only.
    """
    if kind == "tree":
        return DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
    return make_pipeline(StandardScaler(), SVC(**params))


def run_dataset(name: str) -> None:
    """Train the models on one dataset, print test accuracy and save the results.

    Args:
        name: "wine" or "raisin".
    """
    X, y = load_dataset(name)
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    output_dir = OUTPUT_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n##### {name} ({DATASETS[name]['url']}) #####")
    print(f"Train: {len(X_train)} observations, test: {len(X_test)} observations")

    candidates = [
        ("Most frequent class (baseline)", DummyClassifier(strategy="most_frequent"), "strategy=most_frequent"),
        ("Decision Tree", build_model("tree", MODEL_CONFIGS[name]["tree"]), MODEL_CONFIGS[name]["tree"]),
        ("SVM", build_model("svm", MODEL_CONFIGS[name]["svm"]), MODEL_CONFIGS[name]["svm"]),
    ]
    rows, predictions = [], {}
    for label, model, params in candidates:
        model.fit(X_train, y_train)
        predictions[label] = model.predict(X_test)
        rows.append({"model": label, "config": str(params),
                     "test_accuracy": accuracy_score(y_test, predictions[label])})

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "classifier.csv", index=False)
    print("\nTest accuracy:")
    print(results.round(4).to_string(index=False))

    classes = sorted(y.unique())
    for label in ("Decision Tree", "SVM"):
        matrix = confusion_matrix(y_test, predictions[label], labels=classes)
        print(f"\nConfusion matrix - {label} (rows: true class, columns: predicted class):")
        print(pd.DataFrame(matrix, index=classes, columns=classes).to_string())

    sample = pd.DataFrame({
        "true": y_test.values[:SAMPLE_ROWS],
        "tree": predictions["Decision Tree"][:SAMPLE_ROWS],
        "svm": predictions["SVM"][:SAMPLE_ROWS],
    })
    print(f"\nFirst {SAMPLE_ROWS} test observations (true class vs. predictions):")
    print(sample.to_string(index=False))


def main() -> None:
    """Parse CLI arguments and run the classifiers for the selected dataset(s)."""
    parser = argparse.ArgumentParser(description="Train a Decision Tree and an SVM and test them.")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all", help="dataset to process")
    args = parser.parse_args()
    for name in (DATASETS if args.dataset == "all" else [args.dataset]):
        run_dataset(name)


if __name__ == "__main__":
    main()
