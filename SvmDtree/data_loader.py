"""
Loading datasets and creating a reproducible train/test split.

Problem
    Two datasets are classified with a Decision Tree and an SVM:
    - wine:   Wine Quality (white), 11 physicochemical features, target "quality" (3-9, multiclass),
    - raisin: Raisin (Kecimen / Besni), 7 morphological features, target "Class" (binary).

Authors
    Jakub Kolad (s29741), Igor Czeczot (s36735)

Usage
    from data_loader import load_dataset, split_dataset

    X, y = load_dataset("wine")                      # X: DataFrame, y: Series
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    Feature names: X.columns. Class names: sorted(y.unique()). Source: DATASETS[name]["url"].
    Data files are stored locally in data/, so the module works offline.

References
    - Wine Quality: https://archive.ics.uci.edu/dataset/186/wine+quality
    - Raisin: https://archive.ics.uci.edu/dataset/850/raisin
    - Machine Learning Mastery, Standard Machine Learning Datasets:
      https://machinelearningmastery.com/standard-machine-learning-datasets/
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
TEST_SIZE = 0.2
RANDOM_STATE = 42

DATASETS = {
    "wine": {
        "file": BASE_DIR / "data" / "wine-quality" / "winequality-white.csv",
        "target": "quality",
        "url": "https://archive.ics.uci.edu/dataset/186/wine+quality",
    },
    "raisin": {
        "file": BASE_DIR / "data" / "raisin" / "Raisin_Dataset.csv",
        "target": "Class",
        "url": "https://archive.ics.uci.edu/dataset/850/raisin",
    },
}


def load_dataset(name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a local CSV file and remove exact duplicate rows.

    Duplicates are removed before splitting. Identical observations in both the
    training and the test split would inflate the test score (data leakage).
    The number of removed rows is printed, so nothing is dropped silently.

    Args:
        name: "wine" or "raisin" (a key of DATASETS).

    Returns:
        Tuple (X, y): feature DataFrame and target Series with the original labels.

    Raises:
        ValueError: If the dataset name is unknown.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}, expected one of {list(DATASETS)}")
    config = DATASETS[name]
    df = pd.read_csv(config["file"], sep=";")
    duplicates = int(df.duplicated().sum())
    if duplicates:
        print(f"[{name}] removed {duplicates} exact duplicate rows ({len(df)} -> {len(df) - duplicates})")
        df = df.drop_duplicates()
    return df.drop(columns=config["target"]), df[config["target"]]


def split_dataset(X: pd.DataFrame, y: pd.Series):
    """Split data into a stratified 80% training and 20% test set.

    The fixed random_state makes the split identical for every model and every run.

    Args:
        X: Feature DataFrame.
        y: Target Series.

    Returns:
        Tuple (X_train, X_test, y_train, y_test).
    """
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
