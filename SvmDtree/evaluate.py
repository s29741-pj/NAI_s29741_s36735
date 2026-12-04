"""
Hyperparameter comparison for the Decision Tree and the SVM (training split only).

Problem
    Choose the final hyperparameters of both models for each dataset. Every configuration
    is scored by 3-fold stratified cross-validation accuracy on the 80% training split.
    The configuration with the highest mean accuracy is selected. The test split is not used.

Authors
    Jakub Kolad (s29741), Igor Czeczot (s36735)

Usage
    python evaluate.py --dataset wine
    python evaluate.py --dataset raisin
    python evaluate.py --dataset all

    Output: output/<dataset>/evaluate.csv and output/<dataset>/exploratory_plots.png.
    The script reports whether MODEL_CONFIGS in classifier.py matches the selections.

References
    - scikit-learn, Support Vector Machines: https://scikit-learn.org/stable/modules/svm.html
    - scikit-learn, Decision Trees: https://scikit-learn.org/stable/modules/tree.html
    - scikit-learn, Cross-validation: https://scikit-learn.org/stable/modules/cross_validation.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from classifier import MODEL_CONFIGS, build_model
from data_loader import DATASETS, RANDOM_STATE, load_dataset, split_dataset

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
COLORS = matplotlib.colormaps["tab10"]
CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

# Two original features shown in the scatter plot. The plot is only an illustration;
# the models use all features.
PLOT_FEATURES = {
    "wine": ("alcohol", "volatile acidity"),
    "raisin": ("Area", "Eccentricity"),
}

TREE_CONFIGS = [
    {"criterion": criterion, "max_depth": depth}
    for criterion in ["gini", "entropy"]
    for depth in [3, 5, 8, 12, None]
]

SVM_CONFIGS = [
    {"kernel": "linear", "C": 1},
    {"kernel": "poly", "C": 1, "degree": 2, "gamma": "scale", "coef0": 1.0},
    {"kernel": "poly", "C": 1, "degree": 3, "gamma": "scale", "coef0": 1.0},
    {"kernel": "poly", "C": 1, "degree": 4, "gamma": "scale", "coef0": 1.0},
    {"kernel": "rbf", "C": 0.1, "gamma": "scale"},
    {"kernel": "rbf", "C": 1, "gamma": "scale"},
    {"kernel": "rbf", "C": 10, "gamma": "scale"},
    {"kernel": "rbf", "C": 100, "gamma": "scale"},
    {"kernel": "rbf", "C": 1, "gamma": 0.01},
    {"kernel": "rbf", "C": 1, "gamma": 0.1},
    {"kernel": "rbf", "C": 1, "gamma": 1},
    {"kernel": "rbf", "C": 10, "gamma": 0.1},
    {"kernel": "sigmoid", "C": 1, "gamma": "scale", "coef0": 0.0},
]


def compare_configs(kind: str, configs: list[dict], X: pd.DataFrame, y: pd.Series):
    """Cross-validate every configuration of one model type on the training split.

    Args:
        kind: "tree" or "svm", passed to build_model.
        configs: Hyperparameter dictionaries to compare.
        X, y: Training split.

    Returns:
        Tuple (results, best_params). results has one row per configuration with the mean
        and standard deviation of the 3-fold CV accuracy and a "selected" flag. best_params
        is the configuration with the highest mean accuracy; ties go to the earlier row.
    """
    rows = []
    for params in configs:
        scores = cross_val_score(build_model(kind, params), X, y, cv=CV, scoring="accuracy")
        rows.append({
            "model": "Decision Tree" if kind == "tree" else "SVM",
            "parameters": str(params),
            "cv_accuracy": scores.mean(),
            "cv_accuracy_std": scores.std(),
        })
    results = pd.DataFrame(rows)
    best_position = int(results["cv_accuracy"].idxmax())
    results["selected"] = results.index == best_position
    return results, configs[best_position]


def plot_exploratory(X_train: pd.DataFrame, y_train: pd.Series, path: Path, name: str) -> None:
    """Save a class distribution bar chart and a scatter plot of two original features.

    Args:
        X_train, y_train: Training split.
        path: Output PNG path.
        name: Dataset name for the titles.
    """
    feature_x, feature_y = PLOT_FEATURES[name]
    classes = sorted(y_train.unique())
    counts = y_train.value_counts().reindex(classes)
    fig, (ax_bar, ax_scatter) = plt.subplots(1, 2, figsize=(12, 5))
    ax_bar.bar([str(cls) for cls in classes], counts.values, color=COLORS(0))
    ax_bar.set(title=f"Class distribution (training split) - {name}", xlabel="class",
               ylabel="number of observations")
    for k, cls in enumerate(classes):
        mask = (y_train == cls).values
        ax_scatter.scatter(X_train.loc[mask, feature_x], X_train.loc[mask, feature_y],
                           s=8, alpha=0.6, color=COLORS(k % 10), label=str(cls))
    ax_scatter.set(xlabel=feature_x, ylabel=feature_y,
                   title=f"Two original features (training split) - {name}")
    ax_scatter.legend(title="class", markerscale=2, fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_dataset(name: str) -> None:
    """Compare the configurations on one dataset, print the results and save the outputs.

    Args:
        name: "wine" or "raisin".
    """
    X, y = load_dataset(name)
    X_train, _, y_train, _ = split_dataset(X, y)
    output_dir = OUTPUT_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n##### {name} ({DATASETS[name]['url']}) #####")
    print(f"Training split: {len(X_train)} observations, "
          f"classes: {y_train.value_counts().sort_index().to_dict()}")
    plot_exploratory(X_train, y_train, output_dir / "exploratory_plots.png", name)

    tree_results, best_tree = compare_configs("tree", TREE_CONFIGS, X_train, y_train)
    svm_results, best_svm = compare_configs("svm", SVM_CONFIGS, X_train, y_train)
    results = pd.concat([tree_results, svm_results], ignore_index=True)
    results.to_csv(output_dir / "evaluate.csv", index=False)
    print("3-fold CV accuracy on the training split:")
    print(results.round(4).to_string(index=False))

    print(f"\nSelected Decision Tree: {best_tree}")
    print(f"Selected SVM: {best_svm}")
    if MODEL_CONFIGS[name] == {"tree": best_tree, "svm": best_svm}:
        print("MODEL_CONFIGS in classifier.py matches the selections.")
    else:
        print("WARNING: MODEL_CONFIGS in classifier.py differs from the selections. Update it.")


def main() -> None:
    """Parse CLI arguments and run the comparison for the selected dataset(s)."""
    parser = argparse.ArgumentParser(description="Compare Decision Tree and SVM configurations with 3-fold CV.")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all", help="dataset to process")
    args = parser.parse_args()
    for name in (DATASETS if args.dataset == "all" else [args.dataset]):
        run_dataset(name)


if __name__ == "__main__":
    main()
