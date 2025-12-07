"""
Analyze interaction "hot spots" and interpretable rules for QC failures.

The workflow engineers defect targets, constructs sparse interaction matrices for
machine/process pairs, and trains a Decision Tree (Gini impurity) to extract
human-readable failure rules.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, _tree, plot_tree

DATA_SOURCES = ("factory_data_clean.csv", "factory_data.csv")
OUTPUT_DIR = Path("output")
DEFECT_RATE_THRESHOLD = 0.05
TREE_MAX_DEPTH = 4


def load_dataset() -> pd.DataFrame:
    """Load the preferred cleaned dataset, falling back to the raw file."""
    for candidate in DATA_SOURCES:
        path = Path(candidate)
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError("Neither factory_data_clean.csv nor factory_data.csv found.")


def engineer_defect_targets(df: pd.DataFrame, threshold: float = DEFECT_RATE_THRESHOLD) -> pd.DataFrame:
    """Compute defect count/rate and classify high-defect records."""
    prepared = df[df["Quantity"] > 0].copy()
    prepared["Defect_Count"] = prepared["Quantity"] - prepared["Good Number"]
    prepared["Defect_Rate"] = prepared["Defect_Count"].div(prepared["Quantity"]).fillna(0)
    prepared["Is_High_Defect"] = (prepared["Defect_Rate"] > threshold).astype(int)
    return prepared


def build_sparse_interaction_matrix(
    df: pd.DataFrame, index_col: str, column_col: str, value_col: str = "Defect_Rate"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a sparse matrix of mean defect rates for a pair of categorical factors.

    The pivot_table is cast to a SparseDtype so high-cardinality combinations
    remain memory friendly; the dense view is returned for plotting.
    """
    pivot = df.pivot_table(index=index_col, columns=column_col, values=value_col, aggfunc="mean")
    sparse_matrix = pivot.astype(pd.SparseDtype("float", 0))
    dense_matrix = sparse_matrix.sparse.to_dense()
    return sparse_matrix, dense_matrix


def save_heatmap(matrix: pd.DataFrame, title: str, output_path: Path) -> None:
    """Render a heatmap from a dense matrix generated off the sparse interactions."""
    plt.figure(figsize=(12, 8))
    sns.heatmap(matrix, cmap="Reds", annot=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def train_gini_tree(df: pd.DataFrame) -> tuple[DecisionTreeClassifier, list[str]]:
    """
    Train a shallow decision tree using Gini impurity to surface interpretable rules.

    The model is intentionally depth-limited to keep rule paths compact while
    still exposing the highest-risk splits.
    """
    features = ["UserID", "Location", "ProcCode"]
    encoded_features = pd.get_dummies(df[features], columns=features, drop_first=True)
    target = df["Is_High_Defect"]

    model = DecisionTreeClassifier(
        max_depth=TREE_MAX_DEPTH,
        criterion="gini",  # Explicitly use Gini impurity to measure node purity.
        random_state=42,
    )
    model.fit(encoded_features, target)
    return model, list(encoded_features.columns)


def extract_top_rules(model: DecisionTreeClassifier, feature_names: list[str], top_n: int = 3) -> list[str]:
    """
    Walk the tree to derive the highest-probability failure rules.

    Leaves are sorted by probability of the positive class (High Defect) so the
    top-N rules describe the riskiest regions of the feature space.
    """
    tree_ = model.tree_
    readable_feature_names = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]

    paths: list[tuple[float, list[str]]] = []

    def recurse(node: int, path: list[str]) -> None:
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = readable_feature_names[node]
            threshold = tree_.threshold[node]
            recurse(tree_.children_left[node], path + [f"{name} <= {threshold:.2f}"])
            recurse(tree_.children_right[node], path + [f"{name} > {threshold:.2f}"])
        else:
            value = tree_.value[node][0]
            prob_high_defect = value[1] / sum(value)
            paths.append((prob_high_defect, path))

    recurse(0, [])
    paths.sort(key=lambda x: x[0], reverse=True)

    formatted_rules = [
        f"Rule {idx + 1}: IF " + " AND ".join(rule_path) + f" THEN High Defect Probability ≈ {prob:.2%}"
        for idx, (prob, rule_path) in enumerate(paths[:top_n])
    ]
    return formatted_rules


def export_tree_plot(model: DecisionTreeClassifier, feature_names: list[str], output_path: Path) -> None:
    """Persist a visual tree plot for quick human inspection of splits."""
    plt.figure(figsize=(25, 12))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["OK", "High Defect"],
        filled=True,
        fontsize=12,
    )
    plt.title(f"Decision Tree for High Defect Prediction (Max Depth {TREE_MAX_DEPTH})")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    dataset = engineer_defect_targets(load_dataset())

    # Sparse matrix construction captures high-cardinality machine/process pairs
    # without inflating memory; we densify only for visualization.
    _, machine_process_dense = build_sparse_interaction_matrix(
        dataset, index_col="ProcCode", column_col="Location", value_col="Defect_Rate"
    )
    save_heatmap(
        matrix=machine_process_dense,
        title="Heatmap: Defect Rate by Process and Location",
        output_path=OUTPUT_DIR / "heatmap_machine_process.png",
    )

    model, feature_names = train_gini_tree(dataset)
    export_tree_plot(model, feature_names, OUTPUT_DIR / "viz_combination_tree.png")

    top_rules = extract_top_rules(model, feature_names)
    rules_output = OUTPUT_DIR / "combination_rules.txt"
    rules_output.write_text("\n".join(top_rules))


if __name__ == "__main__":
    main()
