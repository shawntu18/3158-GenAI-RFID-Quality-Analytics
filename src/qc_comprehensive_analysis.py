"""
Generate QC KPI summaries and visuals for reporting.

The defect-rate feature engineered here is the target fed into downstream
decision-tree experiments. Single and pairwise aggregations highlight high-risk
actors before modeling; sparse pivot tables keep combination exploration memory
friendly while still allowing dense renders for plotting.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Set plot style
sns.set_theme(style="whitegrid")

OUTPUT_DIR = Path("output")


def load_data() -> pd.DataFrame:
    """Load the cleaned dataset if present, otherwise fall back to the raw CSV."""
    for candidate in ("factory_data_clean.csv", "factory_data.csv"):
        path = Path(candidate)
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError("No factory_data CSV found.")


def engineer_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute defect count/rate; the rate becomes the downstream modeling target.

    Rows with non-positive quantities are discarded to avoid divide-by-zero and
    to reflect only meaningful production lots.
    """
    filtered = df[df["Quantity"] > 0].copy()
    filtered["Defect_Count"] = filtered["Quantity"] - filtered["Good Number"]
    filtered["Defect_Rate"] = filtered["Defect_Count"].div(filtered["Quantity"]).fillna(0)
    return filtered


def analyze_single_factors(df: pd.DataFrame, summary_lines: list) -> dict:
    """
    Rank individual dimensions (worker, machine, process) by mean defect rate.

    Returns the worst 10 categories per factor for downstream pairwise
    filtering, and writes bar plots to the output directory.
    """
    factors = ["UserID", "Location", "ProcCode"]
    top_10_worst = {}

    for factor in factors:
        factor_perf = df.groupby(factor)["Defect_Rate"].mean().sort_values(ascending=False)

        summary_lines.append(f"\nTop 5 Worst {factor}:")
        for idx, val in factor_perf.head(5).items():
            summary_lines.append(f"{idx}: {val:.2%}")

        top_10_worst[factor] = factor_perf.head(10).index.tolist()

        plt.figure(figsize=(10, 6))
        factor_perf.head(10).plot(kind="bar", color="salmon")
        plt.title(f"Top 10 Worst {factor} by Defect Rate")
        plt.ylabel("Mean Defect Rate")
        plt.xlabel(factor)
        plt.tight_layout()
        filename = OUTPUT_DIR / (
            f'bar_defect_by_{"worker" if factor == "UserID" else "machine" if factor == "Location" else "process"}.png'
        )
        plt.savefig(filename)
        plt.close()

    return top_10_worst


def analyze_pairs(df: pd.DataFrame, top_10_worst: dict, summary_lines: list) -> None:
    """
    Explore pairwise interactions via sparse pivot tables and heatmaps.

    The sparse representation keeps high-cardinality grids lean; matrices are
    densified only for seaborn rendering.
    """
    pairs = [("UserID", "Location"), ("UserID", "ProcCode"), ("Location", "ProcCode")]
    pair_names = {
        ("UserID", "Location"): "worker_vs_machine",
        ("UserID", "ProcCode"): "worker_vs_process",
        ("Location", "ProcCode"): "machine_vs_process",
    }

    for f1, f2 in pairs:
        filtered_df = df[df[f1].isin(top_10_worst[f1]) & df[f2].isin(top_10_worst[f2])]
        if filtered_df.empty:
            continue

        combo_perf = filtered_df.groupby([f1, f2])["Defect_Rate"].mean().reset_index()
        pivot_table = (
            combo_perf.pivot(index=f1, columns=f2, values="Defect_Rate")
            .astype(pd.SparseDtype("float", 0))
            .sparse.to_dense()
        )

        plt.figure(figsize=(12, 10))
        sns.heatmap(pivot_table, annot=True, fmt=".2f", cmap="Reds", cbar_kws={"label": "Defect Rate"})
        plt.title(f"Heatmap: {f1} vs {f2} (Top 10 Worst Filtered)")
        plt.tight_layout()
        filename = OUTPUT_DIR / f"heatmap_{pair_names[(f1, f2)]}.png"
        plt.savefig(filename)
        plt.close()

        # Global ranking across all records helps prioritize candidate splits for
        # any decision-tree exploration.
        global_combo_perf = df.groupby([f1, f2])["Defect_Rate"].mean().sort_values(ascending=False)
        summary_lines.append(f"\nTop 5 Worst Combinations ({f1} - {f2}):")
        for idx, val in global_combo_perf.head(5).items():
            summary_lines.append(f"{idx}: {val:.2%}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = engineer_kpis(load_data())

    summary_lines = [
        "QC Comprehensive Analysis Summary\n",
        "=================================\n",
    ]

    top_10_worst = analyze_single_factors(df, summary_lines)
    analyze_pairs(df, top_10_worst, summary_lines)

    summary_path = OUTPUT_DIR / "analysis_summary.txt"
    with summary_path.open("w") as f:
        f.writelines(summary_lines)


if __name__ == "__main__":
    main()
