"""Results analysis script (run as: uv run python notebooks/results_analysis.py).

Reads all CSVs from results/raw/, aggregates, and produces:
- Console summary table
- results/tables/comparison_table.csv
- results/figures/pehe_boxplot.png
- results/figures/ate_bias_bar.png
- results/figures/cate_r2_bar.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parents[1]))

RESULTS_RAW   = Path(__file__).parents[1] / "results" / "raw"
RESULTS_FIG   = Path(__file__).parents[1] / "results" / "figures"
RESULTS_TABLE = Path(__file__).parents[1] / "results" / "tables"
RESULTS_FIG.mkdir(parents=True, exist_ok=True)
RESULTS_TABLE.mkdir(parents=True, exist_ok=True)

MODEL_LABELS = {
    "CausalForestDML_auto":     "DML-Auto",
    "CausalForestDML_catboost": "DML-CatBoost",
}
PALETTE = {
    "DML-Auto":     "#2196F3",  # blue
    "DML-CatBoost": "#FF5722",  # orange-red
}


def load_all_results() -> pd.DataFrame:
    """Load all CSV files from results/raw/."""
    dfs = []
    for csv_path in sorted(RESULTS_RAW.glob("*.csv")):
        try:
            df = pd.read_csv(csv_path)
            dfs.append(df)
        except Exception as e:
            print(f"Warning: could not read {csv_path}: {e}")
    if not dfs:
        raise FileNotFoundError(f"No CSV files found in {RESULTS_RAW}")
    return pd.concat(dfs, ignore_index=True)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std per (dataset, model)."""
    metrics = ["pehe", "cate_r2", "ate_bias", "ate_rel_bias", "policy_risk", "fit_time_s"]
    agg = (
        df.groupby(["dataset", "model"])[metrics]
        .agg(["mean", "std"])
        .round(4)
    )
    agg.columns = ["_".join(c) for c in agg.columns]
    return agg.reset_index()


def plot_boxplot(df: pd.DataFrame, metric: str, title: str, filename: str) -> None:
    df = df.copy()
    df["model_label"] = df["model"].map(MODEL_LABELS).fillna(df["model"])

    datasets = sorted(df["dataset"].unique())
    n_ds = len(datasets)

    fig, axes = plt.subplots(1, n_ds, figsize=(max(5 * n_ds, 8), 5), sharey=False)
    if n_ds == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        sub = df[df["dataset"] == ds].dropna(subset=[metric])
        if sub.empty:
            ax.set_title(ds)
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue
        sns.boxplot(
            data=sub, x="model_label", y=metric,
            palette=PALETTE, ax=ax, width=0.5,
        )
        ax.set_title(ds, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel(metric if ax == axes[0] else "")
        ax.tick_params(axis="x", rotation=15)

    fig.suptitle(title, fontsize=12, y=1.02)
    plt.tight_layout()
    path = RESULTS_FIG / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_bar_comparison(agg: pd.DataFrame, metric_mean: str, metric_std: str, title: str, filename: str) -> None:
    agg = agg.copy()
    agg["model_label"] = agg["model"].map(MODEL_LABELS).fillna(agg["model"])

    datasets = sorted(agg["dataset"].unique())
    x = np.arange(len(datasets))
    models = list(MODEL_LABELS.values())
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, 2 * len(datasets)), 5))
    for idx, m_label in enumerate(models):
        sub = agg[agg["model_label"] == m_label].set_index("dataset")
        means = [sub.loc[ds, metric_mean] if ds in sub.index else np.nan for ds in datasets]
        stds  = [sub.loc[ds, metric_std]  if ds in sub.index else 0.0   for ds in datasets]
        ax.bar(
            x + idx * width, means, width,
            yerr=stds, capsize=4,
            label=m_label, color=PALETTE[m_label], alpha=0.85,
        )

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(datasets, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    path = RESULTS_FIG / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def print_summary_table(agg: pd.DataFrame) -> None:
    agg = agg.copy()
    agg["model_label"] = agg["model"].map(MODEL_LABELS).fillna(agg["model"])

    print("\n" + "=" * 100)
    print(f"{'Dataset':<28} {'Model':<18} {'PEHE':>12} {'CATE_R²':>12} {'ATE_bias':>12} {'Pol.risk':>12} {'Time(s)':>10}")
    print("=" * 100)

    for _, row in agg.sort_values(["dataset", "model_label"]).iterrows():
        def fmt(col_mean, col_std):
            m = row.get(col_mean, np.nan)
            s = row.get(col_std, np.nan)
            if np.isnan(m):
                return f"{'NaN':>12}"
            return f"{m:>7.4f}±{s:>6.4f}"

        print(
            f"{row['dataset']:<28} {row['model_label']:<18}"
            f"{fmt('pehe_mean','pehe_std')}"
            f"{fmt('cate_r2_mean','cate_r2_std')}"
            f"{fmt('ate_bias_mean','ate_bias_std')}"
            f"{fmt('policy_risk_mean','policy_risk_std')}"
            f"{fmt('fit_time_s_mean','fit_time_s_std')}"
        )
    print("=" * 100 + "\n")


def main():
    print("Loading results...")
    df = load_all_results()
    print(f"Loaded {len(df)} rows from {df['dataset'].nunique()} datasets, {df['model'].nunique()} models")

    agg = aggregate(df)
    agg_path = RESULTS_TABLE / "comparison_table.csv"
    agg.to_csv(agg_path, index=False)
    print(f"Saved aggregated table: {agg_path}")

    print_summary_table(agg)

    # Plots — only for datasets with ITE ground truth (pehe not all-NaN)
    df_ite = df[df["pehe"].notna()]
    if not df_ite.empty:
        plot_boxplot(df_ite, "pehe",        "PEHE by Dataset and Model",     "pehe_boxplot.png")
        plot_boxplot(df_ite, "cate_r2",     "CATE R² by Dataset and Model",  "cate_r2_boxplot.png")
        plot_boxplot(df_ite, "policy_risk", "Policy Risk by Dataset/Model",  "policy_risk_boxplot.png")

    df_ate = df[df["ate_bias"].notna()]
    if not df_ate.empty:
        plot_bar_comparison(agg, "pehe_mean", "pehe_std",
                            "Mean PEHE (lower=better)", "pehe_bar.png")
        plot_bar_comparison(agg, "ate_bias_mean", "ate_bias_std",
                            "ATE Bias (lower=better)", "ate_bias_bar.png")
        plot_bar_comparison(agg, "cate_r2_mean", "cate_r2_std",
                            "CATE R² (higher=better)", "cate_r2_bar.png")

    print("Done.")


if __name__ == "__main__":
    main()
