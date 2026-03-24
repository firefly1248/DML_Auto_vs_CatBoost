"""Statistical significance tests for model comparison.

Workflow:
    1. Load per-replication results from results/raw/*.csv
    2. For each (dataset, metric) pair, run paired Wilcoxon signed-rank test
       between the two models across replications.
    3. Apply Bonferroni correction for multiple comparisons.
    4. Return a DataFrame with p-values, effect sizes, and winners.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def compare_models(
    df: pd.DataFrame,
    model_a: str = "auto_dml",
    model_b: str = "catboost_dml",
    metrics: list[str] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank test between two models across replications.

    Tests are run per (dataset, metric). Bonferroni correction is applied
    across all tests performed.

    Parameters
    ----------
    df      : long-form DataFrame with columns [dataset, model, replication_id, *metrics]
    model_a : name of first model (rows where model == model_a)
    model_b : name of second model
    metrics : metric columns to test; defaults to ["pehe", "cate_r2", "ate_bias", "policy_risk"]
    alpha   : familywise significance level (after Bonferroni correction)

    Returns
    -------
    DataFrame with columns:
        dataset, metric,
        mean_a, mean_b, std_a, std_b,
        delta (mean_b - mean_a),
        p_value (raw), p_value_bonf (corrected),
        significant (bool, after correction),
        winner ("model_a" | "model_b" | "tie"),
        effect_size (Cohen's d)
    """
    if metrics is None:
        metrics = ["pehe", "cate_r2", "ate_bias", "policy_risk"]

    a = df[df["model"] == model_a].set_index(["dataset", "replication_id"])
    b = df[df["model"] == model_b].set_index(["dataset", "replication_id"])

    rows = []
    datasets = df["dataset"].unique()

    for ds in sorted(datasets):
        for metric in metrics:
            try:
                vals_a = a.loc[ds, metric].dropna().values
                vals_b = b.loc[ds, metric].dropna().values
            except KeyError:
                continue

            # Align on common replication indices
            common = np.intersect1d(
                a.loc[ds].index if ds in a.index else [],
                b.loc[ds].index if ds in b.index else [],
            )
            if len(common) < 5:
                continue  # too few paired observations

            va = a.loc[(ds, common), metric].values.astype(float)
            vb = b.loc[(ds, common), metric].values.astype(float)

            mask = ~(np.isnan(va) | np.isnan(vb))
            va, vb = va[mask], vb[mask]
            if len(va) < 5:
                continue

            stat, p_raw = stats.wilcoxon(va, vb, alternative="two-sided", zero_method="wilcox")

            # Cohen's d on differences
            diff = vb - va
            d = float(np.mean(diff) / (np.std(diff) + 1e-12))

            rows.append({
                "dataset":  ds,
                "metric":   metric,
                "n_reps":   len(va),
                "mean_a":   float(np.mean(va)),
                "mean_b":   float(np.mean(vb)),
                "std_a":    float(np.std(va)),
                "std_b":    float(np.std(vb)),
                "delta":    float(np.mean(vb) - np.mean(va)),
                "p_value":  float(p_raw),
                "effect_size_d": d,
            })

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)

    # Bonferroni correction
    n_tests = len(result)
    result["p_value_bonf"] = (result["p_value"] * n_tests).clip(upper=1.0)
    result["significant"]  = result["p_value_bonf"] < alpha

    # Determine winner (lower=better for pehe/ate_bias; higher=better for cate_r2)
    higher_is_better = {"cate_r2"}

    def _winner(row):
        if not row["significant"]:
            return "tie"
        if row["metric"] in higher_is_better:
            return "model_b" if row["delta"] > 0 else "model_a"
        else:
            return "model_b" if row["delta"] < 0 else "model_a"

    result["winner"] = result.apply(_winner, axis=1)

    # Replace model_a/model_b with actual names
    result["winner"] = result["winner"].map(
        {"model_a": model_a, "model_b": model_b, "tie": "tie"}
    )

    return result.sort_values(["dataset", "metric"]).reset_index(drop=True)


def print_significance_table(result: pd.DataFrame, model_a: str, model_b: str) -> None:
    """Pretty-print the significance test results."""
    if result.empty:
        print("No results to display.")
        return

    print(f"\n{'='*95}")
    print(f"Statistical comparison: {model_a}  vs  {model_b}")
    print(f"Wilcoxon signed-rank, Bonferroni-corrected (α=0.05)")
    print(f"{'='*95}")
    print(f"{'Dataset':<28} {'Metric':<14} {'Mean A':>10} {'Mean B':>10} "
          f"{'p(raw)':>10} {'p(bonf)':>10} {'Sig':>5} {'Winner':<20}")
    print("-" * 95)

    for _, row in result.iterrows():
        sig_marker = "✓" if row["significant"] else " "
        winner = row["winner"] if row["significant"] else "—"
        print(
            f"{row['dataset']:<28} {row['metric']:<14} "
            f"{row['mean_a']:>10.4f} {row['mean_b']:>10.4f} "
            f"{row['p_value']:>10.4f} {row['p_value_bonf']:>10.4f} "
            f"{sig_marker:>5}  {winner:<20}"
        )
    print(f"{'='*95}\n")


def load_results(results_dir: Path | None = None) -> pd.DataFrame:
    """Load all CSV files from results/raw/ into one DataFrame."""
    if results_dir is None:
        from src.config import RAW_DIR
        results_dir = RAW_DIR

    dfs = []
    for p in sorted(Path(results_dir).glob("*.csv")):
        try:
            dfs.append(pd.read_csv(p))
        except Exception:
            pass
    if not dfs:
        raise FileNotFoundError(f"No result CSVs found in {results_dir}")
    return pd.concat(dfs, ignore_index=True)
