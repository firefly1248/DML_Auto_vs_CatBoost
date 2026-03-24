"""Methodological audit of benchmark results."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, wilcoxon

raw_dir = Path(__file__).parents[1] / "results" / "raw"
dfs = [pd.read_csv(f) for f in raw_dir.glob("*.csv")]
df = pd.concat(dfs, ignore_index=True)
df = df.drop_duplicates(subset=["dataset", "model", "replication_id"], keep="last")

# ── 1. ihdp_A vs ihdp_econml_A: same DGP? ────────────────────────────────────
print("=== 1. ihdp_A vs ihdp_econml_A — are they the same DGP? ===")
for model in ["auto_dml", "catboost_dml"]:
    a = df[(df["dataset"] == "ihdp_A") & (df["model"] == model)].set_index("replication_id")["pehe"]
    b = df[(df["dataset"] == "ihdp_econml_A") & (df["model"] == model)].set_index("replication_id")["pehe"]
    common = a.index.intersection(b.index)
    if len(common) > 2:
        r, _ = pearsonr(a[common], b[common])
        diff = abs(a[common].mean() - b[common].mean())
        print(f"  {model}: corr={r:.4f}, |mean_diff|={diff:.4f}")
print()

# ── 2. Practical effect sizes ─────────────────────────────────────────────────
def cohens_d(a, b):
    s = np.sqrt((np.std(a, ddof=1) ** 2 + np.std(b, ddof=1) ** 2) / 2)
    return abs(np.mean(a) - np.mean(b)) / s if s > 0 else 0.0

print("=== 2. Effect sizes per dataset (PEHE) ===")
print(f"  {'Dataset':30s}  {'d':>6}  {'rel%':>7}  {'p':>8}  {'sig':3}  {'n':>5}  {'note'}")
for ds in sorted(df["dataset"].unique()):
    sub = df[df["dataset"] == ds].dropna(subset=["pehe"])
    a_s = sub[sub["model"] == "auto_dml"].set_index("replication_id")["pehe"]
    c_s = sub[sub["model"] == "catboost_dml"].set_index("replication_id")["pehe"]
    common = a_s.index.intersection(c_s.index)
    if len(common) < 2:
        print(f"  {ds:30s}  n={len(common)} — too few pairs")
        continue
    a, c = a_s[common].values, c_s[common].values
    d = cohens_d(a, c)
    rel = (c.mean() - a.mean()) / c.mean() * 100
    try:
        _, p = wilcoxon(a, c)
    except Exception:
        p = float("nan")
    sig = "*" if p < 0.05 else " "
    note = ""
    if d < 0.2:
        note = "negligible effect"
    elif d < 0.5:
        note = "small effect"
    elif d < 0.8:
        note = "medium effect"
    else:
        note = "large effect"
    winner = "Auto" if rel > 0 else "CatBoost"
    print(f"  {ds:30s}  {d:6.3f}  {rel:+7.1f}%  {p:8.4f}  {sig:3}  {len(common):>5}  {winner} — {note}")
print()

# ── 3. IHDP-B outlier check ───────────────────────────────────────────────────
print("=== 3. IHDP-B: outlier sensitivity ===")
for ds in ["ihdp_B", "ihdp_econml_B"]:
    sub = df[df["dataset"] == ds].dropna(subset=["pehe"])
    a_s = sub[sub["model"] == "auto_dml"].set_index("replication_id")["pehe"]
    c_s = sub[sub["model"] == "catboost_dml"].set_index("replication_id")["pehe"]
    common = a_s.index.intersection(c_s.index)
    a, c = a_s[common].values, c_s[common].values
    # median instead of mean
    print(f"  {ds}: median Auto={np.median(a):.4f}, median CatBoost={np.median(c):.4f}")
    # without top-5% outliers
    p95 = np.percentile(np.maximum(a, c), 95)
    mask = (a < p95) & (c < p95)
    print(f"     trimmed (excl top5%): Auto={a[mask].mean():.4f}, CatBoost={c[mask].mean():.4f}, n={mask.sum()}")
print()

# ── 4. NaN / failed runs ─────────────────────────────────────────────────────
print("=== 4. Failed runs (NaN pehe) ===")
nan_rows = df[df["pehe"].isna()][["dataset", "model", "replication_id"]]
if len(nan_rows):
    print(nan_rows.groupby(["dataset", "model"]).size().to_string())
else:
    print("  None")
print()

# ── 5. Bonferroni correction ─────────────────────────────────────────────────
print("=== 5. Multiple comparisons: Bonferroni correction ===")
testable = []
for ds in sorted(df["dataset"].unique()):
    sub = df[df["dataset"] == ds].dropna(subset=["pehe"])
    a_s = sub[sub["model"] == "auto_dml"].set_index("replication_id")["pehe"]
    c_s = sub[sub["model"] == "catboost_dml"].set_index("replication_id")["pehe"]
    common = a_s.index.intersection(c_s.index)
    if len(common) < 6:
        continue
    a, c = a_s[common].values, c_s[common].values
    try:
        _, p = wilcoxon(a, c)
        testable.append((ds, p, a.mean(), c.mean()))
    except Exception:
        pass

n_tests = len(testable)
alpha_corrected = 0.05 / n_tests
print(f"  Number of tests: {n_tests}, Bonferroni threshold: {alpha_corrected:.5f}")
for ds, p, a_mean, c_mean in testable:
    sig = "significant" if p < alpha_corrected else "NOT significant"
    winner = "Auto" if a_mean < c_mean else "CatBoost"
    print(f"  {ds:30s}: p={p:.6f}  => {sig} ({winner})")
