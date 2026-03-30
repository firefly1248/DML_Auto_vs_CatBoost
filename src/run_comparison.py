"""Main experiment runner: compare AutoDML vs CatBoostDML across datasets.

Evaluation protocol
-------------------
1. Fit on the training split (dataset.X, T, Y).
2. Predict CATE on the held-out test split (dataset.X_test).
3. Compute metrics vs dataset.tau_true_test (or ate_true).

Features
--------
- Parallel replications via joblib (--n_jobs, default: all cores)
- Incremental resume: skips already-computed (dataset, model, rep) triples
- Single random seed config via src/config.py

Usage:
    uv run python src/run_comparison.py --dataset nie_wager_B --n_reps 100
    uv run python src/run_comparison.py --dataset ihdp_B --n_reps 1000 --n_jobs 4
    uv run python src/run_comparison.py --dataset all
    uv run python src/run_comparison.py --dataset nie_wager_B --resume  # skip done reps
"""
from __future__ import annotations

import argparse
import csv
import inspect
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from loguru import logger

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.config import (
    CB_TUNE_MIN_N,
    DEFAULT_N_JOBS,
    GLOBAL_SEED,
    N_REPS,
    RAW_DIR,
)
from src.datasets import DATASET_REGISTRY, CausalDataset
from src.evaluation.metrics import METRIC_KEYS, compute_all_metrics
from src.models import MODEL_REGISTRY

CSV_FIELDNAMES = ["dataset", "model", "replication_id"] + METRIC_KEYS + ["fit_time_s"]
_FAIL_ROW_METRICS = {k: float("nan") for k in METRIC_KEYS}


# ── test-split resolution ──────────────────────────────────────────────────────

def _get_test_split(
    dataset: CausalDataset,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (X_test, T_test, Y_test, tau_true_test).

    Uses the canonical split if present, otherwise creates a 80/20 split.
    When dataset.W is set, W is split in parallel so dataset.W stays aligned
    with the trimmed training X.
    """
    if dataset.has_test_split:
        return dataset.X_test, dataset.T_test, dataset.Y_test, dataset.tau_true_test

    from src.datasets._split import train_test_split_arrays

    arrays = [dataset.X, dataset.T, dataset.Y]
    has_tau = dataset.tau_true is not None
    has_W   = dataset.W is not None
    if has_tau:
        arrays.append(dataset.tau_true)
    if has_W:
        arrays.append(dataset.W)

    splits = train_test_split_arrays(*arrays, test_fraction=0.2, random_state=random_state)
    (X_tr, X_te), (T_tr, T_te), (Y_tr, Y_te) = splits[:3]
    idx = 3
    tau_te = None
    if has_tau:
        tau_te = splits[idx][1]
        dataset.tau_true = splits[idx][0]
        idx += 1
    if has_W:
        dataset.W = splits[idx][0]
        idx += 1

    dataset.X = X_tr
    dataset.T = T_tr
    dataset.Y = Y_tr

    return X_te, T_te, Y_te, tau_te


# ── single-replication worker (picklable for joblib) ──────────────────────────

def _worker(
    ds: CausalDataset,
    model_name: str,
    random_state: int,
) -> dict:
    """Fit one model on one replication and return a metrics row."""
    ModelClass = MODEL_REGISTRY[model_name]
    model = ModelClass(random_state=random_state)

    X_te, T_te, Y_te, tau_te = _get_test_split(ds, random_state)

    t0 = time.perf_counter()
    try:
        model.fit(ds.X, ds.T, ds.Y, W=ds.W)
    except Exception as e:
        logger.error(f"[{model_name}] fit failed on {ds.name} rep {ds.replication_id}: {e}")
        return {
            "dataset": ds.name, "model": model_name,
            "replication_id": ds.replication_id,
            **_FAIL_ROW_METRICS,
            "fit_time_s": float("nan"),
        }
    fit_time = time.perf_counter() - t0

    tau_pred = model.predict_cate(X_te)
    metrics = compute_all_metrics(
        tau_pred=tau_pred,
        tau_true=tau_te,
        ate_true=ds.ate_true,
        binary_treatment=ds.binary_treatment,
    )

    logger.info(
        f"[{model_name}] {ds.name} rep={ds.replication_id:4d} | "
        f"PEHE={metrics['pehe']:.4f}  ATE_bias={metrics['ate_bias']:.4f}  "
        f"R²={metrics['cate_r2']:.4f}  t={fit_time:.1f}s"
    )

    return {
        "dataset": ds.name,
        "model": model_name,
        "replication_id": ds.replication_id,
        **metrics,
        "fit_time_s": fit_time,
    }


# run_single is the public API used by tests
run_single = _worker


# ── resume helpers ────────────────────────────────────────────────────────────

def _load_done(output_path: Path, dataset_name: str | None = None) -> set[tuple[str, int]]:
    """Return set of (model_name, replication_id) already in any CSV for this dataset.

    When dataset_name is given, scans ALL existing CSVs in RAW_DIR that start with
    that prefix so --resume works across sessions (not just within the same run).
    """
    done: set[tuple[str, int]] = set()
    paths_to_scan: list[Path] = []

    if dataset_name is not None:
        paths_to_scan = sorted(RAW_DIR.glob(f"{dataset_name}_*.csv"))

    # Always include the current output_path (may be new / not yet in glob)
    if output_path not in paths_to_scan and output_path.exists():
        paths_to_scan.append(output_path)

    for path in paths_to_scan:
        try:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    done.add((row["model"], int(row["replication_id"])))
        except Exception:
            pass  # skip corrupt files silently
    return done


# ── dataset runner ────────────────────────────────────────────────────────────

def run_dataset(
    dataset_name: str,
    n_reps: int | None = None,
    models: list[str] | None = None,
    random_state: int = GLOBAL_SEED,
    n_jobs: int = DEFAULT_N_JOBS,
    output_path: Path | None = None,
    resume: bool = False,
) -> list[dict]:
    """Run comparison for one dataset across all models with parallel replications.

    Parameters
    ----------
    dataset_name : key in DATASET_REGISTRY
    n_reps       : override replication count
    models       : list of model keys; defaults to all
    random_state : master seed (from src/config.py by default)
    n_jobs       : joblib workers (-1 = all cores, 1 = sequential)
    output_path  : CSV path; auto-generated if None
    resume       : if True, skip (model, rep_id) pairs already in output_path
    """
    if dataset_name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset: {dataset_name!r}. Available: {list(DATASET_REGISTRY)}"
        )

    loader_fn, default_kwargs = DATASET_REGISTRY[dataset_name]
    kwargs = dict(default_kwargs)
    loader_params = inspect.signature(loader_fn).parameters
    if "n_reps" in loader_params:
        if n_reps is not None:
            kwargs["n_reps"] = n_reps
        elif dataset_name in N_REPS:
            kwargs["n_reps"] = N_REPS[dataset_name]

    if models is None:
        models = list(MODEL_REGISTRY.keys())

    if output_path is None:
        if resume:
            # Reuse the most recent existing CSV for this dataset (cross-session resume)
            existing = sorted(RAW_DIR.glob(f"{dataset_name}_*.csv"))
            if existing:
                output_path = existing[-1]
            else:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = RAW_DIR / f"{dataset_name}_{ts}.csv"
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = RAW_DIR / f"{dataset_name}_{ts}.csv"

    done = _load_done(output_path, dataset_name if resume else None) if resume else set()

    # Build work list
    work: list[tuple[CausalDataset, str]] = []
    for ds in loader_fn(**kwargs):
        n_train = len(ds.X)
        for model_name in models:
            if model_name == "tuned_catboost_dml" and n_train < CB_TUNE_MIN_N:
                # TunedCatBoostDML is excluded for small datasets: with n_train < CB_TUNE_MIN_N
                # the 50-trial Optuna search cannot converge reliably (noisy R-loss estimates,
                # CausalForestDML instability). See config.py CB_TUNE_MIN_N and PLAN.md.
                continue
            if (model_name, ds.replication_id) not in done:
                work.append((ds, model_name))

    if not work:
        logger.info(f"All replications already done for {dataset_name}. Use --resume to verify.")
        return []

    logger.info(
        f"{dataset_name}: {len(work)} jobs "
        f"({'resuming' if resume and done else 'fresh'}, n_jobs={n_jobs})"
    )

    # Run — parallel or sequential
    if n_jobs == 1:
        rows = [_worker(ds, m, random_state) for ds, m in work]
    else:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            delayed(_worker)(ds, m, random_state) for ds, m in work
        )

    # Write results — append if resuming, create new otherwise
    mode = "a" if resume and output_path.exists() else "w"
    with open(output_path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if mode == "w":
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, float("nan")) for k in CSV_FIELDNAMES})

    logger.success(f"Results saved to {output_path}  ({len(rows)} rows)")
    return rows


# ── summary printer ────────────────────────────────────────────────────────────

def print_summary(rows: list[dict]) -> None:
    from collections import defaultdict

    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["dataset"], r["model"])].append(r)

    cols = ["pehe", "cate_r2", "ate_bias", "policy_risk", "fit_time_s"]
    print("\n" + "=" * 100)
    print(f"{'Dataset':<25} {'Model':<22} {'PEHE':>14} {'CATE_R2':>14} "
          f"{'ATE_bias':>14} {'Pol.risk':>14} {'Time(s)':>9}")
    print("=" * 100)

    for (ds_name, model_name), reps in sorted(grouped.items()):
        row_vals = {}
        for m in cols:
            vals = [r[m] for r in reps if not np.isnan(r.get(m, float("nan")))]
            row_vals[m] = f"{np.mean(vals):.4f}±{np.std(vals):.4f}" if vals else "           NaN"
        print(
            f"{ds_name:<25} {model_name:<22}"
            f"{row_vals['pehe']:>14} {row_vals['cate_r2']:>14} "
            f"{row_vals['ate_bias']:>14} {row_vals['policy_risk']:>14} "
            f"{row_vals['fit_time_s']:>9}"
        )
    print("=" * 100 + "\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="DML Auto vs CatBoost — causal inference benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset", default="nie_wager_B",
        help=f"Dataset name or 'all'. Choices: {list(DATASET_REGISTRY)}"
    )
    parser.add_argument("--n_reps",  type=int,  default=None, help="Override replication count")
    parser.add_argument("--models",  nargs="+", default=None, help="Model keys to run")
    parser.add_argument("--seed",    type=int,  default=GLOBAL_SEED)
    parser.add_argument("--n_jobs",  type=int,  default=DEFAULT_N_JOBS,
                        help="Parallel workers (-1=all cores, 1=sequential)")
    parser.add_argument("--resume",  action="store_true",
                        help="Skip (model, rep_id) pairs already written to CSV")
    args = parser.parse_args()

    datasets_to_run = list(DATASET_REGISTRY) if args.dataset == "all" else [args.dataset]

    all_rows: list[dict] = []
    for ds_name in datasets_to_run:
        logger.info(f"\n{'='*60}\nDataset: {ds_name}\n{'='*60}")
        rows = run_dataset(
            ds_name,
            n_reps=args.n_reps,
            models=args.models,
            random_state=args.seed,
            n_jobs=args.n_jobs,
            resume=args.resume,
        )
        all_rows.extend(rows)

    if all_rows:
        print_summary(all_rows)


if __name__ == "__main__":
    main()
