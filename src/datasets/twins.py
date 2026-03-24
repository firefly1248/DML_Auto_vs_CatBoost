"""Twins dataset loader.

Semi-synthetic: both twins' outcomes observed → true ITE per unit.
Treatment = heavier twin at birth. Outcome = 1-year mortality (binary).
~11,400 same-sex twin pairs born 1989-1991 with weight < 2kg (NBER data).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from loguru import logger

from src.datasets._http import download_file
from src.datasets._split import train_test_split_arrays
from src.datasets.base import CausalDataset

DATA_DIR = Path(__file__).parents[2] / "data" / "twins"

URLS = {
    "x": "https://raw.githubusercontent.com/AMLab-Amsterdam/CEVAE/master/datasets/TWINS/twin_pairs_X_3years_samesex.csv",
    "y": "https://raw.githubusercontent.com/AMLab-Amsterdam/CEVAE/master/datasets/TWINS/twin_pairs_Y_3years_samesex.csv",
}


def _load_raw() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    x_path = DATA_DIR / "twins_X.csv"
    y_path = DATA_DIR / "twins_Y.csv"

    ok = download_file(URLS["x"], x_path) and download_file(URLS["y"], y_path)
    if not ok:
        raise RuntimeError(
            "Failed to download Twins dataset. Download manually from "
            "https://github.com/AMLab-Amsterdam/CEVAE/tree/master/datasets/TWINS "
            f"and place files in {DATA_DIR}"
        )

    df_x = pd.read_csv(x_path, index_col=0)
    df_y = pd.read_csv(y_path, index_col=0)

    # ── Drop causally uninformative columns ───────────────────────────────────
    # infant_id_0 / infant_id_1: administrative row identifiers (71 k unique
    #   values each) — pure noise with zero causal meaning.
    # bord_1: birth order of twin 1. Since bord_0 + bord_1 = 3 for every row
    #   (the pair is always births #1+#2 or #2+#3 of the mother), bord_1 is a
    #   perfect linear function of bord_0 and adds no information.
    # brstate_reg / stoccfipb_reg / mplbir_reg: coarsened regional aggregates
    #   that are deterministic functions of the more granular state columns
    #   already present — keeping both would introduce perfect multicollinearity.
    _DROP = [
        "infant_id_0", "infant_id_1",   # row IDs
        "bord_1",                         # bord_0 + bord_1 = 3 always
        "brstate_reg", "stoccfipb_reg", "mplbir_reg",  # aggregated duplicates
    ]
    present_drop = [c for c in _DROP if c in df_x.columns]
    df_x = df_x.drop(columns=present_drop)

    # Impute covariate NaNs with column means computed on the FULL covariate
    # matrix (before any outcome-based filtering) to avoid selection bias.
    col_means = df_x.mean()
    df_x = df_x.fillna(col_means)

    # Align on index and drop the rare rows where mortality is missing
    df = df_x.join(df_y[["mort_0", "mort_1"]], how="inner")
    df = df.dropna(subset=["mort_0", "mort_1"])

    X  = df.drop(columns=["mort_0", "mort_1"]).values.astype(np.float32)
    y0 = df["mort_0"].values.astype(np.float32)
    y1 = df["mort_1"].values.astype(np.float32)
    return X, y0, y1


def load_twins(
    random_state: int = 42,
    test_fraction: float = 0.2,
) -> Iterator[CausalDataset]:
    """Load the Twins dataset with a train/test split.

    Both potential outcomes (y0, y1) are observed for each unit, giving
    exact ITE ground truth on the test set.

    Treatment assignment simulates realistic confounding using a logistic model
    on the first N_CONFOUNDERS_TWINS covariates (place of delivery, birth
    attendant, birth state, state FIPS code, mother's age group — columns 0–4
    after ID/duplicate exclusions).  Using multiple covariates reflects the
    genuine confounding structure and avoids an artificially easy propensity
    estimation task.

    Yields a single CausalDataset (no replications; the whole dataset is used).
    """
    rng = np.random.default_rng(random_state)

    X, y0, y1 = _load_raw()

    # ── Confounded treatment assignment ──────────────────────────────────────
    # Use the first 5 covariates (place of delivery, birth attendant, birth
    # state, state FIPS code, mother's age group) with random coefficients so
    # that the confounding structure changes across experiments when
    # random_state changes, while remaining realistic.
    n_conf = min(5, X.shape[1])
    X_std = (X[:, :n_conf] - X[:, :n_conf].mean(0)) / (X[:, :n_conf].std(0) + 1e-8)
    coef = rng.standard_normal(n_conf).astype(np.float32)
    logit = X_std @ coef
    propensity = (1 / (1 + np.exp(-logit))).astype(np.float32)
    T = rng.binomial(1, propensity).astype(np.float32)

    Y   = T * y1 + (1 - T) * y0
    tau = y1 - y0  # true ITE (known because both outcomes observed)

    # ── Train / test split ───────────────────────────────────────────────────
    splits = train_test_split_arrays(X, T, Y, tau, y0, y1, propensity,
                                     test_fraction=test_fraction,
                                     random_state=random_state)
    (X_tr, X_te), (T_tr, T_te), (Y_tr, Y_te), (tau_tr, tau_te), \
    (y0_tr, y0_te), (y1_tr, y1_te), (prop_tr, prop_te) = splits

    yield CausalDataset(
        name="twins",
        X=X_tr, T=T_tr, Y=Y_tr,
        tau_true=tau_tr, mu0_true=y0_tr, mu1_true=y1_tr,
        propensity=prop_tr,
        X_test=X_te, T_test=T_te, Y_test=Y_te,
        tau_true_test=tau_te,
        binary_treatment=True,
        n_replications=1,
        replication_id=0,
    )
