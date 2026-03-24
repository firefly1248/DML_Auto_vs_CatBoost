"""Packt "Causal Inference and Discovery in Python" datasets.

Contains CSVs with explicit `true_effect` column (ITE/CATE ground truth).
Source: https://github.com/PacktPublishing/Causal-Inference-and-Discovery-in-Python

Datasets:
- data_11_with_interaction: 5000 obs, 20 features, heterogeneous TE
- data_11_no_interaction: 5000 obs, 20 features, near-homogeneous TE
- ml_earnings_interaction: 100 test obs, 2 features, CATE varies with proficiency
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from loguru import logger

from src.datasets._http import download_file
from src.datasets.base import CausalDataset

DATA_DIR = Path(__file__).parents[2] / "data" / "packt"

BASE_URL = "https://raw.githubusercontent.com/PacktPublishing/Causal-Inference-and-Discovery-in-Python/main/data"

FILES = {
    "interaction_train":   "data_11_with_interaction_train.csv",
    "interaction_test":    "data_11_with_interaction_test.csv",
    "no_interaction_train":"data_11_no_interaction_train.csv",
    "no_interaction_test": "data_11_no_interaction_test.csv",
    "earnings_train":      "ml_earnings_interaction_train.csv",
    "earnings_test":       "ml_earnings_interaction_test.csv",
}


def _load_data11(interaction: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test DataFrames for data_11 DGP."""
    key_train = "interaction_train"    if interaction else "no_interaction_train"
    key_test  = "interaction_test"     if interaction else "no_interaction_test"

    train_path = DATA_DIR / FILES[key_train]
    test_path  = DATA_DIR / FILES[key_test]

    download_file(f"{BASE_URL}/{FILES[key_train]}", train_path)
    download_file(f"{BASE_URL}/{FILES[key_test]}",  test_path)

    df_train = pd.read_csv(train_path)
    df_test  = pd.read_csv(test_path)
    return df_train, df_test


def load_packt_data11(
    interaction: bool = True,
) -> Iterator[CausalDataset]:
    """Load data_11 dataset using the canonical train/test split.

    Train file has observed outcomes (column 'outcome'); test file has
    ground-truth CATE (column 'true_effect') but no observed outcomes.
    Models are fit on train, CATE evaluated on test.
    """
    df_train, df_test = _load_data11(interaction)

    feature_cols = [c for c in df_train.columns if c.startswith("x")]

    X_tr  = df_train[feature_cols].values.astype(np.float32)
    T_tr  = df_train["treatment"].values.astype(np.float32)
    Y_tr  = df_train["outcome"].values.astype(np.float32)

    X_te  = df_test[feature_cols].values.astype(np.float32)
    T_te  = df_test["treatment"].values.astype(np.float32)
    tau_te = df_test["true_effect"].values.astype(np.float32)

    yield CausalDataset(
        name="packt_data11",
        X=X_tr, T=T_tr, Y=Y_tr,
        tau_true=None,
        X_test=X_te, T_test=T_te, Y_test=None,
        tau_true_test=tau_te,
        binary_treatment=True,
        n_replications=1,
        replication_id=0,
        metadata={"interaction": interaction},
    )


def load_packt_earnings() -> Iterator[CausalDataset]:
    """Load ml_earnings_interaction dataset using the canonical train/test split.

    Columns: age, python_proficiency, took_a_course, earnings, true_effect
    Train split → fit models; test split → evaluate CATE.
    """
    train_path = DATA_DIR / FILES["earnings_train"]
    test_path  = DATA_DIR / FILES["earnings_test"]

    download_file(f"{BASE_URL}/{FILES['earnings_train']}", train_path)
    download_file(f"{BASE_URL}/{FILES['earnings_test']}",  test_path)

    df_train = pd.read_csv(train_path)
    df_test  = pd.read_csv(test_path)

    # Train: age, python_proficiency, took_a_course, earnings (no tau_true)
    # Test:  age, python_proficiency, took_a_course, true_effect (no observed Y)
    feature_cols = ["age", "python_proficiency"]

    X_tr  = df_train[feature_cols].values.astype(np.float32)
    T_tr  = df_train["took_a_course"].values.astype(np.float32)
    Y_tr  = df_train["earnings"].values.astype(np.float32)

    X_te  = df_test[feature_cols].values.astype(np.float32)
    T_te  = df_test["took_a_course"].values.astype(np.float32)
    tau_te = df_test["true_effect"].values.astype(np.float32)

    yield CausalDataset(
        name="packt_earnings",
        X=X_tr, T=T_tr, Y=Y_tr,
        tau_true=None,
        X_test=X_te, T_test=T_te, Y_test=None,
        tau_true_test=tau_te,
        binary_treatment=True,
        n_replications=1,
        replication_id=0,
    )
