"""Dataset loaders for causal inference benchmarks."""
from src.datasets.base import CausalDataset
from src.datasets.ihdp import load_ihdp
from src.datasets.twins import load_twins
from src.datasets.jobs import load_jobs
from src.datasets.nie_wager import load_nie_wager, load_all_nie_wager_setups
from src.datasets.econml_synthetic import load_ihdp_econml, load_partially_linear, load_make_heterogeneous
from src.datasets.dowhy_synthetic import load_dowhy_linear, load_dowhy_nonlinear
from src.datasets.packt import load_packt_data11, load_packt_earnings
from src.datasets.news import load_news
from src.datasets.acic2019 import load_acic2019

__all__ = [
    "CausalDataset",
    "load_ihdp",
    "load_twins",
    "load_jobs",
    "load_nie_wager",
    "load_all_nie_wager_setups",
    "load_ihdp_econml",
    "load_partially_linear",
    "load_make_heterogeneous",
    "load_dowhy_linear",
    "load_dowhy_nonlinear",
    "load_packt_data11",
    "load_packt_earnings",
    "load_news",
    "load_acic2019",
]

# Registry: dataset_name -> (loader_fn, default_kwargs)
DATASET_REGISTRY = {
    "ihdp_B":                (load_ihdp,              {"surface": "B", "n_reps": 100}),
    "ihdp_econml_A":         (load_ihdp_econml,       {"surface": "A", "n_reps": 100}),
    "ihdp_econml_B":         (load_ihdp_econml,       {"surface": "B", "n_reps": 100}),
    "twins":                 (load_twins,              {}),
    "jobs":                  (load_jobs,               {}),
    "nie_wager_A":           (load_nie_wager,          {"setup": "A", "n_reps": 100}),
    "nie_wager_B":           (load_nie_wager,          {"setup": "B", "n_reps": 100}),
    "nie_wager_C":           (load_nie_wager,          {"setup": "C", "n_reps": 100}),
    "nie_wager_D":           (load_nie_wager,          {"setup": "D", "n_reps": 100}),
    "econml_partial_linear": (load_partially_linear,   {"n_reps": 100}),

    "dowhy_linear":          (load_dowhy_linear,       {"n_reps": 100}),
    "dowhy_nonlinear":       (load_dowhy_nonlinear,    {"n_reps": 100}),
    "packt_data11":          (load_packt_data11,       {"interaction": True}),
    "packt_earnings":        (load_packt_earnings,     {}),
    # "news" excluded: see config.py comment
    "acic2019":              (load_acic2019,           {"n_reps": 10}),
}
