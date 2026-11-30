"""Pre-operative mobile health (EMA + Fitbit) prediction of recovery after lumbar spine surgery.

Reference implementation for:

* Greenberg JK*, Frumkin M*, Xu Z*, et al. "Preoperative Mobile Health Data Improve
  Predictions of Recovery From Lumbar Spine Surgery." Neurosurgery, 2024.
  https://doi.org/10.1227/neu.0000000000002911   (1-month outcomes)
* Yakdan S*, Xu Z*, et al. "Real-Time Symptom and Wearable Monitoring May Improve
  Prediction of Postoperative Recovery in Lumbar Spine Surgery Beyond Standard
  Measures." Neurosurgery, 2026. https://doi.org/10.1227/neu.0000000000004195
  (12-month outcomes)
"""

from __future__ import annotations

import pandas as pd

from . import features
from .evaluation import BootstrapResult, compare_feature_sets, feature_importance, loo_bootstrap, select_model
from .modeling import CONFOUNDERS, MODELS, CorrelationFilter, SelectKBestWithConfounders, make_pipeline
from .outcomes import ONE_MONTH, OUTCOMES, TWELVE_MONTH, binarize_outcomes
from .synthetic import EMA_DOMAINS, SyntheticSpineCohort, make_synthetic_cohort

__version__ = "0.1.0"

PROM_COLUMNS = (
    "promis_pain_interference", "promis_physical_function", "promis_pain_intensity", "promis_anxiety",
    "nrs_back_pain", "nrs_leg_pain", "odi", "pcs13", "phq9", "modified_frailty_index", "elixhauser",
)


def build_features(cohort, domains=EMA_DOMAINS) -> dict[str, pd.DataFrame]:
    """Run feature engineering on raw data.

    Returns ``{"confounders", "proms", "ema", "fitbit", "ema_fitbit"}``, each indexed by patient.
    ``cohort`` needs ``clinical``, ``ema`` and ``minutes`` laid out like
    :class:`SyntheticSpineCohort`.
    """
    idx = cohort.clinical.index
    comp = features.domain_composites(cohort.ema, domains)
    names = list(domains)
    return {
        "confounders": cohort.clinical[list(CONFOUNDERS)],
        "proms": cohort.clinical[[c for c in PROM_COLUMNS if c in cohort.clinical]],
        "ema": features.ema_features(comp, names).reindex(idx),
        "fitbit": features.fitbit_features(cohort.minutes).reindex(idx),
        "ema_fitbit": features.ema_fitbit_features(comp, cohort.minutes, names).reindex(idx),
    }


FEATURE_SETS = {
    "Traditional PROMs": ["proms"],
    "Fitbit": ["fitbit"],
    "EMA": ["ema"],
    "EMA x Fitbit": ["ema_fitbit"],
    "PROMs + Fitbit": ["proms", "fitbit"],
    "PROMs + EMA + Fitbit + EMA x Fitbit": ["proms", "ema", "fitbit", "ema_fitbit"],
}


def feature_sets(F: dict[str, pd.DataFrame], sets: dict = None) -> dict[str, pd.DataFrame]:
    """Assemble design matrices; every set also includes the confounders."""
    sets = sets or FEATURE_SETS
    return {name: pd.concat([F["confounders"]] + [F[b] for b in blocks], axis=1) for name, blocks in sets.items()}


__all__ = [
    "features", "build_features", "feature_sets", "FEATURE_SETS", "PROM_COLUMNS",
    "make_pipeline", "MODELS", "CONFOUNDERS", "CorrelationFilter", "SelectKBestWithConfounders",
    "select_model", "loo_bootstrap", "BootstrapResult", "feature_importance", "compare_feature_sets",
    "OUTCOMES", "ONE_MONTH", "TWELVE_MONTH", "binarize_outcomes",
    "make_synthetic_cohort", "SyntheticSpineCohort", "EMA_DOMAINS",
]
