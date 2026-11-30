"""Model selection, leave-one-out bootstrap evaluation and interpretation."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .modeling import MODELS, make_pipeline

__all__ = ["select_model", "loo_bootstrap", "BootstrapResult", "feature_importance", "compare_feature_sets"]


def _drop_missing(X: pd.DataFrame, y: pd.Series):
    m = y.notna()
    return X.loc[m], y.loc[m].astype(int)


def select_model(X: pd.DataFrame, y: pd.Series, models: Iterable[str] = tuple(MODELS),
                 ks: Iterable[int] = (5, 10, 15, 20, 25), n_splits: int = 5, n_repeats: int = 2,
                 random_state: int = 0, n_jobs: int = -1) -> pd.DataFrame:
    """Grid-search classifier and number of selected features ``k`` by cross-validated AUROC.

    Every candidate is a full :func:`~mhealth_spine.modeling.make_pipeline`, so
    feature selection is refit inside each training fold.  Returns all candidates
    sorted by AUROC (best first).
    """
    X, y = _drop_missing(X, y)
    n_feat = X.shape[1]
    ks = sorted({min(k, n_feat) for k in ks})
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    splits = list(cv.split(X, y))

    def score(model, k):
        aucs = []
        for tr, te in splits:
            pipe = make_pipeline(model, k).fit(X.iloc[tr], y.iloc[tr])
            aucs.append(roc_auc_score(y.iloc[te], pipe.predict_proba(X.iloc[te])[:, 1]))
        return {"model": model, "k": k, "auroc": float(np.mean(aucs)), "auroc_sd": float(np.std(aucs))}

    rows = Parallel(n_jobs=n_jobs)(delayed(score)(m, k) for m, k in product(models, ks))
    return pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True)


@dataclass
class BootstrapResult:
    auroc: float
    auroc_sd: float
    auprc: float
    auprc_sd: float
    auroc_values: np.ndarray = field(repr=False)
    auprc_values: np.ndarray = field(repr=False)
    roc_inputs: list = field(repr=False, default_factory=list)   # (y_true, y_score) per replicate


def _one_bootstrap(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, seed: int, size_factor: int):
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.choice(n, size=size_factor * n, replace=True)
    y_true, y_score = [], []
    for i in np.unique(idx):
        train = idx[idx != i]
        if len(np.unique(y[train])) < 2:
            continue
        model = clone(pipe).fit(X.iloc[train], y[train])
        y_true.append(y[i])
        y_score.append(model.predict_proba(X.iloc[[i]])[0, 1])
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    return roc_auc_score(y_true, y_score), average_precision_score(y_true, y_score), (y_true, y_score)


def loo_bootstrap(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, B: int = 1000, size_factor: int = 2,
                  random_state: int = 0, n_jobs: int = -1) -> BootstrapResult:
    """Leave-one-out bootstrap (Efron, 1983; Efron & Tibshirani, 1997) as in the papers.

    For each of ``B`` replicates, draw ``size_factor * n`` patients with replacement;
    every distinct patient in the draw is predicted by a model trained on all draws
    *except* that patient.  AUROC and AUPRC are computed per replicate and summarised
    as mean +- SD.  The papers used ``B = 1000`` (slow); use fewer for exploration.
    """
    X, y = _drop_missing(X, y)
    yv = y.to_numpy()
    out = Parallel(n_jobs=n_jobs)(
        delayed(_one_bootstrap)(pipe, X, yv, random_state + b, size_factor) for b in range(B))
    roc = np.array([o[0] for o in out])
    prc = np.array([o[1] for o in out])
    return BootstrapResult(roc.mean(), roc.std(), prc.mean(), prc.std(), roc, prc, [o[2] for o in out])


def feature_importance(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, n_repeats: int = 20,
                       random_state: int = 0) -> pd.Series:
    """Influential features of a pipeline fitted on ``X, y``.

    Linear models: coefficients on min-max scaled features (sign = direction).
    Other models: permutation importance (mean drop in AUROC) on the selected features.
    """
    X, y = _drop_missing(X, y)
    clf = pipe.named_steps["clf"]
    Z = pipe[:-1].transform(X)
    if hasattr(clf, "coef_"):
        return pd.Series(clf.coef_.ravel(), index=Z.columns).sort_values(key=np.abs, ascending=False)
    r = permutation_importance(clf, Z, y, scoring="roc_auc", n_repeats=n_repeats, random_state=random_state)
    return pd.Series(r.importances_mean, index=Z.columns).sort_values(ascending=False)


def compare_feature_sets(feature_sets: Mapping[str, pd.DataFrame], y: pd.Series, B: int = 50,
                         models: Sequence[str] = tuple(MODELS), ks=(5, 10, 15, 20, 25),
                         n_jobs: int = -1) -> tuple[pd.DataFrame, dict]:
    """For every feature set: pick the best model and ``k``, then evaluate it with the
    leave-one-out bootstrap.  Returns a summary table and the bootstrap results."""
    rows, results = [], {}
    for name, X in feature_sets.items():
        best = select_model(X, y, models, ks, n_jobs=n_jobs).iloc[0]
        res = loo_bootstrap(make_pipeline(best["model"], int(best["k"])), X, y, B=B, n_jobs=n_jobs)
        results[name] = res
        rows.append({"feature set": name, "model": best["model"], "k": int(best["k"]),
                     "AUROC": res.auroc, "AUROC SD": res.auroc_sd,
                     "AUPRC": res.auprc, "AUPRC SD": res.auprc_sd})
    return pd.DataFrame(rows).set_index("feature set"), results
