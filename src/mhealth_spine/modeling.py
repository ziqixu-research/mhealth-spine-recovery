"""Prediction pipeline (Analysis section of both papers), built from scikit-learn parts.

For each outcome and feature set:

1. impute missing features with K-nearest neighbours (k = 3);
2. drop one feature of every pair with Pearson |r| > 0.9;
3. univariate selection: keep features with ANOVA F-test p < 0.20, then the top
   ``k`` by F-score (``k`` grid-searched over 5-25), always retaining the
   confounders age, number of levels fused, surgical approach and technique;
4. min-max scale;
5. fit a shallow classifier (logistic / ridge / lasso regression, SVM, gradient
   boosted trees, random forest or KNN; hyperparameters as in the original code).

All steps live in one :class:`sklearn.pipeline.Pipeline`, so cross-validation
refits imputation, filtering and selection on every training set.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

__all__ = ["CONFOUNDERS", "MODELS", "CorrelationFilter", "SelectKBestWithConfounders",
           "make_model", "make_pipeline"]

CONFOUNDERS = ("age", "levels_fused", "surg_approach", "surg_technique")

# Shallow models with the hyperparameters used in the original analysis code.
MODELS = {
    "logistic": lambda: LogisticRegression(max_iter=5000),
    "ridge": lambda: LogisticRegression(penalty="l2", C=1.5, max_iter=5000),
    "lasso": lambda: LogisticRegression(penalty="l1", solver="liblinear", C=1.0),
    "svm": lambda: SVC(C=0.5, probability=True, random_state=0),
    "gbt": lambda: GradientBoostingClassifier(max_depth=1, random_state=0),
    "rf": lambda: RandomForestClassifier(max_depth=1, random_state=0),
    "knn": lambda: KNeighborsClassifier(n_neighbors=3),
}


def make_model(name: str):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name]()


class CorrelationFilter(TransformerMixin, BaseEstimator):
    """Drop the later feature of every pair with |Pearson r| > ``threshold``.
    Columns listed in ``keep`` are never dropped."""

    def __init__(self, threshold: float = 0.9, keep: Sequence[str] = ()):
        self.threshold = threshold
        self.keep = keep

    def fit(self, X: pd.DataFrame, y=None):
        corr = X.corr().abs().fillna(0).to_numpy()
        cols = list(X.columns)
        drop = set()
        for j in range(len(cols)):
            if cols[j] in self.keep or cols[j] in drop:
                continue
            for i in range(j):
                if cols[i] not in drop and corr[i, j] > self.threshold:
                    drop.add(cols[j])
                    break
        self.columns_ = [c for c in cols if c not in drop]
        return self

    def transform(self, X: pd.DataFrame):
        return X[self.columns_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


class SelectKBestWithConfounders(TransformerMixin, BaseEstimator):
    """ANOVA F-test selection: keep features with p < ``p_threshold``, then the
    ``k`` highest-scoring ones, plus every confounder that is present."""

    def __init__(self, k: int = 15, p_threshold: float = 0.2, confounders: Sequence[str] = CONFOUNDERS):
        self.k = k
        self.p_threshold = p_threshold
        self.confounders = confounders

    def fit(self, X: pd.DataFrame, y):
        conf = [c for c in X.columns if c in self.confounders]
        cand = [c for c in X.columns if c not in conf]
        F, p = f_classif(X[cand].to_numpy(), y)
        scores = pd.DataFrame({"F": np.nan_to_num(F), "p": np.nan_to_num(p, nan=1.0)}, index=cand)
        passed = scores[scores["p"] < self.p_threshold].sort_values("F", ascending=False)
        if passed.empty:                      # keep at least the single best feature
            passed = scores.sort_values("F", ascending=False).head(1)
        self.scores_ = scores
        self.selected_ = passed.index[: self.k].tolist()
        self.columns_ = conf + self.selected_
        return self

    def transform(self, X: pd.DataFrame):
        return X[self.columns_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


def make_pipeline(model: str = "ridge", k: int = 15, p_threshold: float = 0.2,
                  corr_threshold: float = 0.9, confounders: Sequence[str] = CONFOUNDERS) -> Pipeline:
    """KNN impute -> correlation filter -> SelectKBest (+confounders) -> MinMax -> classifier."""
    pipe = Pipeline([
        ("impute", KNNImputer(n_neighbors=3, keep_empty_features=True)),
        ("decorrelate", CorrelationFilter(corr_threshold, keep=tuple(confounders))),
        ("select", SelectKBestWithConfounders(k, p_threshold, tuple(confounders))),
        ("scale", MinMaxScaler()),
        ("clf", make_model(model)),
    ])
    return pipe.set_output(transform="pandas")
