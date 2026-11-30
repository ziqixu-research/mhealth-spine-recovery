import numpy as np
import pandas as pd
import pytest

from mhealth_spine import (CONFOUNDERS, OUTCOMES, CorrelationFilter, SelectKBestWithConfounders,
                           binarize_outcomes, build_features, feature_importance, feature_sets,
                           loo_bootstrap, make_pipeline, make_synthetic_cohort, select_model)
from mhealth_spine import features as fx


def test_outcome_thresholds_match_papers():
    s = pd.Series([-6.0, -5.9, np.nan])
    assert OUTCOMES["pinter_1m"].binarize(s).tolist()[:2] == [1.0, 0.0]
    assert np.isnan(OUTCOMES["pinter_1m"].binarize(s).iloc[2])
    assert OUTCOMES["qor15_1m"].binarize(pd.Series([122, 121])).tolist() == [1.0, 0.0]
    assert OUTCOMES["physfun_12m"].binarize(pd.Series([6.8, 6.7])).tolist() == [1.0, 0.0]
    assert OUTCOMES["odi_12m"].threshold == -18.8
    assert OUTCOMES["pinter_12m"].threshold == -11.3


def test_correlation_filter_keeps_confounders():
    rng = np.random.default_rng(0)
    a = rng.normal(size=50)
    X = pd.DataFrame({"a": a, "a_copy": a + 1e-3 * rng.normal(size=50), "age": a, "b": rng.normal(size=50)})
    cf = CorrelationFilter(0.9, keep=("age",)).fit(X)
    assert "a_copy" not in cf.columns_ and "age" in cf.columns_ and "b" in cf.columns_


def test_selector_respects_p_value_and_confounders():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    X = pd.DataFrame(rng.normal(size=(200, 10)), columns=[f"noise{i}" for i in range(10)])
    X["signal"] = y + rng.normal(0, 0.3, 200)
    X["age"] = rng.normal(size=200)
    sel = SelectKBestWithConfounders(k=3, p_threshold=0.2).fit(X, y)
    assert sel.columns_[0] == "age" and "signal" in sel.columns_
    assert len(sel.selected_) <= 3


def test_ema_features_dynamics():
    t = pd.date_range("2022-01-01 08:00", periods=40, freq="3h")
    pain = np.sin(np.arange(40)) * 10 + 50
    comp = pd.DataFrame({"patient_id": "a", "timestamp": t, "pain": pain, "mood": pain + 1})
    f = fx.ema_features(comp, ["pain", "mood"])
    assert f.loc["a", "ema_mood_pain_contemporaneous"] == pytest.approx(1.0)   # pairs named alphabetically
    assert f.loc["a", "ema_pain_predicts_mood"] == pytest.approx(f.loc["a", "ema_pain_autoregression"])
    assert f.loc["a", "ema_pain_mean"] == pytest.approx(pain.mean())


@pytest.fixture(scope="module")
def data():
    c = make_synthetic_cohort(n_patients=60, random_state=1)
    F = build_features(c)
    return feature_sets(F), binarize_outcomes(c.outcomes)


def test_build_features_and_sets(data):
    S, Y = data
    assert set(Y.columns) == set(OUTCOMES)
    for X in S.values():
        assert all(c in X.columns for c in CONFOUNDERS)
        assert len(X) == len(Y)


def test_pipeline_selection_and_bootstrap(data):
    S, Y = data
    X, y = S["PROMs + EMA + Fitbit + EMA x Fitbit"], Y["pinter_1m"]
    sel = select_model(X, y, models=["ridge", "knn"], ks=[5, 10], n_jobs=1)
    assert len(sel) == 4 and sel["auroc"].is_monotonic_decreasing
    pipe = make_pipeline("ridge", 5)
    res = loo_bootstrap(pipe, X, y, B=3, n_jobs=1)
    assert 0 <= res.auroc <= 1 and len(res.auroc_values) == 3
    m = y.notna()
    imp = feature_importance(pipe.fit(X[m], y[m].astype(int)), X, y)
    assert set(CONFOUNDERS) <= set(imp.index)
