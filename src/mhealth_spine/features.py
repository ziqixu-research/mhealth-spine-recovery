"""mHealth feature engineering (Methods and eTable 1 of both papers).

Three families of per-patient predictors are built from raw data:

**EMA** (:func:`ema_features`) - the items of each domain (pain, disability,
depression, catastrophizing) are averaged into composite scores, then
summarised with

* distribution: mean, median, min, max, 25th/75th percentiles, skewness, kurtosis;
* variability: standard deviation and RMSSD;
* dynamics: autoregression (domain at t -> same domain at t+1), cross-lagged
  effects (domain A at t -> domain B at t+1), contemporaneous correlations,
  within-day trend (morning -> evening) and between-day trend (as surgery approaches).

**Fitbit** (:func:`fitbit_features`) - daily features from minute-level steps,
heart rate and sleep on days with at least 8 hours of wear (activity amount and
intensity normalised by wear time, sedentary/active heart rate, sleep), then the
mean, variance and slope of each daily feature across the study.

**EMA x Fitbit** (:func:`ema_fitbit_features`) - within-person associations
between EMA and the 30 minutes of wearable data around each prompt: activity,
sedentary heart rate and active heart rate *before* a prompt predicting the EMA
score (physiological -> subjective), and EMA scores predicting activity in the
30 minutes *after* (subjective -> physiological).

Note on dynamics: the papers estimate the dynamic and EMA x Fitbit associations
with multilevel Dynamic Structural Equation Modeling (DSEM) in Mplus.  This
module uses per-patient correlations on consecutive prompts as a lightweight,
pure-Python approximation; if you have DSEM estimates, use them instead.
"""

from __future__ import annotations

from itertools import permutations
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["domain_composites", "ema_features", "daily_fitbit_features", "fitbit_features",
           "ema_fitbit_features"]


# ----------------------------------------------------------------------------- helpers
def _corr(x, y, min_n: int = 5) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < min_n or x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _rmssd(v) -> float:
    d = np.diff(np.asarray(v, float))
    d = d[~np.isnan(d)]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else np.nan


def _slope(y) -> float:
    y = np.asarray(y, float)
    m = ~np.isnan(y)
    if m.sum() < 3:
        return np.nan
    return float(np.polyfit(np.arange(len(y))[m], y[m], 1)[0])


# --------------------------------------------------------------------------------- EMA
def domain_composites(ema: pd.DataFrame, domains: Mapping[str, Sequence[str]],
                      id_col: str = "patient_id", time_col: str = "timestamp") -> pd.DataFrame:
    """Average each domain's items into one composite score per prompt."""
    out = ema[[id_col, time_col]].copy()
    out[time_col] = pd.to_datetime(out[time_col])
    for name, items in domains.items():
        out[name] = ema[list(items)].mean(axis=1)
    return out.sort_values([id_col, time_col]).reset_index(drop=True)


def ema_features(comp: pd.DataFrame, domains: Sequence[str], id_col: str = "patient_id",
                 time_col: str = "timestamp") -> pd.DataFrame:
    """Statistical and dynamic EMA features, one row per patient."""
    rows = {}
    for pid, p in comp.groupby(id_col, sort=False):
        day = p[time_col].dt.normalize()
        hour = (p[time_col].dt.hour + p[time_col].dt.minute / 60).to_numpy()
        same_day = day.values[1:] == day.values[:-1]
        f = {"ema_n_prompts": len(p), "ema_n_days": day.nunique()}
        for d in domains:
            s = p[d]
            v = s.to_numpy(float)
            f.update({
                f"ema_{d}_mean": s.mean(), f"ema_{d}_median": s.median(),
                f"ema_{d}_min": s.min(), f"ema_{d}_max": s.max(),
                f"ema_{d}_p25": s.quantile(.25), f"ema_{d}_p75": s.quantile(.75),
                f"ema_{d}_skew": s.skew(), f"ema_{d}_kurtosis": s.kurt(),
                f"ema_{d}_sd": s.std(), f"ema_{d}_rmssd": _rmssd(v),
                f"ema_{d}_autoregression": _corr(v[:-1][same_day], v[1:][same_day]),
                f"ema_{d}_within_day_trend": _corr(hour, (s - s.groupby(day).transform("mean")).to_numpy()),
                f"ema_{d}_between_day_trend": _slope(s.groupby(day).mean().to_numpy()),
            })
        for a, b in permutations(domains, 2):
            va, vb = p[a].to_numpy(float), p[b].to_numpy(float)
            f[f"ema_{a}_predicts_{b}"] = _corr(va[:-1][same_day], vb[1:][same_day])
            if a < b:
                f[f"ema_{a}_{b}_contemporaneous"] = _corr(va, vb)
        rows[pid] = f
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = id_col
    return out


# ------------------------------------------------------------------------------ Fitbit
def daily_fitbit_features(minutes: pd.DataFrame, id_col: str = "patient_id",
                          time_col: str = "timestamp", min_wear_hours: float = 8.0) -> pd.DataFrame:
    """Daily features from minute-level data with columns ``steps``, ``heart_rate``,
    ``asleep`` (1/0, NaN outside the sleep period) and ``worn`` (0/1)."""
    m = minutes.loc[minutes["worn"] == 1].copy()
    m[time_col] = pd.to_datetime(m[time_col])
    m["day"] = m[time_col].dt.normalize()
    key = [m[id_col], m["day"]]
    g = m.groupby(key)
    hours = g.size() / 60.0
    steps, hr = m["steps"], m["heart_rate"]
    sed = steps == 0
    daily = pd.DataFrame({
        "wear_hours": hours,
        "steps_per_hour": g["steps"].sum() / hours,
        "max_steps_per_min": g["steps"].max(),
        "sedentary_fraction": sed.groupby(key).mean(),
        **{f"active{t}_min_per_hour": (steps >= t).groupby(key).sum() / hours for t in (40, 60, 80, 100)},
        "hr_sedentary": hr.where(sed).groupby(key).mean(),
        "hr_active": hr.where(steps >= 40).groupby(key).mean(),
        "hr_sd": g["heart_rate"].std(),
        "hr_skew": g["heart_rate"].skew(),
    })
    sl = m.dropna(subset=["asleep"])
    if len(sl):
        sk = [sl[id_col], sl["day"]]
        a = sl["asleep"].to_numpy()
        onset = pd.Series(np.r_[False, (a[1:] == 0) & (a[:-1] == 1)], index=sl.index)
        daily = daily.join(pd.DataFrame({
            "minutes_asleep": sl["asleep"].groupby(sk).sum(),
            "minutes_awake": (sl["asleep"] == 0).groupby(sk).sum(),
            "awake_counts": onset.groupby(sk).sum(),
        }))
    return daily[daily["wear_hours"] >= min_wear_hours].reset_index()


def fitbit_features(minutes: pd.DataFrame, id_col: str = "patient_id", **kw) -> pd.DataFrame:
    """Mean, variance and slope across days of every daily Fitbit feature."""
    daily = daily_fitbit_features(minutes, id_col=id_col, **kw)
    cols = [c for c in daily.columns if c not in (id_col, "day", "wear_hours")]
    rows = {}
    for pid, d in daily.sort_values("day").groupby(id_col):
        f = {"fitbit_valid_days": len(d)}
        for c in cols:
            f[f"fitbit_{c}_mean"] = d[c].mean()
            f[f"fitbit_{c}_var"] = d[c].var()
            f[f"fitbit_{c}_slope"] = _slope(d[c].to_numpy())
        rows[pid] = f
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = id_col
    return out


# ------------------------------------------------------------------------ EMA x Fitbit
def _windows(comp, minutes, window, id_col, time_col):
    m = minutes[minutes["worn"] == 1]
    out = {k: np.full(len(comp), np.nan) for k in
           ("steps_before", "steps_after", "hr_sed_before", "hr_act_before")}
    for pid, idx in comp.groupby(id_col).groups.items():
        mp = m[m[id_col] == pid]
        if mp.empty:
            continue
        t = pd.to_datetime(mp[time_col]).to_numpy("datetime64[m]").astype(np.int64)
        steps = mp["steps"].to_numpy(float)
        hr = mp["heart_rate"].to_numpy(float)
        cs = np.r_[0.0, np.cumsum(steps)]
        for i in idx:
            ts = np.datetime64(comp.at[i, time_col], "m").astype(np.int64)
            lo, mid, hi = np.searchsorted(t, [ts - window, ts, ts + window + 1])
            if mid - lo >= window // 2:
                out["steps_before"][i] = cs[mid] - cs[lo]
                seg_s, seg_h = steps[lo:mid], hr[lo:mid]
                sed, act = seg_h[seg_s == 0], seg_h[seg_s >= 40]
                out["hr_sed_before"][i] = np.nanmean(sed) if np.isfinite(sed).any() else np.nan
                out["hr_act_before"][i] = np.nanmean(act) if np.isfinite(act).any() else np.nan
            if hi - mid >= window // 2:
                out["steps_after"][i] = cs[hi] - cs[mid]
    return out


def ema_fitbit_features(comp: pd.DataFrame, minutes: pd.DataFrame, domains: Sequence[str],
                        window_min: int = 30, id_col: str = "patient_id",
                        time_col: str = "timestamp") -> pd.DataFrame:
    """Within-person EMA x Fitbit associations around each prompt."""
    comp = comp.reset_index(drop=True)
    w = pd.DataFrame(_windows(comp, minutes, window_min, id_col, time_col))
    w[id_col] = comp[id_col].values
    rows = {}
    for pid, idx in comp.groupby(id_col).groups.items():
        p, q = comp.loc[idx], w.loc[idx]
        f = {}
        for d in domains:
            v = p[d].to_numpy(float)
            f[f"activity_predicts_{d}"] = _corr(q["steps_before"], v)
            f[f"sedentary_hr_predicts_{d}"] = _corr(q["hr_sed_before"], v)
            f[f"active_hr_predicts_{d}"] = _corr(q["hr_act_before"], v)
            f[f"{d}_predicts_activity"] = _corr(v, q["steps_after"])
        rows[pid] = f
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = id_col
    return out
