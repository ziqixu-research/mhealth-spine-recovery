"""Synthetic lumbar-spine-surgery cohort with raw EMA, minute-level Fitbit data,
pre-operative questionnaires and 1- and 12-month outcomes.

The study data contain protected health information and cannot be shared.  This
generator mimics the *structure* of the cohort (about 133 patients, up to 5 EMA
prompts per day for 1-3 weeks in 4 domains, minute-level steps / heart rate /
sleep, PROMIS / NRS / ODI / PCS-13 / PHQ-9, surgical details) so that the whole
pipeline runs end to end.  **No real patient data is used.**

Outcomes are driven by a few latent patient traits.  Some are visible in
traditional questionnaires (baseline severity, mood), and some mainly through
mHealth data: *movement-evoked pain* (pain rising after activity, visible in the
EMA x Fitbit associations), *pain lability* (moment-to-moment pain variability,
visible in EMA variability) and fitness / sleep (visible in Fitbit).  So mHealth
features add information beyond questionnaires, which is the question both papers
ask.  Numbers from synthetic data do not reproduce the papers' results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = ["SyntheticSpineCohort", "make_synthetic_cohort", "EMA_DOMAINS"]

EMA_DOMAINS = {
    "pain": ["pain_now", "pain_worst", "pain_bothersome"],
    "disability": ["interfere_activity", "interfere_enjoyment", "interfere_sleep"],
    "depression": ["depressed", "hopeless", "worthless"],
    "catastrophizing": ["cant_stop_thinking", "overwhelmed", "afraid_worse"],
}

# outcome column -> (threshold, direction, target prevalence of improvement, SD of change score)
_OUTCOME_SPEC = {
    "delta_pinter_1m": (-6.0, "le", 0.48, 7.0),
    "qor15_1m": (122.0, "ge", 0.40, 18.0),
    "delta_pinter_12m": (-11.3, "le", 0.55, 9.0),
    "delta_physfun_12m": (6.8, "ge", 0.52, 8.0),
    "delta_back_12m": (-2.5, "le", 0.58, 2.6),
    "delta_leg_12m": (-2.5, "le", 0.60, 2.8),
    "delta_odi_12m": (-18.8, "le", 0.47, 16.0),
}


@dataclass
class SyntheticSpineCohort:
    clinical: pd.DataFrame     # demographics, surgery, pre-operative questionnaires (one row / patient)
    ema: pd.DataFrame          # raw prompts: patient_id, timestamp, 12 items
    minutes: pd.DataFrame      # patient_id, timestamp, steps, heart_rate, asleep, worn
    outcomes: pd.DataFrame     # continuous 1- and 12-month outcome scores (NaN = not collected)


def _z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def make_synthetic_cohort(n_patients: int = 133, random_state: int = 0) -> SyntheticSpineCohort:
    rng = np.random.default_rng(random_state)
    n = n_patients
    ids = pd.Index([f"SYN{i:03d}" for i in range(n)], name="patient_id")

    pain, mood, fit, sleep_q, lab = (rng.normal(size=n) for _ in range(5))
    mep = rng.normal(0.35, 0.3, size=n)                    # movement-evoked pain coefficient

    # ------------------------------------------------------------------ clinical
    lv = rng.choice([0, 1, 2, 3, 4, 5, 6, 8], n, p=[.07, .25, .23, .17, .12, .08, .05, .03])
    clinical = pd.DataFrame({
        "age": np.clip(61 + rng.normal(0, 12, n) - 2 * fit, 21, 85).round(),
        "levels_fused": np.select([lv == 0, lv <= 2, lv <= 5], [0, 1, 2], 3),   # 0 / 1-2 / 3-5 / >=6
        "surg_approach": rng.choice([1, 2, 3], n, p=[.08, .66, .26]),          # anterior / posterior / combined
        "surg_technique": rng.choice([1, 2, 3], n, p=[.76, .14, .10]),         # open / MIS / hybrid
        "promis_pain_interference": 68 + 3 * pain + rng.normal(0, 3, n),
        "promis_physical_function": 34 - 2 * pain + 1.5 * fit + rng.normal(0, 3, n),
        "promis_pain_intensity": 65 + 2.5 * pain + rng.normal(0, 3, n),
        "promis_anxiety": 56 + 3 * mood + rng.normal(0, 5, n),
        "nrs_back_pain": np.clip(7 + pain + rng.normal(0, 1.3, n), 0, 10).round(),
        "nrs_leg_pain": np.clip(6.5 + pain + rng.normal(0, 1.5, n), 0, 10).round(),
        "odi": np.clip(42 + 9 * pain - 3 * fit + rng.normal(0, 8, n), 0, 100).round(),
        "pcs13": np.clip(17 + 6 * pain + 3 * mood + rng.normal(0, 6, n), 0, 52).round(),
        "phq9": np.clip(6 + 3 * mood + rng.normal(0, 2.5, n), 0, 27).round(),
        "modified_frailty_index": np.clip(rng.poisson(1.0 + 0.3 * np.maximum(-fit, 0)), 0, 4),
        "elixhauser": np.round(rng.normal(1, 5, n)),
    }, index=ids)

    # ------------------------------------------------------- minute-level Fitbit
    n_days = rng.integers(7, 22, n)
    starts = pd.Timestamp("2022-03-01") + pd.to_timedelta(rng.integers(0, 600, n), "D")
    frames = []
    for i in range(n):
        T = n_days[i] * 1440
        mod, day = np.arange(T) % 1440, np.arange(T) // 1440
        wake = (mod >= 7 * 60) & (mod < 23 * 60)
        wear_h = np.where(rng.random(n_days[i]) < 0.12, rng.uniform(2, 7, n_days[i]), rng.uniform(10, 16, n_days[i]))
        worn = (wake & ((mod - 420) < wear_h[day] * 60)) | (~wake & (rng.random(n_days[i]) < 0.7)[day])
        p_act = 1 / (1 + np.exp(-(-2.2 + 0.6 * fit[i] - 0.3 * pain[i])))
        act = wake & (rng.random(T) < p_act)
        act = act | np.roll(act, 1) | np.roll(act, 2)
        steps = np.where(act, rng.poisson(max(55 + 25 * fit[i], 15), T), 0).astype(float)
        hr = 68 - 3 * fit[i] + 0.12 * steps + rng.normal(0, 3, T) - 8 * (~wake)
        p_awake = 1 / (1 + np.exp(-(-2.5 - 0.8 * sleep_q[i] + 0.4 * pain[i])))
        asleep = np.where(wake, np.nan, (rng.random(T) > p_awake).astype(float))
        frames.append(pd.DataFrame({
            "patient_id": ids[i], "timestamp": starts[i] + pd.to_timedelta(np.arange(T), "min"),
            "steps": steps, "heart_rate": np.where(worn, hr, np.nan),
            "asleep": np.where(worn, asleep, np.nan), "worn": worn.astype(int)}))
    minutes = pd.concat(frames, ignore_index=True)

    # ---------------------------------------------------------------------- EMA
    items = [it for v in EMA_DOMAINS.values() for it in v]
    rows = []
    for i in range(n):
        m = frames[i]
        cs = np.r_[0, np.cumsum(m["steps"].to_numpy() * m["worn"].to_numpy())]
        level = {"pain": 50 + 12 * pain[i], "disability": 45 + 10 * pain[i] - 5 * fit[i],
                 "depression": 25 + 12 * mood[i], "catastrophizing": 30 + 8 * pain[i] + 6 * mood[i]}
        noise = 7 + 7 / (1 + np.exp(-1.5 * lab[i]))            # pain lability
        phi, prev = rng.uniform(0.1, 0.6), 0.0
        for d in range(n_days[i]):
            for k, hour in enumerate((8, 11, 14, 17, 20)):
                if rng.random() > 0.85:
                    continue
                t = d * 1440 + hour * 60 + int(rng.integers(0, 30))
                activity = (cs[t] - cs[max(t - 30, 0)]) / 400.0
                dev = phi * prev + 10 * mep[i] * (activity - 0.5) + 1.5 * k + rng.normal(0, noise)
                prev = dev
                row = [ids[i], m["timestamp"].iloc[t]]
                for dom, its in EMA_DOMAINS.items():
                    base = level[dom] + (dev if dom == "pain" else 0.4 * dev)
                    row += list(np.clip(base + rng.normal(0, 7, len(its)), 0, 100).round())
                rows.append(row)
    ema = pd.DataFrame(rows, columns=["patient_id", "timestamp", *items])

    # ----------------------------------------------------------------- outcomes
    z = {c: _z(clinical[c]) for c in clinical}
    r_mep, r_lab = _z(mep), _z(lab)
    shared = rng.normal(0, 0.3, n)
    recovery = {                       # higher = better recovery
        "delta_pinter_1m": 0.30 * z["promis_pain_interference"] - 0.60 * r_mep - 0.45 * r_lab - 0.20 * mood + 0.20 * fit,
        "qor15_1m": -0.50 * r_mep - 0.35 * mood + 0.40 * sleep_q + 0.30 * fit - 0.10 * z["phq9"],
        "delta_pinter_12m": 0.35 * z["promis_pain_interference"] - 0.50 * r_mep - 0.40 * r_lab + 0.25 * fit,
        "delta_physfun_12m": -0.35 * z["promis_physical_function"] + 0.45 * fit - 0.40 * r_mep,
        "delta_back_12m": 0.30 * z["nrs_back_pain"] - 0.50 * r_mep - 0.25 * r_lab - 0.20 * mood,
        "delta_leg_12m": 0.35 * z["nrs_leg_pain"] - 0.45 * r_lab - 0.35 * r_mep,
        "delta_odi_12m": 0.30 * z["odi"] - 0.45 * r_mep + 0.40 * fit - 0.20 * mood,
    }
    outcomes = pd.DataFrame(index=ids)
    for col, (thr, direction, prev_, sd) in _OUTCOME_SPEC.items():
        r = _z(recovery[col] + shared + rng.normal(0, 0.5, n))
        q = norm.ppf(1 - prev_)                                # improved when r > q
        val = thr - sd * (r - q) if direction == "le" else thr + sd * (r - q)
        missing = rng.random(n) < (0.05 if col.endswith("1m") else 0.15)
        outcomes[col] = np.where(missing, np.nan, np.round(val, 1))

    return SyntheticSpineCohort(clinical=clinical, ema=ema, minutes=minutes, outcomes=outcomes)
