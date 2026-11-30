"""Binary recovery outcomes used in the two papers.

Continuous patient-reported change scores are dichotomised at clinically
meaningful thresholds:

1-month outcomes (Greenberg, Frumkin, Xu et al., Neurosurgery 2024)
    * ``pinter_1m``  - PROMIS pain interference decreases by >= 6 points
    * ``qor15_1m``   - Quality of Recovery-15 score >= 122 (good/excellent recovery)

12-month outcomes (Yakdan, Xu et al., Neurosurgery 2026)
    * ``pinter_12m``  - PROMIS pain interference decreases by >= 11.3 points
    * ``physfun_12m`` - PROMIS physical function increases by >= 6.8 points
    * ``back_12m``    - back-pain NRS decreases by >= 2.5 points
    * ``leg_12m``     - leg-pain NRS decreases by >= 2.5 points
    * ``odi_12m``     - Oswestry Disability Index decreases by >= 18.8 points
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["Outcome", "OUTCOMES", "ONE_MONTH", "TWELVE_MONTH", "binarize_outcomes"]


@dataclass(frozen=True)
class Outcome:
    name: str
    column: str          # continuous column in the outcomes table
    threshold: float
    direction: str       # "le": improved if value <= threshold; "ge": if value >= threshold
    horizon: str
    label: str

    def binarize(self, s: pd.Series) -> pd.Series:
        hit = s <= self.threshold if self.direction == "le" else s >= self.threshold
        return hit.astype(float).where(s.notna()).rename(self.name)


OUTCOMES = {o.name: o for o in [
    Outcome("pinter_1m", "delta_pinter_1m", -6.0, "le", "1 month", "PROMIS pain interference improved"),
    Outcome("qor15_1m", "qor15_1m", 122.0, "ge", "1 month", "QOR-15 good/excellent recovery"),
    Outcome("pinter_12m", "delta_pinter_12m", -11.3, "le", "12 months", "PROMIS pain interference improved"),
    Outcome("physfun_12m", "delta_physfun_12m", 6.8, "ge", "12 months", "PROMIS physical function improved"),
    Outcome("back_12m", "delta_back_12m", -2.5, "le", "12 months", "Back pain (NRS) improved"),
    Outcome("leg_12m", "delta_leg_12m", -2.5, "le", "12 months", "Leg pain (NRS) improved"),
    Outcome("odi_12m", "delta_odi_12m", -18.8, "le", "12 months", "Oswestry Disability Index improved"),
]}
ONE_MONTH = [k for k, o in OUTCOMES.items() if o.horizon == "1 month"]
TWELVE_MONTH = [k for k, o in OUTCOMES.items() if o.horizon == "12 months"]


def binarize_outcomes(continuous: pd.DataFrame, names=None) -> pd.DataFrame:
    """Binary outcome table (1 = clinically meaningful improvement, NaN = missing)."""
    names = names or [n for n, o in OUTCOMES.items() if o.column in continuous]
    return pd.concat([OUTCOMES[n].binarize(continuous[OUTCOMES[n].column]) for n in names], axis=1)
