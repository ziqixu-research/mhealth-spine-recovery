# Pre-operative mHealth Prediction of Lumbar Spine Surgery Recovery

[![Neurosurgery 2024](https://img.shields.io/badge/Neurosurgery-2024%20(1--month)-blue)](https://doi.org/10.1227/neu.0000000000002911)
[![Neurosurgery 2026](https://img.shields.io/badge/Neurosurgery-2026%20(12--month)-blue)](https://doi.org/10.1227/neu.0000000000004195)
[![Tests](https://github.com/ziqixu-research/mhealth-spine-recovery/actions/workflows/tests.yml/badge.svg)](https://github.com/ziqixu-research/mhealth-spine-recovery/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data: 100% synthetic](https://img.shields.io/badge/data-100%25%20synthetic-orange)](#synthetic-data-only)

<a id="synthetic-data-only"></a>

> [!IMPORTANT]
> **All data in this repository are synthetic. No patient data are included.**
> Every data set used by the code, tests and notebooks is generated at run time by `make_synthetic_cohort()` in
> [`mhealth_spine.synthetic`](src/mhealth_spine/synthetic.py); synthetic patient IDs start with `SYN`.
> The generator's settings come from aggregate statistics reported in the published paper (e.g. cohort size,
> outcome prevalence) or were chosen for illustration; no patient-level records from the study cohort were used.
> Results computed on these data illustrate the method and **do not reproduce the paper's findings**.

Code for two companion studies that use the **same pre-operative mobile health (mHealth) data and modelling pipeline** to predict recovery after lumbar spine surgery. They differ only in when outcomes are measured:

| | Paper | Outcomes (binary, clinically meaningful improvement) |
|---|---|---|
| **1 month** | Greenberg JK\*, Frumkin M\*, **Xu Z\***, et al. *Preoperative Mobile Health Data Improve Predictions of Recovery From Lumbar Spine Surgery.* **Neurosurgery 2024**. [doi:10.1227/neu.0000000000002911](https://doi.org/10.1227/neu.0000000000002911) | PROMIS pain interference (↓ ≥ 6); QOR-15 good/excellent recovery (≥ 122) |
| **12 months** | Yakdan S\*, **Xu Z\***, et al. *Real-Time Symptom and Wearable Monitoring May Improve Prediction of Postoperative Recovery in Lumbar Spine Surgery Beyond Standard Measures.* **Neurosurgery 2026**. [doi:10.1227/neu.0000000000004195](https://doi.org/10.1227/neu.0000000000004195) | PROMIS pain interference (↓ ≥ 11.3); PROMIS physical function (↑ ≥ 6.8); back pain NRS (↓ ≥ 2.5); leg pain NRS (↓ ≥ 2.5); Oswestry Disability Index (↓ ≥ 18.8) |

<sub>\* equal contribution</sub>

Before surgery, patients completed up to five smartphone surveys a day (**EMA**: pain, disability, depression, catastrophizing) and wore a **Fitbit** for 1–3 weeks. In the 1-month study, adding these mHealth data to traditional questionnaires raised discrimination for pain interference from **AUROC 0.61 to 0.82** and for QOR-15 from **0.54 to 0.70**. The 12-month study asks whether the same signals predict longer-term recovery beyond standard measures.

```mermaid
flowchart LR
    P[Traditional PROMs<br/>PROMIS, NRS, ODI, PCS-13, PHQ-9] --> M
    E[EMA up to 5x/day] --> FE1[distribution, variability,<br/>autoregression, cross-lagged,<br/>within/between-day trends] --> M
    W[Fitbit minute data] --> FE2[daily activity, HR, sleep<br/>→ mean / variance / slope] --> M
    E & W --> FE3[EMA × Fitbit<br/>30-min associations] --> M
    M[KNN impute → |r|>0.9 filter →<br/>SelectKBest p&lt;0.2 + confounders →<br/>MinMax → shallow sklearn model] --> O[1-month & 12-month<br/>recovery]
```

## Installation

```bash
git clone https://github.com/ziqixu-research/mhealth-spine-recovery.git
cd mhealth-spine-recovery
pip install -e ".[examples]"
```

Pure Python: NumPy, pandas, SciPy and **scikit-learn**. No GPU needed.

## Quick start

```python
from mhealth_spine import (binarize_outcomes, build_features, feature_sets, make_pipeline,
                           make_synthetic_cohort, select_model, loo_bootstrap)

cohort = make_synthetic_cohort()                   # raw EMA + minute-level Fitbit + questionnaires
F = build_features(cohort)                         # {"confounders", "proms", "ema", "fitbit", "ema_fitbit"}
X = feature_sets(F)["PROMs + EMA + Fitbit + EMA x Fitbit"]
Y = binarize_outcomes(cohort.outcomes)             # pinter_1m, qor15_1m, pinter_12m, ..., odi_12m

best = select_model(X, Y["pinter_1m"]).iloc[0]     # model and k chosen by repeated stratified CV
res = loo_bootstrap(make_pipeline(best.model, int(best.k)), X, Y["pinter_1m"], B=100)
print(f"AUROC {res.auroc:.2f} ± {res.auroc_sd:.2f}")
```

`make_pipeline` returns a standard `sklearn.pipeline.Pipeline`, so it works with `cross_val_predict`, `GridSearchCV`, `permutation_importance` and the rest of scikit-learn. Imputation, filtering and feature selection are refit on every training set.

## Examples

| Notebook | What it shows |
|---|---|
| [`01_quickstart.ipynb`](examples/01_quickstart.ipynb) | Raw data → features → outcomes → one pipeline under leave-one-out → influential features |
| [`02_one_month_neurosurgery2024.ipynb`](examples/02_one_month_neurosurgery2024.ipynb) | 1-month pain interference and QOR-15: AUROC/AUPRC by data source (PROMs, Fitbit, EMA, combined), ROC curves, influential features |
| [`03_twelve_month_neurosurgery2026.ipynb`](examples/03_twelve_month_neurosurgery2026.ipynb) | The same analysis for the five 12-month outcomes |

<p align="center"><img src="docs/one_month_auroc.png" width="640" alt="AUROC by data source for 1-month outcomes"></p>
<p align="center"><sub>AUROC (leave-one-out bootstrap) by data source for the 1-month outcomes on synthetic data.</sub></p>

## Method details

| Step | Implementation |
|---|---|
| EMA features | `features.ema_features`: mean, median, min, max, percentiles, skewness, kurtosis, SD, RMSSD; autoregression, cross-lagged and contemporaneous associations; within- and between-day trends |
| Fitbit features | `features.fitbit_features`: days with ≥ 8 h wear; steps/hour, max cadence, sedentary fraction, minutes ≥ 40/60/80/100 steps/min, sedentary and active HR, HR variability, sleep minutes / awake minutes / awake counts; mean, variance and slope across days |
| EMA × Fitbit | `features.ema_fitbit_features`: activity, sedentary HR and active HR in the 30 min before a prompt predicting EMA scores; EMA predicting activity in the 30 min after |
| Imputation | `KNNImputer(n_neighbors=3)` |
| Feature selection | drop \|r\| > 0.9; ANOVA F-test, keep p < 0.20 then top *k* ∈ {5, 10, 15, 20, 25}; confounders (age, levels fused, surgical approach and technique) always kept |
| Models | logistic, ridge (L2, C = 1.5) and lasso (L1) logistic regression, SVM, gradient-boosted trees (depth 1), random forest (depth 1), KNN (k = 3) |
| Evaluation | leave-one-out bootstrap (Efron & Tibshirani, 1997): 2n draws with replacement, each distinct patient predicted by a model trained without them; AUROC and AUPRC mean ± SD over *B* replicates (*B* = 1000 in the papers) |
| Interpretation | coefficients for linear models, permutation importance otherwise (the papers used SHAP) |

**Notes.** The papers estimated symptom dynamics and EMA × Fitbit associations with multilevel **DSEM** in Mplus. This package uses per-patient correlations on consecutive prompts as a pure-Python approximation; if you have DSEM estimates, add them as columns. XGBoost, which was also tested in the papers, is omitted to keep the package scikit-learn only.

## Data availability

The study data contain protected health information and **cannot be shared publicly**; the papers note that they are available to qualified investigators under a data use agreement. All examples use a synthetic cohort (`mhealth_spine.synthetic`) that mirrors the study's structure: 133 patients, EMA schedule, minute-level Fitbit data, questionnaires, and 1- and 12-month outcomes. Results on synthetic data illustrate the pipeline and **do not reproduce the numbers in the papers**.

## Repository layout

```
src/mhealth_spine/
  features.py     EMA, Fitbit and EMA x Fitbit feature engineering from raw data
  outcomes.py     1- and 12-month outcome definitions and MCID thresholds
  modeling.py     sklearn Pipeline: KNN impute, correlation filter, SelectKBest + confounders, models
  evaluation.py   model/k selection, leave-one-out bootstrap, feature importance
  synthetic.py    synthetic cohort with raw EMA, minute-level Fitbit data and outcomes
examples/         Jupyter notebooks (quickstart, 1-month, 12-month)
tests/            unit tests (pytest)
```

## Citation

If you use this code, please cite the paper(s) for the outcome horizon you use:

```bibtex
@article{greenberg2024preoperative,
  title   = {Preoperative Mobile Health Data Improve Predictions of Recovery From Lumbar Spine Surgery},
  author  = {Greenberg, Jacob K. and Frumkin, Madelyn and Xu, Ziqi and Zhang, Jingwen and Javeed, Saad and
             Zhang, Justin K. and Benedict, Braeden and Botterbush, Kathleen and Yakdan, Salim and
             Molina, Camilo A. and Pennicooke, Brenton H. and Hafez, Daniel and Ogunlade, John I. and
             Pallotta, Nicholas and Gupta, Munish C. and Buchowski, Jacob M. and Neuman, Brian and
             Steinmetz, Michael and Ghogawala, Zoher and Kelly, Michael P. and Goodin, Burel R. and
             Piccirillo, Jay F. and Rodebaugh, Thomas L. and Lu, Chenyang and Ray, Wilson Z.},
  journal = {Neurosurgery},
  volume  = {95},
  number  = {3},
  pages   = {617--626},
  year    = {2024},
  doi     = {10.1227/neu.0000000000002911},
  note    = {Greenberg, Frumkin and Xu contributed equally}
}

@article{yakdan2026realtime,
  title   = {Real-Time Symptom and Wearable Monitoring May Improve Prediction of Postoperative Recovery
             in Lumbar Spine Surgery Beyond Standard Measures},
  author  = {Yakdan, Salim and Xu, Ziqi and Zhang, Jingwen and Arkam, Faraz and Rodebaugh, Thomas L. and
             Goodin, Burel R. and Neuman, Brian J. and Steinmetz, Michael P. and Kelly, Michael P. and
             Bess, Shay and Yoon, Jang and Ray, Wilson Z. and Lu, Chenyang and Frumkin, Madelyn R. and
             Greenberg, Jacob K.},
  journal = {Neurosurgery},
  year    = {2026},
  doi     = {10.1227/neu.0000000000004195},
  note    = {Yakdan and Xu contributed equally}
}
```

Methods and software this work builds on:

```bibtex
@article{pedregosa2011scikit,
  title   = {Scikit-learn: Machine Learning in {P}ython},
  author  = {Pedregosa, F. and Varoquaux, G. and Gramfort, A. and Michel, V. and Thirion, B. and
             Grisel, O. and Blondel, M. and Prettenhofer, P. and Weiss, R. and Dubourg, V. and
             Vanderplas, J. and Passos, A. and Cournapeau, D. and Brucher, M. and Perrot, M. and Duchesnay, E.},
  journal = {Journal of Machine Learning Research},
  volume  = {12},
  pages   = {2825--2830},
  year    = {2011}
}

@article{efron1997improvements,
  title   = {Improvements on Cross-Validation: The .632+ Bootstrap Method},
  author  = {Efron, Bradley and Tibshirani, Robert},
  journal = {Journal of the American Statistical Association},
  volume  = {92},
  number  = {438},
  pages   = {548--560},
  year    = {1997}
}

@article{asparouhov2018dynamic,
  title   = {Dynamic Structural Equation Models},
  author  = {Asparouhov, Tihomir and Hamaker, Ellen L. and Muth{\'e}n, Bengt},
  journal = {Structural Equation Modeling: A Multidisciplinary Journal},
  volume  = {25},
  number  = {3},
  pages   = {359--388},
  year    = {2018}
}

@article{zhang2022predicting,
  title   = {Predicting Post-Operative Complications with Wearables: A Case Study with Patients Undergoing Pancreatic Surgery},
  author  = {Zhang, Jingwen and Li, Dingwen and Dai, Ruixuan and Cos, Heidy and Williams, Gregory A. and
             Raper, Lacey and Hammill, Chet W. and Lu, Chenyang},
  journal = {Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies},
  volume  = {6},
  number  = {2},
  year    = {2022}
}
```

## Related code

* [m3tl-spine-surgery](https://github.com/ziqixu-research/m3tl-spine-surgery): multi-task deep learning on the same kind of data for continuous outcomes (IMWUT 2024).

Developed at the [AI for Health Institute](https://aihealth.wustl.edu/), Washington University in St. Louis, with the Department of Neurological Surgery.
