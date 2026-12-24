# 🔍 FairLens

> A reproducible replication and analysis of a three-stage bias-mitigation framework for machine-learning models.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react)](https://react.dev)
[![AIF360](https://img.shields.io/badge/AIF360-0.6-6f42c1)](https://aif360.res.ibm.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

FairLens is a faithful, reproducible re-implementation of the bias-mitigation
framework of **Loganathan et al. (2025)** — **Reweighing → Adversarial Debiasing
(ADB) → Calibrated Equalised Odds (CEO)** — built on IBM's **AIF360** toolkit and
evaluated across four models (Random Forest, XGBoost, LightGBM, TabNet) and
multiple real-world datasets. It provides both an interactive dashboard and a
multi-seed research pipeline, and it reports several methodological
findings not surfaced in the original study.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Findings](#key-findings)
- [Results Summary](#results-summary)
- [Evaluation Protocol](#evaluation-protocol)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage — Dashboard](#usage--dashboard)
- [Datasets](#datasets)
- [Pipeline](#pipeline)
- [Tech Stack](#tech-stack)
- [Documentation](#documentation)
- [Authors and Citation](#authors-and-citation)
- [Corrections](#corrections)

---

## Overview

Algorithmic bias in ML systems causes real harm — from credit systems that
disadvantage certain groups to recidivism tools that over-flag minority
defendants. FairLens:

- **Detects** bias using four standard fairness metrics — Statistical Parity
  Difference (SPD), Disparate Impact (DI), Average Odds Difference (AOD),
  Equal-Opportunity Difference (EOD).
- **Mitigates** bias with the paper's three-stage pipeline (pre- / in- /
  post-processing).
- **Reports honestly** — under a seeded, multi-seed protocol with a separate
  validation set, including the cases where the framework does not work.

This is a **replication study**: we reproduce the framework faithfully and report
what we observe. Where our results differ from the original, we describe the
difference without asserting error in a work whose code we cannot inspect.

---

## Key Findings

1. **High accuracy ≠ fairness.** All four models reach ~85–87% accuracy at
   baseline on Adult, yet fail the SPD and DI thresholds (DI ≈ 0.55). They do
   pass the AOD and EOD thresholds.
2. **Low feature importance does not mean low disparity.** The feature importance
   of `race` is ~1%, yet the models show a large disparity. We did not test how
   the disparity arises, so this does not prove that proxy features cause it.
3. **SMOTE did not improve fairness on Adult** (one seed). Standard, Borderline
   and ADASYN oversampling widened the gap, apart from one _degenerate_ model
   that only _looked_ fair. The K-Means results are identical to Standard SMOTE,
   consistent with a silent fallback in the code, so K-Means was not really
   tested. Results on the other datasets were mixed.
4. **The full pipeline moves average outcome parity closer, but unstably.** On
   Adult, mean SPD goes from −0.093 (RF baseline) to **−0.035 ± 0.038** and mean
   DI from 0.565 to **0.796 ± 0.223** at ~84% accuracy.
5. **ADB is model-agnostic.** AIF360's Adversarial Debiasing is a standalone
   classifier that ignores the base model, so its results are **identical across
   all four models**, as are the CEO results built on them. (On German Credit the
   guard keeps each model's own Reweighing result instead.) Apparent per-model
   differences in an early run came from leaving ADB unseeded.
6. **ADB is highly unstable** — on Adult, DI at the ADB stage has a standard
   deviation of ≈ 0.24 over five seeds (≈ 0.22 after CEO), against ≈ 0.03 for
   Reweighing. Each seed changes both the data split and the training seed.
7. **We could not reproduce the reported ~96% accuracy**; under our protocol we
   obtain **~84%**. The original code is not available and the cause of the
   difference is unknown.
8. **A "do-no-harm" guard is required** for small datasets (e.g. German Credit),
   where post-processing otherwise collapses the model.
9. **On images, the adapted methods did not achieve fairness** (preliminary,
   single runs). DI moved closer to parity (0.67 → 0.73) while SPD moved further
   away (−0.04 → −0.08) and accuracy fell by 11 points. The Reweighing step had
   no effect because of a defect. See
   [Image-domain extension](#image-domain-extension-fitzpatrick17k).

---

## Results Summary

### Adult Census — full pipeline (5-seed mean ± std)

| Stage                       | Accuracy         | SPD               | DI               | AOD              | EOD              |
| --------------------------- | ---------------- | ----------------- | ---------------- | ---------------- | ---------------- |
| Baseline (RF)               | 0.857            | −0.093            | 0.565            | −0.041           | −0.049           |
| + Reweighing (RF)           | 0.856            | −0.089            | 0.582            | −0.034           | −0.037           |
| + ADB _(shared)_            | 0.851 ±0.002     | −0.063 ±0.051     | 0.700 ±0.244     | 0.000 ±0.088     | 0.014 ±0.144     |
| **+ CEO _(shared, final)_** | **0.839 ±0.010** | **−0.035 ±0.038** | **0.796 ±0.223** | **0.046 ±0.067** | **0.096 ±0.109** |

> _"shared"_ = the ADB and CEO stages are model-agnostic and therefore identical
> for RF, XGBoost, LightGBM and TabNet. Only the Baseline and Reweighing stages
> are model-specific.

After mitigation, mean SPD, AOD and EOD fall within their fair thresholds and
mean DI (0.796) is just below 0.80, at a ~2–3 point accuracy cost. The spread is
large, so a single seed can look fair or unfair. See
[RESULTS_AND_DISCUSSION.md](RESULTS_AND_DISCUSSION.md) for the full analysis.

---

## Evaluation Protocol

FairLens evaluates under a stricter protocol than a single train/test run:

- **Separate data splits** — a stratified 60/10/30 train/validation/test split
  for each seed; scaling, Reweighing, SMOTE and the models are fit on training
  data only; CEO's cost constraint is selected on **validation** and applied to
  **test**. Limitation: missing-value imputation and label encoding are fitted on
  the full dataset before the split, so preprocessing is not fully isolated.
- **Reproducibility** — the split, models, SMOTE, ADB (TensorFlow) and CEO are
  all seeded.
- **Variance reporting** — tabular pipeline metrics are reported as **mean ± std
  over 5 seeds**. The SMOTE study uses the first seed only, and the image
  extension is a single run.
- **Do-no-harm guard** — post-processing is skipped (Reweighing retained) when a
  validation group is too small (< 50) or CEO produces a degenerate model.
- **Degenerate-model guard** — results are flagged when accuracy falls below the
  majority-class baseline, so a broken model is never reported as "fair".

---

## Project Structure

```
FairLens/
│
├── backend/                        # FastAPI backend
│   ├── main.py                     # API routes, caching, multi-seed orchestration
│   ├── fairness_engine.py          # Core pipeline: Reweigh → ADB → CEO + guards
│   ├── _run_adb_subprocess.py      # ADB isolated in a seeded subprocess
│   └── requirements.txt
│
├── frontend/                       # React dashboard
│   └── src/components/             # Upload / Configure / Models / Training / Results
│
├── notebook/
│   └── Image_Dataset.ipynb         # Image-domain extension (Fitzpatrick17k, ResNet-50)
│
├── RESULTS_AND_DISCUSSION.md       # Full results + analysis
├── METHODS_AND_LIMITATIONS.md      # Methodology + limitations
├── FRAMEWORK_EXPLAINED.md          # Plain-language explanation
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.9+ · Node.js 18+ · pip

### Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

---

## Usage — Dashboard

1. **Upload** a CSV. Column types and candidate protected attributes are
   auto-detected.
2. **Configure** the target column, protected attribute, privileged value, and
   feature columns.
3. **Select models & mitigation** (RF / XGBoost / LightGBM / TabNet;
   Reweighing → ADB → CEO), SMOTE variants to test, test-split size, and the
   number of seeds (1 for a quick run, 5 for report-grade variance).
4. **Run** — the backend computes baseline metrics, the SMOTE study, and the
   full pipeline per model, averaged over seeds.
5. **View & export** — interactive tables and charts (SPD/DI/AOD/EOD per stage,
   feature importance, per-group confusion matrices), plus JSON and printable
   PDF report export.

---

## Datasets

| Dataset                                                                                 | Rows   | Protected    | Privileged | Domain                        |
| --------------------------------------------------------------------------------------- | ------ | ------------ | ---------- | ----------------------------- |
| [Adult Census](https://archive.ics.uci.edu/ml/datasets/adult)                           | 48,842 | Race         | White      | Income prediction             |
| [COMPAS](https://github.com/propublica/compas-analysis)                                 | 7,214  | Race         | Caucasian  | Recidivism prediction         |
| [German Credit](<https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)>) | 1,000  | Age (binary) | 25 or older | Credit risk                   |
| [Taiwan Credit](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) | 30,000 | Sex          | Male       | Credit default                |
| [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k)                            | 16,574 | Skin tone    | FST 1–3    | Dermatology (image extension) |

> ⚠️ Datasets are **not included** in this repository due to size and licensing.

> **Reading the COMPAS, German and Taiwan results:** the positive class there is
> the adverse outcome (reoffending, bad credit, default). A DI above 1 means the
> unprivileged group receives _more_ adverse predictions.

### Image-domain extension (Fitzpatrick17k)

The framework was **adapted** for the image domain (see
[notebook/Image_Dataset.ipynb](notebook/Image_Dataset.ipynb)):

- **Pre-processing:** Reweighing (weighted sampler for ResNet fine-tuning) — had
  no effect, see the note below
- **In-processing:** a **fairness-regularised loss** (weighted cross-entropy +
  demographic-parity + soft equalised-odds penalties) — *not* AIF360 ADB
- **Post-processing:** **group-threshold calibration**, with thresholds
  optimised on the **validation** set and applied to test — *not* AIF360 CEO

These are different methods from the tabular pipeline and are named separately.

| Setting (test set)                        | Accuracy | Balanced acc. | SPD    | DI    |
| ----------------------------------------- | -------- | ------------- | ------ | ----- |
| Baseline ResNet-50                        | 0.903    | 0.743         | −0.038 | 0.674 |
| Fairness-regularised loss + class weights | 0.888    | 0.764         | −0.054 | 0.648 |
| + Group thresholds (from validation)      | 0.795    | 0.795         | −0.084 | 0.729 |

These methods did not achieve fairness on Fitzpatrick17k. The thresholds looked
fair by DI on validation (0.825) but not on test (0.729). Four SMOTE variants
were also tried on ResNet features with logistic regression (DI 0.52–0.61). They
do not show the effect of SMOTE, because the classifier changed too and a second
baseline run reached a similar DI (0.604).

> ⚠️ **How to read these results**
>
> - **Preliminary:** single runs, not averages. Repeat runs gave DI 0.604 for the
>   baseline and 0.666 for the fairness loss, so small differences mean little.
>   No clinical claims.
> - **Reweighing had no effect:** its sampling weights were computed in shuffled
>   order and applied to the wrong images. Its result is left out, and these runs
>   say nothing about whether Reweighing helps or harms image models. The other
>   steps used correct labels and skin tones.
> - **Accuracy:** the final 0.795 is below always predicting "not malignant"
>   (about 0.86).
> - **Notebook:** it contains the saved outputs behind this table, from more than
>   one session. Sample patient photos, image links and install logs were removed
>   and folder names shortened. The method code and numerical results are
>   unchanged.

---

## Pipeline

```
Input Dataset
      │
      ▼   Baseline evaluation (RF · XGBoost · LightGBM · TabNet)   ── model-specific
      │
      ▼   SMOTE study (Standard · Borderline · ADASYN · K-Means)   ── does oversampling help?
      │
      ▼   Reweighing  (Kamiran & Calders instance weights)         ── pre-processing, model-specific
      │
      ▼   Adversarial Debiasing (AIF360)                           ── in-processing, MODEL-AGNOSTIC
      │
      ▼   Calibrated Equalised Odds (validation-calibrated)        ── post-processing, MODEL-AGNOSTIC
      │
   Final metrics · SPD · DI · AOD · EOD   (+ do-no-harm guard)
```

**Fair ranges:** |SPD| < 0.05 · DI ∈ [0.8, 1.25] · |AOD| < 0.1 · |EOD| < 0.1

---

## Tech Stack

**Backend:** FastAPI · scikit-learn · XGBoost · LightGBM · PyTorch-TabNet ·
AIF360 (Reweighing, Adversarial Debiasing, Calibrated Equalised Odds) ·
TensorFlow (ADB) · imbalanced-learn (SMOTE)

**Frontend:** React 18 · Recharts · Tailwind CSS

**Image extension:** PyTorch + torchvision (ResNet-50)

---

## Documentation

- [RESULTS_AND_DISCUSSION.md](RESULTS_AND_DISCUSSION.md) — full results and analysis
- [METHODS_AND_LIMITATIONS.md](METHODS_AND_LIMITATIONS.md) — methodology and limitations
- [FRAMEWORK_EXPLAINED.md](FRAMEWORK_EXPLAINED.md) — plain-language explanation

---

## Authors and Citation

FairLens is the BS Computer Science thesis project of **Abu Zar Farid** and
**Adeel Haider**, University of Engineering and Technology, Peshawar.

This project replicates:

```bibtex
@inproceedings{loganathan2025fairness,
  title     = {Towards Improving Fairness in AI Systems: A Framework for Bias Mitigation},
  author    = {Loganathan, Manochitra and Sharifzadeh, Hamid and Keivanmarz, Ali},
  booktitle = {2025 IEEE Region 10 Symposium (TENSYMP)},
  year      = {2025},
  doi       = {10.1109/TENSYMP63728.2025.11145004}
}
```

If you use FairLens:

```bibtex
@misc{fairlens2026,
  title  = {FairLens: A Reproducible Replication and Critical Analysis of a Three-Stage Bias-Mitigation Framework for AI Systems},
  author = {Farid, Abu Zar and Haider, Adeel},
  year   = {2026},
  note   = {BS thesis, University of Engineering and Technology, Peshawar},
  url    = {https://github.com/Adeel-Haider-03/Fairlens}
}
```

---

## Corrections

**December 2026.** This README was checked against the code and saved results. The
authorship, the image results and several findings above were corrected. The
linked documents (`RESULTS_AND_DISCUSSION.md`, `METHODS_AND_LIMITATIONS.md`,
`FRAMEWORK_EXPLAINED.md` and `REPORT.md`) keep the original project text and still
contain some of the earlier wording. Where they differ, follow this README.

---

## Acknowledgements

- Loganathan et al. (2025) for the original framework
- IBM AIF360 team for the fairness toolkit
- Groh et al. for the Fitzpatrick17k dataset

---

<p align="center">Built as a Final Year Project · 2026</p>
