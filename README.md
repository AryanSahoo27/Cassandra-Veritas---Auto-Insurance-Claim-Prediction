# Cassandra Veritas — Auto Insurance Claim Prediction

> A modular Jupyter-based pipeline for binary claim prediction on severely imbalanced auto insurance data. Combines vectorized feature engineering, structural missing-data forensics, and a precision-tuned gradient boosting ensemble on a 3.66% positive-class dataset.



## Problem Statement

Standard classification pipelines fail on datasets where the positive class represents only a small fraction of observations. This project targets auto insurance claim prediction with a **3.66% positive class rate** — a ratio extreme enough that naive majority-class prediction yields misleadingly high accuracy while providing zero useful signal.

Two core engineering challenges are addressed before modeling:

1. Discovering non-linear, combinatorial feature relationships at scale without brute-force loop overhead.
2. Diagnosing and correctly encoding blocks of missing values that are structurally generated — not random — by upstream application logic.

---

## Repository Structure

```
Cassandra-Veritas---Auto-Insurance-Claim-Prediction/
│
├── Module_A final.ipynb          # Feature interaction & dependency discovery
├── Module_B_final.ipynb          # Missing data forensics & structural encoding
├── Module_C_Final.ipynb          # CatBoost/LightGBM ensemble training & evaluation
├── cassandra_ps2_Report.pdf      # Full technical report
└── README.md
```

---

## Pipeline Overview

The three modules run sequentially. Each notebook outputs a transformed dataset consumed by the next stage.

```
Raw Data
   │
   ▼
Module A ──► Vectorized feature interaction map + engineered risk features
   │
   ▼
Module B ──► Structural null diagnosis + categorical state encoding
   │
   ▼
Module C ──► CatBoost + LightGBM ensemble → Predictions
```

---

### Module A — Feature Interaction Discovery

**Notebook:** `Module_A final.ipynb`

Standard EDA tools miss localized "risk pockets" buried inside combinations of categorical variables. Module A replaces nested Python loops with vectorized NumPy/Pandas matrix operations to exhaustively search permutations of categorical feature anchors.

Key outputs:
- Pairwise and higher-order interaction terms surfacing non-linear risk concentrations
- Variance-ranked feature combinations identifying high-signal segments
- Scalable implementation that avoids the exponential cost of naive combinatorial search

---

### Module B — Structural Missing Data Analysis

**Notebook:** `Module_B_final.ipynb`

A block of features showed missing values with a **perfect 1.0 cross-correlation in their missingness pattern** — a statistical signature that rules out random dropout. Module B reverse-engineers this as a structural artifact of conditional UI form branching in the upstream data-collection application: certain form paths simply never expose those fields.

Key outputs:
- Deterministic missingness correlation map confirming non-random structure
- Null blocks re-encoded as explicit categorical states reflecting their structural origin
- Transformed nulls become a **positive predictive signal** rather than noise to impute away

This approach avoids mean/median imputation, which would inject false continuous values into what are structurally categorical absences.

---

### Module C — Model Training & Evaluation

**Notebook:** `Module_C_Final.ipynb`

The cleaned, feature-engineered dataset is fed into a two-model ensemble optimised for precision on the minority class:

| Model | Allocation | Role |
|---|---|---|
| CatBoost | 60% | Handles high-cardinality categoricals natively; strong on structured tabular data |
| LightGBM | 40% | Fast gradient boosting; captures residual signal efficiently |

The ensemble is precision-optimised, trading recall for fewer false positives — appropriate for insurance risk contexts where false claim approvals carry a higher cost than missed true claims.

---

## Key Design Decisions

**Why encode nulls rather than impute?**
The 1.0 missingness correlation across the affected columns proves the nulls share a single structural cause. Imputing with mean or mode would destroy that signal. Encoding them as a category preserves the information that "this applicant took a specific path through the intake form" — which is predictive of claim behaviour.

**Why CatBoost + LightGBM over a single model?**
Each model handles categorical encoding differently — CatBoost uses ordered target statistics while LightGBM uses histogram binning. The disagreement between them on ambiguous cases is informative; blending their outputs reduces model-specific overfit on the sparse positive class.

**Why vectorized interaction search?**
Combinatorial feature search across a high-cardinality categorical space scales factorially with naive loops. Broadcasting array operations across the full matrix instead keeps runtime linear in the number of feature pairs while covering the same search space.

---

## Tech Stack

| Category | Library |
|---|---|
| Data manipulation | `pandas`, `numpy` |
| ML models | `catboost`, `lightgbm` |
| Preprocessing & metrics | `scikit-learn` |
| Notebook environment | `jupyter` |

---

## Setup & Installation

**Requirements:** Python 3.8+

```bash
# Clone the repository
git clone https://github.com/AryanSahoo27/Cassandra-Veritas---Auto-Insurance-Claim-Prediction.git
cd Cassandra-Veritas---Auto-Insurance-Claim-Prediction

# Install dependencies
pip install numpy pandas scikit-learn catboost lightgbm jupyter
```

---

## Execution Order

The modules are **not independent** — each produces intermediate data consumed by the next. Run them in this order:

```
1. Module_A final.ipynb       # Feature engineering
2. Module_B_final.ipynb       # Missing data encoding
3. Module_C_Final.ipynb       # Training + evaluation
```

Open each notebook in Jupyter:

```bash
jupyter notebook
```

---

## Results & Metrics

| Metric | Value |
|---|---|
| Baseline positive class rate | 3.66% |
| Ensemble blend ratio | 60% CatBoost / 40% LightGBM |
| Primary optimisation target | Precision |

Full evaluation results, confusion matrices, and feature importance plots are documented in `cassandra_ps2_Report.pdf`.

---

## Report

The full technical write-up covering methodology, experimental rationale, and results is available in [`cassandra_ps2_Report.pdf`](./cassandra_ps2_Report.pdf).