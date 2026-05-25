# Veritas Cassandra Challenge: Imbalanced Auto Insurance Data Pipeline

An end-to-end data processing, feature discovery, and predictive engineering pipeline designed to handle extreme class imbalances and non-linear data topologies in auto insurance risk data. This repository implements optimized matrix operations, structural anomaly tracking, and generative tabular modeling to maximize downstream model precision.

## 🛠️ System Architecture & Core Modules

### 1. Vectorized Interaction & Dependency Discovery
* **The Challenge:** Finding hidden non-linear relationships across massive categorical data topologies without running into computational scaling bottlenecks.
* **The Engineering Solution:** Implemented a vectorized combinatorial search algorithm to traverse permutations of categorical feature anchors. By replacing standard, deeply nested Python loops with matrix-wide mathematical array operations, the module isolates localized "high-variance risk pockets" efficiently while protecting system runtime scalability.

### 2. Upstream Application State Recovery (Missing Data Analysis)
* **The Challenge:** Resolving blocks of missing values cleanly without introducing arbitrary mathematical noise via standard median or mean imputation techniques.
* **The Engineering Solution:** Conducted a deterministic correlation map showing a perfect 1.0 alignment across distinct missing metrics. This reverse-engineered the upstream software behavior, proving that missing values were structural outcomes of conditional form branching in the user interface. The pipeline handles this by mapping these anomalies into explicit categorical tracking states, transforming structural nulls into a strong predictive signal.

### 3. Generative Tabular Pipelines (Data Imbalance Management)
* **The Challenge:** Training machine learning algorithms on an extremely skewed dataset featuring a sparse **3.66% positive class rate** results in trivial majority-class prediction biases.
* **The Engineering Solution:** Bypassed traditional linear interpolation models (like SMOTE), which corrupt discrete categorical constraints. Integrated a Conditional Tabular GAN (CTGAN) framework to map and learn the joint probability distribution across the entire tabular dataframe, dynamically generating synthetic minority streams that strictly honor categorical parameters.

## 📊 Pipeline Specifications & Metrics

* **Target Imbalance Handle:** Optimized from a baseline 3.66% minority distribution using conditional generative modeling.
* **Data Processing Layer:** Vectorized matrix slicing via Pandas and NumPy.
* **Core Model Ensemble Architecture:** Integrated execution blending a 60/40 deployment ratio between CatBoost and LightGBM frameworks to prioritize precision scoring.

## 🚀 Getting Started

### Prerequisites
Ensure your Python environment contains the following dependencies:
```bash
pip install numpy pandas scikit-learn catboost lightgbm ctgan
```

### Running the Pipeline
Execute the master orchestration script to run the preprocessing, transformation, and optimization sequence:
```bash
python main.py
```