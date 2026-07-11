# Energy Consumption Forecasting in Smart Grids
### A Comparative Study of XGBoost vs Temporal Fusion Transformers

> MSc Dissertation — Big Data Management and Analytics  
> Griffith College, Dublin | Sooriya Narayanan Babu | 2025

---

## Overview

This project builds and evaluates an end-to-end pipeline for **daily household energy demand forecasting** using UK smart meter data. It compares two approaches: a fast, interpretable gradient-boosted tree model (XGBoost) against a probabilistic deep sequence model (Temporal Fusion Transformer), across 51 households over a 7-day forecasting horizon.

A Streamlit dashboard turns the pipeline into an interactive decision-support tool for non-specialist stakeholders.

---

## Research Questions

| # | Question |
|---|----------|
| RQ1 | How far can an engineered tabular model (XGBoost) go on daily demand without weather covariates? |
| RQ2 | Does TFT provide calibrated quantile bands that widen at the right times (holidays and winters)? |
| RQ3 | How consistent are results across heterogeneous households, and what are the principal failure modes? |
| RQ4 | Can results be surfaced in a compact Streamlit application a non-specialist can operate? |

---

## Dataset

- **Source**: 51 raw smart meter CSV blocks (`block_0` … `block_50`) + UK bank holiday calendar
- **Target variable**: `energy_sum` — daily household energy consumption (kWh)
- **Output**: `combined_blocks.csv` — a single tidy panel consumed by all notebooks and the dashboard

### Feature Engineering

| Feature | Description |
|---------|-------------|
| `lag1` | Previous day's energy consumption |
| `rolling_mean_7` | 7-day rolling average |
| `rolling_std_7` | 7-day rolling standard deviation |
| `day_of_week` | 0 (Monday) to 6 (Sunday) |
| `month` | 1–12 |
| `is_weekend` | 1 for Saturday/Sunday |
| `is_holiday` | 1 for UK bank holidays |

All lag and rolling features are computed **strictly within each block** to prevent data leakage. Forward-chaining splits enforce temporal integrity across all evaluation cuts.

---

## Models

### XGBoost (Baseline)
- Fast, robust tabular learner with native feature importance
- Explained via SHAP values — recent history (`lag1`, `rolling_mean_7`) dominates predictive power; calendar effects capture weekly and holiday rhythms
- Delivers competitive point accuracy (RMSE/MAE) with straightforward auditability

### Temporal Fusion Transformer (TFT)
- Multi-horizon deep sequence model with quantile outputs (10th, 50th, 90th percentile)
- Built-in variable selection and attention-based interpretability
- Best overall multi-horizon performance; provides calibrated uncertainty bands that widen during holidays and cold snaps
- Stack: PyTorch 1.13.1 · PyTorch Lightning 1.9.5 · PyTorch Forecasting 0.10.3

---

## Key Results

- **TFT** achieves best multi-horizon performance and delivers useful uncertainty intervals
- **XGBoost** is a strong, auditable second on point metrics — recommended when interpretability and speed matter more than uncertainty quantification
- 10 algorithms benchmarked in total model comparison
- Failure modes: holiday demand spikes and household regime shifts (appliance changes)

---

## Project Structure

```
energy-forecasting/
│
├── data/
│   ├── raw/                    # block_0.csv … block_50.csv + uk_bank_holidays.csv
│   └── combined_blocks.csv     # processed panel (output of notebook 01)
│
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_xgboost.ipynb
│   ├── 04_tft_model.ipynb
│   ├── 05_model_comparision.ipynb
│   └── 06_hyperparameter_optuna.ipynb
│
├── app/
│   └── streamlit_app.py        # Interactive dashboard
│
├── artifacts/                  # Saved models, metrics, predictions, SHAP values
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Data processing | Python, pandas 2.1.4, NumPy 1.26.4 |
| Modelling | XGBoost, PyTorch 1.13.1, PyTorch Lightning 1.9.5, PyTorch Forecasting 0.10.3 |
| Explainability | SHAP |
| Hyperparameter tuning | Optuna |
| Dashboard | Streamlit |
| Environment | Jupyter Notebooks, CPU (10 vCPU / 10 GB RAM) |

---

## Streamlit Dashboard

The dashboard provides an interactive interface covering:
- **Overview** — project summary and methodology
- **EDA** — exploratory data analysis charts
- **XGBoost** — model results, SHAP feature importance
- **TFT** — quantile forecasts, attention weights, calibration checks
- **Model Compare** — side-by-side benchmark across 10 algorithms

Runs in read-only mode with fixed file paths for data safety.

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/sooriya13/energy-forecasting-smart-grids.git
cd energy-forecasting-smart-grids

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run notebooks in order (01 → 06)
jupyter notebook

# 4. Launch the Streamlit dashboard
streamlit run app/streamlit_app.py
```

---

## Methodology Principles

1. **Temporal integrity** — no leakage: lags and rolling windows computed strictly within each block; forward-chaining evaluation splits
2. **Reproducibility** — pinned environment stack; all artefacts saved with explicit names
3. **Explainability** — EDA precedes modelling; SHAP and TFT attention diagnostics cross-check model learning against human intuition

---

## Author

**Sooriya Narayanan Babu**  
MSc Big Data Management and Analytics — Griffith College, Dublin  
[LinkedIn](https://linkedin.com/in/sooriya-narayanan) · [GitHub](https://github.com/sooriya13)  
Supervisor: Sheresh Zahoor
