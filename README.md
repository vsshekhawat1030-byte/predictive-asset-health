# Live Demo
https://predictive-asset-health-jnaphcflvb5uskndmgdt9o.streamlit.app/
# Predictive Health & Degradation Modeling for Industrial Assets

End-to-end machine learning pipeline for estimating **Remaining Useful Life (RUL)** from multivariate industrial sensor logs, deployed as an interactive Streamlit web dashboard.

## Project Structure
```text
predictive-asset-health/
├── data/
│   └── sensor_logs.csv          # Multivariate sensor dataset (50 assets)
├── models/
│   └── best_model.pkl           # Serialized best-performing model
├── notebooks/
│   └── eda_and_training.ipynb   # Full EDA, feature engineering & benchmarking
├── app.py                       # Self-contained Streamlit web app
├── requirements.txt             # Python dependencies
└── README.md
```

## Model Benchmark Results (Group-Split Test Set)

| Model | $R^2$ Score | RMSE (Cycles) | MAE (Cycles) |
| :--- | :---: | :---: | :---: |
| Linear Regression | 0.8092 | 23.41 | 18.29 |
| Ridge Regression | 0.8092 | 23.41 | 18.29 |
| Random Forest | 0.8641 | 19.76 | 14.52 |

## Key Engineering Highlights
- **Time-Series Feature Engineering:** Extracted 5-cycle rolling means, rolling standard deviations, and lag-1 sensor features per asset.
- **Leakage-Free Validation:** Used `GroupShuffleSplit` grouped by `asset_id` so operational cycles from the same machine never span train and test splits.
- **Deployment Ready:** Self-contained `app.py` for real-time CSV ingestion, health scoring, and degradation curve visualization.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
