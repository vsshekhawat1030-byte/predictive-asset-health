import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit

SENSOR_COLS = ["temp", "pressure", "vibration", "rpm"]


def generate_sensor_data(n_assets: int = 50, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for asset_id in range(1, n_assets + 1):
        max_cycles = int(rng.integers(120, 220))
        for cycle in range(1, max_cycles + 1):
            rul = max_cycles - cycle
            wear = (cycle / max_cycles) ** 2.2
            temp = 600 + 45 * wear + rng.normal(0, 1.5)
            pressure = 21.5 - 2.8 * wear + rng.normal(0, 0.12)
            vibration = 0.25 + 1.4 * wear + rng.normal(0, 0.04)
            rpm = 9000 - 320 * wear + rng.normal(0, 18)
            records.append(
                {
                    "asset_id": asset_id,
                    "cycle": cycle,
                    "temp": round(float(temp), 2),
                    "pressure": round(float(pressure), 3),
                    "vibration": round(float(vibration), 4),
                    "rpm": round(float(rpm), 1),
                    "RUL": int(rul),
                }
            )
    return pd.DataFrame(records)


def engineer_features(data: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    data = data.sort_values(["asset_id", "cycle"]).copy()
    for col in SENSOR_COLS:
        grouped = data.groupby("asset_id")[col]
        data[f"{col}_roll_mean"] = grouped.transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
        data[f"{col}_roll_std"] = (
            grouped.transform(lambda x: x.rolling(window, min_periods=1).std())
            .fillna(0.0)
        )
        data[f"{col}_lag1"] = grouped.shift(1).bfill()
    return data


@st.cache_data
def load_sample_data() -> pd.DataFrame:
    if os.path.exists("data/sensor_logs.csv"):
        return pd.read_csv("data/sensor_logs.csv")
    return generate_sensor_data()


@st.cache_resource
def load_or_train_model():
    if os.path.exists("models/best_model.pkl"):
        return joblib.load("models/best_model.pkl")

    df = load_sample_data()
    df_feat = engineer_features(df)
    feature_cols = [c for c in df_feat.columns if c not in {"asset_id", "cycle", "RUL"}]

    X = df_feat[feature_cols]
    y = df_feat["RUL"]
    groups = df_feat["asset_id"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, _ = next(gss.split(X, y, groups))

    model = RandomForestRegressor(
        n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
    )
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    return {"model": model, "features": feature_cols}


st.set_page_config(page_title="Predictive Asset Health Monitor", layout="wide")
st.title("Predictive Health & Degradation Modeling for Industrial Assets")
st.markdown(
    "Upload multivariate sensor logs to estimate **Remaining Useful Life (RUL)** and monitor machinery degradation in real time."
)

artifact = load_or_train_model()
model = artifact["model"]
feature_cols = artifact["features"]

st.sidebar.header("Sensor Log Input")
uploaded_file = st.sidebar.file_uploader("Upload Sensor CSV", type=["csv"])

if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
else:
    st.sidebar.info("Using bundled sample dataset (`sensor_logs.csv`).")
    df_raw = load_sample_data()

required_cols = {"asset_id", "cycle", "temp", "pressure", "vibration", "rpm"}
if not required_cols.issubset(df_raw.columns):
    st.error(f"Uploaded CSV must contain columns: {sorted(required_cols)}")
    st.stop()

df_feat = engineer_features(df_raw)
df_feat["Predicted_RUL"] = model.predict(df_feat[feature_cols]).clip(min=0)

asset_ids = sorted(df_feat["asset_id"].unique())
selected_asset = st.sidebar.selectbox("Select Asset ID", asset_ids)

asset_df = df_feat[df_feat["asset_id"] == selected_asset].sort_values("cycle")
latest_row = asset_df.iloc[-1]
latest_rul = float(latest_row["Predicted_RUL"])
health_pct = min(100.0, max(0.0, (latest_rul / 150.0) * 100))

status = "Healthy" if latest_rul > 50 else ("Warning" if latest_rul > 20 else "Critical")

c1, c2, c3 = st.columns(3)
c1.metric("Latest Operational Cycle", int(latest_row["cycle"]))
c2.metric("Predicted RUL (Cycles)", f"{latest_rul:.1f}")
c3.metric("Asset Health Status", f"{status} ({health_pct:.0f}%)")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(asset_df["cycle"], asset_df["Predicted_RUL"], label="Predicted RUL", linewidth=2)
if "RUL" in asset_df.columns:
    ax.plot(asset_df["cycle"], asset_df["RUL"], label="Actual RUL", linestyle="--")
ax.axhline(20, color="red", linestyle=":", label="Critical Threshold (20 cycles)")
ax.set_xlabel("Operational Cycle")
ax.set_ylabel("Remaining Useful Life (Cycles)")
ax.set_title(f"Degradation Curve — Asset #{selected_asset}")
ax.grid(alpha=0.3)
ax.legend()
st.pyplot(fig)

st.subheader("Recent Sensor Readings & Predictions")
display_cols = ["cycle", "temp", "pressure", "vibration", "rpm", "Predicted_RUL"]
if "RUL" in asset_df.columns:
    display_cols.append("RUL")
st.dataframe(asset_df[display_cols].tail(10), use_container_width=True)
