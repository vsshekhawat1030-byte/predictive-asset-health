import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

SENSOR_COLS = ["temp", "pressure", "vibration", "rpm"]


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


@st.cache_resource
def load_artifact():
    return joblib.load("models/best_model.pkl")


st.set_page_config(page_title="Predictive Asset Health Monitor", layout="wide")
st.title("Predictive Health & Degradation Modeling for Industrial Assets")
st.markdown(
    "Upload multivariate sensor logs to estimate **Remaining Useful Life (RUL)** and monitor machinery degradation in real time."
)

artifact = load_artifact()
model = artifact["model"]
feature_cols = artifact["features"]

st.sidebar.header("Sensor Log Input")
uploaded_file = st.sidebar.file_uploader("Upload Sensor CSV", type=["csv"])

if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
else:
    st.sidebar.info("Using bundled sample dataset (`data/sensor_logs.csv`).")
    df_raw = pd.read_csv("data/sensor_logs.csv")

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
