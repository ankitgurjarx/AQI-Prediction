from pathlib import Path
from datetime import date, timedelta
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "aqi_model.pkl"

st.set_page_config(page_title="Delhi AQI Predictor", page_icon="🌫️", layout="wide")

st.title("🌫️ Delhi Next-Day AQI Prediction")
st.caption("Random Forest Regression | Trained on historical Delhi air-quality data")
st.warning(
    "This is an educational machine-learning estimate, not an official AQI forecast or a health advisory. "
    "Prediction quality depends on accurate pollutant readings and the model's historical training data."
)

@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        raise ValueError("aqi_model.pkl must contain a dictionary with 'model' and 'features'.")
    return bundle["model"], bundle["features"]

try:
    model, features = load_model()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

pollutants = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene"
]
missing_pollutants = [name for name in pollutants if name not in features]
if missing_pollutants:
    st.error("The saved model is missing expected input features: " + ", ".join(missing_pollutants))
    st.stop()


def aqi_category(value):
    # Indian CPCB AQI category breakpoints
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Satisfactory"
    if value <= 200:
        return "Moderate"
    if value <= 300:
        return "Poor"
    if value <= 400:
        return "Very Poor"
    return "Severe"

# Use the latest historical row only to provide convenient starting values.
# Users should replace these with current readings from a consistent source.
defaults = {}
latest_date_label = "No sample defaults available"
try:
    historical = pd.read_csv(BASE_DIR / "delhi_clean.csv")
    historical["Date"] = pd.to_datetime(historical["Date"], errors="coerce")
    historical = historical.dropna(subset=["Date", "AQI"]).sort_values("Date")
    if not historical.empty:
        latest = historical.iloc[-1]
        latest_date_label = latest["Date"].date().isoformat()
        for col in pollutants + ["AQI"]:
            if col in historical.columns and pd.notna(latest.get(col)):
                defaults[col] = float(latest[col])
        aqi_values = historical["AQI"].astype(float).tolist()
        if len(aqi_values) >= 4:
            defaults["AQI_Lag_1"] = aqi_values[-2]
            defaults["AQI_Lag_2"] = aqi_values[-3]
            defaults["AQI_Lag_3"] = aqi_values[-4]
            defaults["AQI_Rolling_Mean_3"] = float(np.mean(aqi_values[-4:-1]))
except Exception:
    pass

st.info(f"Example input values are prefilled from the latest row in the included historical dataset ({latest_date_label}). Replace them with current monitoring readings before using the forecast.")

with st.form("prediction_form"):
    st.subheader("1. Current-day pollutant readings")
    st.caption("Enter non-negative readings using the same units and monitoring conventions as your training dataset.")
    cols = st.columns(3)
    current_values = {}
    for index, pollutant in enumerate(pollutants):
        with cols[index % 3]:
            current_values[pollutant] = st.number_input(
                pollutant,
                min_value=0.0,
                value=float(defaults.get(pollutant, 0.0)),
                step=0.1,
                format="%.2f",
                help="Use the same units as the model's training dataset."
            )

    st.subheader("2. Current and previous AQI values")
    aqi_cols = st.columns(4)
    aqi_labels = [
        ("AQI", "Current-day AQI"),
        ("AQI_Lag_1", "AQI one day earlier"),
        ("AQI_Lag_2", "AQI two days earlier"),
        ("AQI_Lag_3", "AQI three days earlier"),
    ]
    aqi_inputs = {}
    for col, (key, label) in zip(aqi_cols, aqi_labels):
        with col:
            aqi_inputs[key] = st.number_input(
                label,
                min_value=0.0,
                value=float(defaults.get(key, 0.0)),
                step=1.0,
                format="%.2f"
            )

    input_date = st.date_input("Date of current readings", value=date.today())
    submitted = st.form_submit_button("Predict next-day AQI", type="primary", use_container_width=True)

if submitted:
    values = {**current_values, **aqi_inputs}
    values["AQI_Rolling_Mean_3"] = float(np.mean([
        aqi_inputs["AQI_Lag_1"], aqi_inputs["AQI_Lag_2"], aqi_inputs["AQI_Lag_3"]
    ]))
    try:
        input_frame = pd.DataFrame([[values[name] for name in features]], columns=features)
        prediction = max(0.0, float(model.predict(input_frame)[0]))
        category = aqi_category(prediction)
        prediction_date = input_date + timedelta(days=1)
        st.subheader("3. Prediction result")
        result_cols = st.columns(3)
        result_cols[0].metric("Predicted AQI", f"{prediction:.2f}")
        result_cols[1].metric("Predicted category", category)
        result_cols[2].metric("Prediction date", prediction_date.strftime("%d %b %Y"))
        result = pd.DataFrame([{
            "Input_Date": input_date.isoformat(),
            "Predicted_Date": prediction_date.isoformat(),
            "Input_AQI": aqi_inputs["AQI"],
            "Predicted_AQI": round(prediction, 2),
            "AQI_Category": category,
        }])
        st.download_button(
            "Download prediction as CSV",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="next_day_aqi_forecast.csv",
            mime="text/csv"
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.header("Project analysis and model visualizations")
st.write("The following charts were generated by the original data preparation and Random Forest training scripts.")
charts = [
    ("Delhi AQI Trend", "aqi_trend.png"),
    ("AQI Distribution", "aqi_distribution.png"),
    ("Pollutant and AQI Correlation", "correlation_heatmap.png"),
    ("AQI Category Distribution", "aqi_categories.png"),
    ("Historical Actual vs Predicted AQI", "actual_vs_predicted.png"),
    ("Prediction Errors", "prediction_errors.png"),
    ("Feature Importance", "feature_importance.png"),
]
for title, filename in charts:
    path = BASE_DIR / "outputs" / filename
    if path.exists():
        with st.expander(title, expanded=(title == "Delhi AQI Trend")):
            st.image(str(path), use_container_width=True)

st.divider()
st.caption("Model: RandomForestRegressor (200 trees). The model predicts next-day AQI from current pollutant readings, current AQI, three AQI lags, and a 3-day rolling mean.")
