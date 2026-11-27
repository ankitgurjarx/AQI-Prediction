# Delhi AQI Prediction
# Random Forest Training and Next-Day Forecast

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from datetime import date, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load processed data
df = pd.read_csv("delhi_aqi_processed.csv")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Next_Day_Date"] = pd.to_datetime(
    df["Next_Day_Date"], errors="coerce"
)

pollutants = [
    "PM2.5", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"
]

pollutants = [c for c in pollutants if c in df.columns]

features = pollutants + [
    "AQI", "AQI_Lag_1", "AQI_Lag_2",
    "AQI_Lag_3", "AQI_Rolling_Mean_3"
]

target = "Next_Day_AQI"

# 2. Validate data
required = features + [target, "Next_Day_Date"]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}. Run main.py first.")

for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required)
df = df.sort_values("Date").reset_index(drop=True)

if len(df) < 20:
    raise ValueError("Not enough records to train the model.")

print("Total training records:", len(df))
print("Historical dates:", df["Date"].min().date(),
      "to", df["Date"].max().date())

# 3. Split chronologically: first 80% train, last 20% test
split = int(len(df) * 0.80)

X = df[features]
y = df[target]

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Train Random Forest
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    min_samples_leaf=2,
    n_jobs=-1
)

model.fit(X_train, y_train)
print("\nModel training completed!")

# 5. Historical evaluation
y_pred = model.predict(X_test)

print("\n----- HISTORICAL MODEL EVALUATION -----")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

# 6. Save historical predictions
history = pd.DataFrame({
    "Input_Date": df["Date"].iloc[split:].dt.strftime("%Y-%m-%d"),
    "Target_Date": df["Next_Day_Date"].iloc[split:].dt.strftime("%Y-%m-%d"),
    "Actual_AQI": y_test.to_numpy(),
    "Predicted_AQI": y_pred
})

history.to_csv("aqi_predictions.csv", index=False)

# 7. Historical prediction graph
plt.figure(figsize=(10, 5))
plt.plot(y_test.to_numpy(), label="Actual AQI")
plt.plot(y_pred, label="Predicted AQI")
plt.title("Historical Actual vs Predicted AQI")
plt.xlabel("Test Record")
plt.ylabel("AQI")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

# 8. Prediction error graph
plt.figure(figsize=(8, 5))
plt.scatter(y_pred, y_test.to_numpy() - y_pred)
plt.axhline(y=0, linestyle="--")
plt.title("Prediction Errors")
plt.xlabel("Predicted AQI")
plt.ylabel("Actual - Predicted AQI")
plt.tight_layout()
plt.savefig("prediction_errors.png")
plt.show()

# 9. Feature importance graph
importance = pd.Series(
    model.feature_importances_,
    index=features
).sort_values()

plt.figure(figsize=(9, 6))
importance.plot(kind="barh")
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

# 10. Save trained model
joblib.dump(
    {"model": model, "features": features},
    "aqi_model.pkl"
)

print("\nSaved: aqi_predictions.csv")
print("Saved: aqi_model.pkl")

# 11. Ask for today's data
print("\n----- ENTER TODAY'S ACTUAL DATA -----")
print("Use actual readings from the same monitoring source/units.")

today_default = date.today().isoformat()
date_text = input(
    f"Enter input date YYYY-MM-DD [{today_default}]: "
).strip()

if not date_text:
    date_text = today_default

input_date = pd.to_datetime(date_text, errors="coerce")

if pd.isna(input_date):
    raise ValueError("Invalid date. Use YYYY-MM-DD.")

input_date = input_date.date()
prediction_date = input_date + timedelta(days=1)

print("\nEnter pollutant readings for", input_date)

current = {}

for col in pollutants:
    while True:
        try:
            value = float(input(f"{col}: "))
            if not np.isfinite(value) or value < 0:
                raise ValueError
            current[col] = value
            break
        except ValueError:
            print("Enter a valid non-negative number.")

def ask_aqi(prompt):
    while True:
        try:
            value = float(input(prompt))
            if not np.isfinite(value) or value < 0:
                raise ValueError
            return value
        except ValueError:
            print("Enter a valid non-negative AQI.")

aqi_today = ask_aqi("Today's AQI: ")
lag1 = ask_aqi("AQI one day before: ")
lag2 = ask_aqi("AQI two days before: ")
lag3 = ask_aqi("AQI three days before: ")

# Build the same features used for training
future = {
    **current,
    "AQI": aqi_today,
    "AQI_Lag_1": lag1,
    "AQI_Lag_2": lag2,
    "AQI_Lag_3": lag3,
    "AQI_Rolling_Mean_3": np.mean([lag1, lag2, lag3])
}

future_df = pd.DataFrame(
    [[future[col] for col in features]],
    columns=features
)

predicted_aqi = max(0.0, float(model.predict(future_df)[0]))

# Save tomorrow's prediction
forecast = pd.DataFrame([{
    "Input_Date": input_date.isoformat(),
    "Predicted_Date": prediction_date.isoformat(),
    "Input_AQI": aqi_today,
    "Predicted_AQI": round(predicted_aqi, 2)
}])

forecast.to_csv("next_day_aqi_forecast.csv", index=False)

print("\n===================================")
print("       NEXT-DAY AQI FORECAST")
print("===================================")
print("Input date:", input_date)
print("Prediction date:", prediction_date)
print("Today's AQI:", aqi_today)
print("Predicted AQI tomorrow:", round(predicted_aqi, 2))
print("Saved: next_day_aqi_forecast.csv")
print("===================================")
