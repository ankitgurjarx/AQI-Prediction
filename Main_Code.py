# Delhi AQI Prediction
# Data Cleaning and Feature Engineering

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load historical dataset
df = pd.read_csv("delhi_clean.csv")

# 2. Convert Date and numeric columns
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

pollutants = [
    "PM2.5", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"
]

available_pollutants = [
    col for col in pollutants if col in df.columns
]

for col in available_pollutants + ["AQI"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 3. Clean data
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["Date", "AQI"])
df = df.sort_values("Date")
df = df.drop_duplicates(subset=["Date"], keep="last")
df = df.reset_index(drop=True)

print("Dataset shape:", df.shape)
print("First date:", df["Date"].min().date())
print("Last date:", df["Date"].max().date())
print("\nMissing values:\n", df.isnull().sum())

# 4. AQI statistics
print("\nAverage AQI:", round(df["AQI"].mean(), 2))
print("Maximum AQI:", df["AQI"].max())
print("Minimum AQI:", df["AQI"].min())

# 5. AQI trend graph
plt.figure(figsize=(12, 5))
plt.plot(df["Date"], df["AQI"])
plt.title("Delhi AQI Trend")
plt.xlabel("Date")
plt.ylabel("AQI")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("aqi_trend.png")
plt.show()

# 6. AQI distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["AQI"].dropna(), bins=30, kde=True)
plt.title("AQI Distribution")
plt.xlabel("AQI")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("aqi_distribution.png")
plt.show()

# 7. Pollutant correlation
plt.figure(figsize=(12, 8)) 
sns.heatmap(
    df[available_pollutants + ["AQI"]].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Pollutant and AQI Correlation")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# 8. AQI category analysis
if "AQI_Bucket" in df.columns:
    print("\nAQI categories:")
    print(df["AQI_Bucket"].value_counts())

    plt.figure(figsize=(9, 5))
    sns.countplot(
        data=df,
        x="AQI_Bucket",
        order=df["AQI_Bucket"].value_counts().index
    )
    plt.xticks(rotation=35)
    plt.title("AQI Category Distribution")
    plt.tight_layout()
    plt.savefig("aqi_categories.png")
    plt.show()

# 9. Previous-day AQI features
df["AQI_Lag_1"] = df["AQI"].shift(1)
df["AQI_Lag_2"] = df["AQI"].shift(2)
df["AQI_Lag_3"] = df["AQI"].shift(3)

df["AQI_Rolling_Mean_3"] = (
    df["AQI"].shift(1).rolling(3).mean()
)

# 10. Next-day target and date
df["Next_Day_AQI"] = df["AQI"].shift(-1)
df["Next_Day_Date"] = df["Date"].shift(-1)

# Keep only records with consecutive calendar dates
gap = (df["Next_Day_Date"] - df["Date"]).dt.days
df.loc[gap != 1, ["Next_Day_AQI", "Next_Day_Date"]] = np.nan

features = available_pollutants + [
    "AQI", "AQI_Lag_1", "AQI_Lag_2",
    "AQI_Lag_3", "AQI_Rolling_Mean_3"
]

processed_df = df.dropna(
    subset=features + ["Next_Day_AQI", "Next_Day_Date"]
).copy()

# 11. Save files
df.to_csv("delhi_aqi_cleaned.csv", index=False)
processed_df.to_csv("delhi_aqi_processed.csv", index=False)

print("\nProcessed records:", len(processed_df))
print("\nSample next-day targets:")
print(
    processed_df[["Date", "Next_Day_Date", "Next_Day_AQI"]].head()
)

print("\nData preparation completed!")
print("Saved: delhi_aqi_cleaned.csv")
print("Saved: delhi_aqi_processed.csv")
print("Saved: aqi_trend.png")
print("Saved: aqi_distribution.png")
print("Saved: correlation_heatmap.png")
print("Saved: aqi_categories.png (if available)")