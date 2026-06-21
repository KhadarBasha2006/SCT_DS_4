"""
SkillCraft Technology - Data Science Internship
Task 04: Traffic Accident Data Analysis
Dataset: US Accidents (2016-2023), Kaggle
https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents

Goal: Analyze traffic accident data to identify patterns related to road
conditions, weather, and time of day. Visualize accident hotspots and
contributing factors.

SCALING TO THE FULL DATASET (7.7M+ rows):
This script is written to scale to the full file with NO logic changes -
just change INPUT_FILE below to your full CSV. Two things make this safe
on a large file:
  1. We only load the columns we actually need (usecols), not all 46.
  2. The full file (~2.86GB) fits in chunked reads on most machines with
     8GB+ RAM. If your machine has less RAM, set USE_CHUNKS = True below,
     which processes the file in pieces instead of loading it all at once.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("darkgrid")

# =========================================================
# CONFIG - change these two lines to run on the full dataset
# =========================================================
INPUT_FILE = "us_accidents_sample.csv"   # <-- change to "US_Accidents_March23.csv" for full data
USE_CHUNKS = False                        # <-- set True if you hit a MemoryError on the full file
CHUNK_SIZE = 500_000

NEEDED_COLS = [
    "Severity", "Start_Time", "Start_Lat", "Start_Lng", "State", "City",
    "Temperature(F)", "Humidity(%)", "Visibility(mi)", "Weather_Condition",
    "Wind_Speed(mph)", "Precipitation(in)",
    "Crossing", "Junction", "Traffic_Signal", "Stop", "Give_Way",
    "Roundabout", "Railway", "Sunrise_Sunset",
]

# =========================================================
# 1. LOAD DATA (memory-conscious: only needed columns)
# =========================================================
if USE_CHUNKS:
    chunks = pd.read_csv(INPUT_FILE, usecols=NEEDED_COLS, chunksize=CHUNK_SIZE,
                          parse_dates=["Start_Time"], low_memory=False)
    df = pd.concat(chunks, ignore_index=True)
else:
    df = pd.read_csv(INPUT_FILE, usecols=NEEDED_COLS,
                      parse_dates=["Start_Time"], low_memory=False)

print("Loaded shape:", df.shape)
print("\nSeverity distribution:\n", df["Severity"].value_counts().sort_index())

# =========================================================
# 2. DATA CLEANING
# =========================================================
# Drop rows with no coordinates or severity (essential fields)
df = df.dropna(subset=["Start_Lat", "Start_Lng", "Severity"])

# Weather_Condition: fill missing with "Unknown" rather than dropping rows
df["Weather_Condition"] = df["Weather_Condition"].fillna("Unknown")

# Numeric weather fields: fill missing with column median (robust to outliers)
for col in ["Temperature(F)", "Humidity(%)", "Visibility(mi)", "Wind_Speed(mph)"]:
    df[col] = df[col].fillna(df[col].median())

# Drop Precipitation - >90% missing in this dataset, not reliably imputable
df = df.drop(columns=["Precipitation(in)"])

# =========================================================
# 3. FEATURE ENGINEERING - TIME OF DAY
# =========================================================
df["Hour"] = df["Start_Time"].dt.hour
df["DayOfWeek"] = df["Start_Time"].dt.day_name()
df["Month"] = df["Start_Time"].dt.month_name()

def time_bucket(h):
    if 5 <= h < 12:
        return "Morning (5-12)"
    elif 12 <= h < 17:
        return "Afternoon (12-17)"
    elif 17 <= h < 21:
        return "Evening (17-21)"
    else:
        return "Night (21-5)"

df["TimeOfDay"] = df["Hour"].apply(time_bucket)

# Simplify weather into broad categories for cleaner charts
def simplify_weather(w):
    w = str(w).lower()
    if "clear" in w or "fair" in w:
        return "Clear"
    elif "cloud" in w or "overcast" in w:
        return "Cloudy"
    elif "rain" in w or "drizzle" in w or "shower" in w:
        return "Rain"
    elif "snow" in w or "sleet" in w or "ice" in w or "wintry" in w or "freez" in w:
        return "Snow/Ice"
    elif "fog" in w or "haze" in w or "mist" in w:
        return "Fog/Haze"
    elif "thunder" in w or "storm" in w:
        return "Storm"
    elif w == "unknown" or w == "nan":
        return "Unknown"
    else:
        return "Other"

df["WeatherGroup"] = df["Weather_Condition"].apply(simplify_weather)

df.to_csv("accidents_cleaned.csv", index=False)
print("\nCleaned dataset saved as accidents_cleaned.csv")
print("Cleaned shape:", df.shape)

# =========================================================
# 4. EDA VISUALIZATIONS - PATTERNS BY TIME, WEATHER, ROAD FEATURE
# =========================================================
fig, axes = plt.subplots(2, 3, figsize=(20, 11))
fig.suptitle("US Traffic Accidents - Pattern Analysis", fontsize=18, fontweight="bold")

# --- 4.1 Accidents by hour of day ---
hourly = df["Hour"].value_counts().sort_index()
axes[0, 0].bar(hourly.index, hourly.values, color="steelblue")
axes[0, 0].set_title("Accidents by Hour of Day")
axes[0, 0].set_xlabel("Hour (24h)")
axes[0, 0].set_ylabel("Number of Accidents")

# --- 4.2 Accidents by day of week ---
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
daily = df["DayOfWeek"].value_counts().reindex(day_order)
axes[0, 1].bar(daily.index, daily.values, color="darkorange")
axes[0, 1].set_title("Accidents by Day of Week")
axes[0, 1].tick_params(axis="x", rotation=45)

# --- 4.3 Severity by time of day ---
time_order = ["Morning (5-12)", "Afternoon (12-17)", "Evening (17-21)", "Night (21-5)"]
sns.barplot(data=df, x="TimeOfDay", y="Severity", hue="TimeOfDay", order=time_order,
            palette="viridis", legend=False, ax=axes[0, 2])
axes[0, 2].set_title("Average Severity by Time of Day")
axes[0, 2].tick_params(axis="x", rotation=20)

# --- 4.4 Accident count by weather condition ---
weather_counts = df["WeatherGroup"].value_counts()
sns.barplot(x=weather_counts.values, y=weather_counts.index, hue=weather_counts.index,
            palette="rocket", legend=False, ax=axes[1, 0])
axes[1, 0].set_title("Accidents by Weather Condition")
axes[1, 0].set_xlabel("Number of Accidents")

# --- 4.5 Average severity by weather condition ---
sev_by_weather = df.groupby("WeatherGroup")["Severity"].mean().sort_values(ascending=False)
sns.barplot(x=sev_by_weather.values, y=sev_by_weather.index, hue=sev_by_weather.index,
            palette="mako", legend=False, ax=axes[1, 1])
axes[1, 1].set_title("Average Severity by Weather Condition")
axes[1, 1].set_xlabel("Average Severity")

# --- 4.6 Road feature presence vs average severity ---
road_features = ["Crossing", "Junction", "Traffic_Signal", "Stop", "Give_Way", "Roundabout", "Railway"]
feature_severity = {f: df.loc[df[f] == True, "Severity"].mean() for f in road_features}
feature_severity["None nearby"] = df.loc[~df[road_features].any(axis=1), "Severity"].mean()
fs = pd.Series(feature_severity).sort_values()
fs.plot(kind="barh", color="teal", ax=axes[1, 2])
axes[1, 2].set_title("Average Severity by Nearby Road Feature")
axes[1, 2].set_xlabel("Average Severity")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("accident_patterns_overview.png", dpi=300, bbox_inches="tight")
plt.show()
print("\nSaved accident_patterns_overview.png")

# =========================================================
# 5. ACCIDENT HOTSPOT MAP (geographic density)
# =========================================================
plt.figure(figsize=(14, 8))
sample_for_plot = df.sample(min(50_000, len(df)), random_state=42)  # cap points for render speed
plt.hexbin(sample_for_plot["Start_Lng"], sample_for_plot["Start_Lat"],
           gridsize=80, cmap="inferno", mincnt=1)
plt.colorbar(label="Number of Accidents")
plt.title("Accident Hotspots Across the US (by location density)", fontsize=15, fontweight="bold")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()
plt.savefig("accident_hotspot_map.png", dpi=300, bbox_inches="tight")
plt.show()
print("Saved accident_hotspot_map.png")

# --- Top 15 cities by accident count (a more concrete "hotspot" view) ---
plt.figure(figsize=(10, 7))
top_cities = df["City"].value_counts().head(15)
sns.barplot(x=top_cities.values, y=top_cities.index, hue=top_cities.index,
            palette="flare", legend=False)
plt.title("Top 15 Cities by Accident Count", fontsize=14, fontweight="bold")
plt.xlabel("Number of Accidents")
plt.tight_layout()
plt.savefig("top_accident_cities.png", dpi=300, bbox_inches="tight")
plt.show()
print("Saved top_accident_cities.png")

# =========================================================
# 6. KEY FINDINGS
# =========================================================
print("\n" + "=" * 60)
print("KEY FINDINGS")
print("=" * 60)
print(f"Total accidents analyzed: {len(df):,}")
print(f"Peak accident hour: {hourly.idxmax()}:00 ({hourly.max():,} accidents)")
print(f"Highest-accident day: {daily.idxmax()} ({daily.max():,} accidents)")
print(f"\nAverage severity by time of day:\n{df.groupby('TimeOfDay')['Severity'].mean().reindex(time_order)}")
print(f"\nMost common weather at accident time:\n{weather_counts.head(3)}")
print(f"\nHighest average severity weather: {sev_by_weather.idxmax()} ({sev_by_weather.max():.2f})")
print(f"\nTop 3 states by accident count:\n{df['State'].value_counts().head(3)}")
