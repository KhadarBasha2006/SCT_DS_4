# SCT_DS_4 — Task 04: Traffic Accident Data Analysis

**Internship:** SkillCraft Technology – Data Science Track
**Task:** Analyze traffic accident data to identify patterns related to road conditions, weather, and time of day. Visualize accident hotspots and contributing factors.

## 🎯 Objective
Explore a large real-world traffic accident dataset to surface patterns in *when*, *where*, and *under what conditions* accidents happen, and visualize geographic hotspots.

## 🗂️ Dataset
- Source: [US Accidents (2016–2023) — Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)
- File used here: `us_accidents_sample.csv` — a **200,000-row random sample** of the full dataset
- The full dataset is ~2.86GB / 7.7M+ rows and is **not included in this repo** (exceeds GitHub's 100MB per-file limit). Download it directly from the Kaggle link above if you want to run the full-scale version — see "Running on the full dataset" below.
- Output: `accidents_cleaned.csv` — cleaned + feature-engineered version of whichever input file is used

## 🛠️ Tools Used
- Python 3, pandas, numpy
- matplotlib, seaborn

## 🧹 Data Cleaning
1. Loaded only the 20 columns actually needed for this analysis (out of 46 total) — keeps memory use low, which matters a lot once you move to the full 7.7M-row file.
2. Dropped rows missing coordinates or severity (essential fields).
3. `Weather_Condition`: missing values filled as `"Unknown"` rather than dropped.
4. Numeric weather fields (temperature, humidity, visibility, wind speed): filled with column median.
5. `Precipitation(in)` dropped entirely — over 90% missing in this dataset, not reliably imputable.
6. Weather conditions simplified into broad groups (Clear, Cloudy, Rain, Snow/Ice, Fog/Haze, Storm, Other) for cleaner, more readable charts.

## 🧪 Feature Engineering
- `Hour`, `DayOfWeek`, `Month` extracted from `Start_Time`
- `TimeOfDay` bucketed into Morning / Afternoon / Evening / Night
- `WeatherGroup` — simplified weather category

## 📊 Visualizations
- `accident_patterns_overview.png` — 6-panel view: accidents by hour, by day of week, severity by time of day, accidents by weather, severity by weather, severity by nearby road feature
- `accident_hotspot_map.png` — geographic density hexbin map of accident locations across the US
- `top_accident_cities.png` — top 15 cities by raw accident count

## 🔑 Key Findings (on the 200K-row sample)
- **Peak accident hour: 11:00 AM**, with a broad elevated period from ~7 AM to ~6 PM — consistent with daytime/commute-hour traffic volume rather than a single rush-hour spike.
- **Weekdays (especially Thursday) see far more accidents than weekends** — Saturday and Sunday are noticeably lower across the board.
- **Night-time accidents have the highest average severity**, despite lower volume — consistent with reduced visibility and higher speeds.
- **Most accidents occur in clear or cloudy weather simply because that's most driving conditions** — but per-incident average severity is highest in poor-visibility/adverse conditions (rain, fog/haze, snow/ice), not clear weather.
- **Junctions and locations with no nearby traffic-control feature** had the highest average severity, while signaled intersections and stop signs corresponded with lower average severity — suggesting traffic control measurably reduces crash severity.
- **California, Florida, and Michigan** were the top states by raw accident count in this sample (heavily influenced by sample composition — see note below).

⚠️ **Note on representativeness:** This 200K-row sample is randomly drawn but not necessarily geographically uniform across the full multi-year, multi-state dataset — the hotspot map shows accidents clustered in a handful of metro regions (LA, SF Bay Area, Midwest/Northeast corridor, Florida, Southeast) rather than evenly across the whole US. Patterns by time-of-day and weather are robust at this sample size; state/city-level rankings should be treated as indicative, not definitive, until run on the full dataset.

## ▶️ How to run (on the included 200K sample)
```bash
pip install pandas numpy matplotlib seaborn
python task4_accident_analysis.py
```
Run from the same folder as `us_accidents_sample.csv`.

## 🔁 Running on the full dataset (7.7M+ rows)
The script needs **zero logic changes** to run on the full file. Open `task4_accident_analysis.py` and change just these two lines near the top:
```python
INPUT_FILE = "US_Accidents_March23.csv"   # full file instead of the sample
USE_CHUNKS = True                          # safer on most machines for a 2.86GB file
```
Then run it the same way:
```bash
python task4_accident_analysis.py
```
Notes for the full run:
- It only loads 20 of the 46 columns, which keeps memory use far below the full 2.86GB file size.
- `USE_CHUNKS = True` reads the file in 500,000-row pieces instead of all at once — recommended unless your machine has 16GB+ RAM.
- It will take noticeably longer (several minutes, depending on your machine) — this is expected for 7.7M rows.
- The hotspot map automatically caps at 50,000 plotted points for rendering speed (it samples down from the cleaned data), so the script stays fast even on the full dataset.

---
*Part of the SkillCraft Technology Data Science Internship — Task 4 of 4 (final task).*
