"""STEP 0b (use INSTEAD of step0): convert the Kaggle 'Food Delivery Dataset'
(by Gaurav Malik) into the column layout the rest of the project uses.

How to use:
  1. Download the dataset from Kaggle, unzip it, and copy train.csv into the data/ folder.
  2. python step0b_prepare_kaggle.py
  3. Run step1 ... step4 as before.
"""
import numpy as np, pandas as pd

PROMISED_TIME_MIN = 30   # <- YOUR delay rule: delivered in more than 30 min = "delayed". Change it if you like.

df = pd.read_csv("data/train.csv")
df.columns = df.columns.str.strip()
print("Original shape:", df.shape)
print("Original columns:", list(df.columns), "\n")

# Kaggle data has stray spaces and the text 'NaN ' instead of real blanks
for c in df.select_dtypes(include="object").columns:
    df[c] = df[c].str.strip().replace({"NaN": np.nan})

# --- 1. Target: '(min) 24' -> 24 ---
df["delivery_time_min"] = df["Time_taken(min)"].astype(str).str.extract(r"(\d+)")[0].astype(float)

# --- 2. Distance in km from the 4 latitude/longitude columns (haversine formula) ---
def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

df["distance_km"] = haversine(df["Restaurant_latitude"].abs(), df["Restaurant_longitude"].abs(),
                              df["Delivery_location_latitude"].abs(), df["Delivery_location_longitude"].abs()).round(1)
df = df[(df["distance_km"] > 0) & (df["distance_km"] < 40)]   # coordinates of 0 are data errors

# --- 3. Time helpers: '22:10' or '22:10:00' -> minutes since midnight ---
def to_minutes(s):
    t = s.astype(str).str.extract(r"(\d+):(\d+)").astype(float)
    return t[0] * 60 + t[1]

ordered, picked = to_minutes(df["Time_Orderd"]), to_minutes(df["Time_Order_picked"])
df["prep_time_min"] = (picked - ordered) % (24 * 60)          # % handles orders that pass midnight

hour = ordered // 60
df["order_type"] = pd.cut(hour, bins=[-1, 10, 15, 18, 24], labels=["Breakfast", "Lunch", "Snack", "Dinner"])
# (hours 0-10 -> Breakfast, 11-15 -> Lunch, 16-18 -> Snack, 19-23 -> Dinner)

# --- 4. Traffic and weather: tidy the names ---
df["traffic"] = df["Road_traffic_density"].replace({"Jam": "High"})
weather_col = "Weatherconditions" if "Weatherconditions" in df.columns else "Weather_conditions"
df["weather"] = (df[weather_col].str.replace("conditions ", "", regex=False)
                 .replace({"Stormy": "Rainy", "Fog": "Foggy"}))

# --- 5. Rider columns ---
df["rider_age"] = pd.to_numeric(df["Delivery_person_Age"], errors="coerce")
df["rider_rating"] = pd.to_numeric(df["Delivery_person_Ratings"], errors="coerce")
df.loc[df["rider_rating"] > 5, "rider_rating"] = np.nan        # ratings above 5 are errors

# --- 6. The promised time (the Kaggle data has none, so we choose a rule) ---
df["promised_time_min"] = PROMISED_TIME_MIN

cols = ["distance_km", "prep_time_min", "traffic", "weather", "order_type",
        "rider_age", "rider_rating", "delivery_time_min", "promised_time_min"]
out = df[cols].dropna(subset=["delivery_time_min", "prep_time_min", "order_type", "traffic", "rider_age"])
out["order_type"] = out["order_type"].astype(str)
out.to_csv("data/food_delivery_raw.csv", index=False)
print("Saved", out.shape, "-> data/food_delivery_raw.csv")
print(out.head())
