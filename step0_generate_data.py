"""STEP 0: Make a practice dataset so you can start today.
Later, swap it for a real Kaggle 'food delivery time' CSV and rename the columns."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
n = 3000
df = pd.DataFrame({
    "distance_km": rng.uniform(0.5, 15, n).round(1),
    "prep_time_min": rng.integers(5, 30, n),
    "traffic": rng.choice(["Low", "Medium", "High"], n, p=[.3, .45, .25]),
    "weather": rng.choice(["Sunny", "Cloudy", "Rainy", "Foggy"], n, p=[.4, .3, .2, .1]),
    "order_type": rng.choice(["Breakfast", "Lunch", "Snack", "Dinner"], n, p=[.15, .3, .2, .35]),
    "rider_age": rng.integers(20, 45, n),
    "rider_rating": rng.uniform(3.5, 5.0, n).round(1),
})

traffic_extra = df["traffic"].map({"Low": 0, "Medium": 4, "High": 9})
weather_extra = df["weather"].map({"Sunny": 0, "Cloudy": 1, "Foggy": 3, "Rainy": 5})
dinner_extra = (df["order_type"] == "Dinner") * 3
base = df["prep_time_min"] + df["distance_km"] * 2.5

df["delivery_time_min"] = (base + traffic_extra + weather_extra + dinner_extra
                           - (df["rider_rating"] - 4) * 2
                           + rng.normal(0, 3, n)).round().clip(lower=10)
# the time the app PROMISED the customer (a simple estimate + buffer)
df["promised_time_min"] = (base + 10).round()

# make the data messy on purpose, like real data
df.loc[rng.choice(n, 90, replace=False), "rider_rating"] = np.nan
df.loc[rng.choice(n, 60, replace=False), "weather"] = np.nan
df = pd.concat([df, df.sample(15, random_state=1)])  # a few duplicate rows

df.to_csv("data/food_delivery_raw.csv", index=False)
print("Saved", df.shape, "-> data/food_delivery_raw.csv")
