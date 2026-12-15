"""STEP 2: Clean the data."""
import pandas as pd

df = pd.read_csv("data/food_delivery_raw.csv")
print("Before:", df.shape)

df = df.drop_duplicates()
df["rider_rating"] = df["rider_rating"].fillna(df["rider_rating"].median())
df["weather"] = df["weather"].fillna(df["weather"].mode()[0])
df = df[(df["delivery_time_min"] > 5) & (df["delivery_time_min"] < 120)]  # remove impossible values

# THE DELAY RULE (write this in your README!):
# an order is "delayed" if it arrived later than the time we promised the customer
df["is_delayed"] = (df["delivery_time_min"] > df["promised_time_min"]).astype(int)

print("After:", df.shape)
print("Delay rate: {:.1%}".format(df["is_delayed"].mean()))
df.to_csv("data/food_delivery_clean.csv", index=False)
