"""Shared helpers, used by training scripts AND the app (so they never disagree)."""
import pandas as pd

NUM = ["distance_km", "prep_time_min", "rider_age", "rider_rating",
       "is_rush_hour", "long_distance", "bad_conditions"]
CAT = ["traffic", "weather", "order_type"]

def add_features(df):
    df = df.copy()
    df["is_rush_hour"] = df["order_type"].isin(["Lunch", "Dinner"]).astype(int)
    df["long_distance"] = (df["distance_km"] > 8).astype(int)
    df["bad_conditions"] = ((df["traffic"] == "High") & (df["weather"] == "Rainy")).astype(int)
    return df

def encode(df, columns=None):
    """Turn a dataframe into numbers. Pass `columns` to match the training layout."""
    df = add_features(df)
    X = pd.get_dummies(df[NUM + CAT], columns=CAT)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X
