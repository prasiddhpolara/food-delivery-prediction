"""STEP 1: Look at the data before touching it."""
import pandas as pd, matplotlib.pyplot as plt, seaborn as sns

df = pd.read_csv("data/food_delivery_raw.csv")
print(df.head(), "\n")
print(df.info(), "\n")
print("Missing values:\n", df.isnull().sum(), "\n")
print("Duplicates:", df.duplicated().sum(), "\n")
print(df.describe().round(2))

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
sns.histplot(df["delivery_time_min"], kde=True, ax=ax[0]); ax[0].set_title("Delivery time")
sns.scatterplot(data=df, x="distance_km", y="delivery_time_min", alpha=.3, ax=ax[1]); ax[1].set_title("Distance vs time")
sns.boxplot(data=df, x="traffic", y="delivery_time_min", order=["Low", "Medium", "High"], ax=ax[2]); ax[2].set_title("Traffic vs time")
plt.tight_layout(); plt.savefig("images/01_eda.png", dpi=120)
print("\nSaved images/01_eda.png")
