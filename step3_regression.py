"""STEP 3: Predict delivery time (regression). Baseline first, then Random Forest."""
import pandas as pd, numpy as np, joblib, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from utils import encode

df = pd.read_csv("data/food_delivery_clean.csv")
X = encode(df)
y = df["delivery_time_min"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {"Linear Regression (baseline)": LinearRegression(),
          "Random Forest":RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42)}
results = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    results[name] = (mean_absolute_error(y_test, pred),
                     np.sqrt(mean_squared_error(y_test, pred)),
                     r2_score(y_test, pred))
print(pd.DataFrame(results, index=["MAE (min)", "RMSE (min)", "R2"]).T.round(3))

rf = models["Random Forest"]
joblib.dump({"model": rf, "columns": list(X.columns)}, "models/time_model.joblib")

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values().tail(10)
imp.plot(kind="barh", title="What drives delivery time?", figsize=(7, 4))
plt.tight_layout(); plt.savefig("images/02_time_importance.png", dpi=120)
