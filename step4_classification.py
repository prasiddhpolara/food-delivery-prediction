"""STEP 4: Predict delay risk (classification)."""
import pandas as pd, joblib, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from utils import encode

df = pd.read_csv("data/food_delivery_clean.csv")
X = encode(df)                      # NOTE: delivery_time_min is NOT in X (no data leakage)
y = df["is_delayed"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

log = LogisticRegression(max_iter=2000).fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42, class_weight="balanced").fit(X_train, y_train)

for name, m in [("Logistic Regression (baseline)", log), ("Random Forest", rf)]:
    print("=====", name, "=====")
    print(classification_report(y_test, m.predict(X_test), target_names=["On time", "Delayed"]))

ConfusionMatrixDisplay.from_estimator(rf, X_test, y_test, display_labels=["On time", "Delayed"])
plt.title("Random Forest - confusion matrix"); plt.tight_layout()
plt.savefig("images/03_confusion_matrix.png", dpi=120)
joblib.dump({"model": rf, "columns": list(X.columns)}, "models/delay_model.joblib")
