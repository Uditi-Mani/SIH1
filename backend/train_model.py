# backend/train_model.py
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Robust path to CSV: ../data/Crop_recommendation.csv
HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "..", "data", "Crop_recommendation.csv")

# 1) Load data
df = pd.read_csv(CSV_PATH)

# Expected columns in the Kaggle dataset:
# N, P, K, temperature, humidity, ph, rainfall, label
FEATURES = ["N","P","K","temperature","humidity","ph","rainfall"]
TARGET = "label"

X = df[FEATURES]
y = df[TARGET]

# 2) Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3) Train
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# 4) Evaluate
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"Accuracy: {acc:.4f}")

# 5) Save model + metadata
MODEL_PATH = os.path.join(HERE, "crop_model.pkl")
META_PATH = os.path.join(HERE, "model_meta.json")

joblib.dump(model, MODEL_PATH)
with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(
        {
            "feature_order": FEATURES,
            "classes": model.classes_.tolist(),
            "test_accuracy": acc
        },
        f,
        ensure_ascii=False,
        indent=2
    )

print(f"Saved: {MODEL_PATH}")
print(f"Saved: {META_PATH}")
