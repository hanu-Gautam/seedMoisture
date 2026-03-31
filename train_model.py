"""
Wheat Seed Quality - ML Model Training Script
==============================================
Trains a Random Forest classifier on the wheat_seed_quality_dataset.csv
and saves:
  - model/rf_model.joblib       : trained classifier
  - model/scaler.joblib         : StandardScaler
  - model/label_encoder.joblib  : LabelEncoder
  - model/feature_names.joblib  : list of feature names

Moisture Quality Thresholds (research-backed):
  Good       : 7% – 13.9%
  Borderline : 14% – 17%
  Poor       : > 17%
"""

import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, roc_auc_score)
from sklearn.pipeline import Pipeline

# ── Config ───────────────────────────────────────────────────────────────────
DATA_PATH = "wheat_seed_quality_dataset.csv"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)

FEATURES = ["attenuation_db", "signal_strength", "frequency_mhz",
            "temperature_c", "moisture_percent"]
TARGET   = "quality_label"
SEED     = 42

# ── Load Data ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("  WHEAT SEED QUALITY — MODEL TRAINING")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n✅ Loaded {len(df)} rows from '{DATA_PATH}'")
print(f"\nClass distribution:\n{df[TARGET].value_counts()}\n")

# ── Preprocessing ─────────────────────────────────────────────────────────────
X = df[FEATURES].values
y_raw = df[TARGET].values

le = LabelEncoder()
y = le.fit_transform(y_raw)          # Borderline=0, Good=1, Poor=2
print(f"Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Train ─────────────────────────────────────────────────────────────────────
print("\nTraining Random Forest …")
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=SEED,
    class_weight="balanced",
    n_jobs=-1
)
rf.fit(X_train_sc, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred = rf.predict(X_test_sc)
acc    = accuracy_score(y_test, y_pred)
print(f"\n📊 Test Accuracy : {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_scores = cross_val_score(rf, X_train_sc, y_train, cv=cv, scoring="accuracy")
print(f"CV Accuracy : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix — Wheat Seed Quality")
plt.ylabel("Actual"); plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=150)
plt.close()
print("Saved → plots/confusion_matrix.png")

# Feature importance
importances = rf.feature_importances_
fi_df = pd.DataFrame({"feature": FEATURES, "importance": importances})\
          .sort_values("importance", ascending=False)
print(f"\nFeature Importances:\n{fi_df.to_string(index=False)}")

plt.figure(figsize=(7, 4))
sns.barplot(x="importance", y="feature", data=fi_df, palette="viridis")
plt.title("Feature Importances")
plt.tight_layout()
plt.savefig("plots/feature_importance.png", dpi=150)
plt.close()
print("Saved → plots/feature_importance.png")

# ── Moisture distribution plot ────────────────────────────────────────────────
plt.figure(figsize=(9, 5))
colors = {"Good": "#2ECC71", "Borderline": "#F39C12", "Poor": "#E74C3C"}
for label, grp in df.groupby(TARGET):
    plt.hist(grp["moisture_percent"], bins=30, alpha=0.65,
             label=label, color=colors.get(label, "grey"))
plt.axvline(7,   color="#2ECC71", linestyle="--", linewidth=1.5, label="Min Good (7%)")
plt.axvline(14,  color="#F39C12", linestyle="--", linewidth=1.5, label="Borderline (14%)")
plt.axvline(17,  color="#E74C3C", linestyle="--", linewidth=1.5, label="Poor threshold (17%)")
plt.xlabel("Moisture (%)")
plt.ylabel("Count")
plt.title("Moisture Distribution by Quality Label")
plt.legend()
plt.tight_layout()
plt.savefig("plots/moisture_distribution.png", dpi=150)
plt.close()
print("Saved → plots/moisture_distribution.png")

# ── Save artefacts ────────────────────────────────────────────────────────────
joblib.dump(rf,      os.path.join(MODEL_DIR, "rf_model.joblib"))
joblib.dump(scaler,  os.path.join(MODEL_DIR, "scaler.joblib"))
joblib.dump(le,      os.path.join(MODEL_DIR, "label_encoder.joblib"))
joblib.dump(FEATURES,os.path.join(MODEL_DIR, "feature_names.joblib"))

print("\n✅ Model artefacts saved to ./model/")
print("   rf_model.joblib | scaler.joblib | label_encoder.joblib | feature_names.joblib")
print("\n🎉 Training complete!\n")
