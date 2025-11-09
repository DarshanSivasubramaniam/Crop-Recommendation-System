import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, balanced_accuracy_score
import pickle
import os
import warnings

warnings.filterwarnings("ignore")

print("🚀 Starting improved training script...")

# Check if dataset exists
dataset_path = 'data/Crop_recommendation.csv'
if not os.path.exists(dataset_path):
    print(f"❌ ERROR: Dataset not found at {dataset_path}")
    exit(1)

print("📂 Loading dataset (with encoding fallback)...")
# Try reading with utf-8 then cp1252
try:
    data = pd.read_csv(dataset_path)
except UnicodeDecodeError:
    data = pd.read_csv(dataset_path, encoding='cp1252')

print(f"✅ Dataset loaded successfully! Shape: {data.shape}")

if 'label' not in data.columns:
    print("❌ ERROR: Dataset must contain a 'label' column")
    exit(1)

# Quick data sanity checks
print("🔎 Data preview:")
print(data.head())

# Ensure feature columns are numeric
feature_cols = [c for c in data.columns if c != 'label']
non_numeric = [c for c in feature_cols if not np.issubdtype(data[c].dtype, np.number)]
if non_numeric:
    print(f"ℹ️ Non-numeric feature columns detected: {non_numeric}. Attempting to coerce to numeric.")
    for c in non_numeric:
        data[c] = pd.to_numeric(data[c], errors='coerce')
    # drop rows with NaNs in features
    before = len(data)
    data = data.dropna(subset=feature_cols)
    after = len(data)
    print(f"Dropped {before-after} rows with non-convertible feature values.")

X = data[feature_cols]
y = data['label']

# Use stratified split to preserve class distribution
print("🧠 Splitting data (stratified)...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

# Use a small grid search for RandomForest hyperparameters
print("🌲 Running GridSearchCV for RandomForest (small grid)...")
param_grid = {
    'n_estimators': [100, 300],
    'max_depth': [None, 10, 20],
    'class_weight': [None, 'balanced_subsample']
}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
rf = RandomForestClassifier(random_state=42)
gs = GridSearchCV(rf, param_grid, cv=cv, scoring='balanced_accuracy', n_jobs=-1, verbose=1)

gs.fit(X_train, y_train)

best = gs.best_estimator_
print(f"✅ Best params: {gs.best_params_}")

# Evaluate on test set
print("📊 Evaluating best model on test set...")
y_pred = best.predict(X_test)
acc = accuracy_score(y_test, y_pred)
bal_acc = balanced_accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc*100:.2f}%")
print(f"Balanced accuracy: {bal_acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs('models', exist_ok=True)
model_path = 'models/crop_model.pkl'
with open(model_path, 'wb') as f:
    pickle.dump(best, f)
print(f"💾 Model saved to {model_path}")
print("🎉 Done!")
