import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, balanced_accuracy_score
import pickle
import os
import hashlib
import json
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

print("🚀 Starting improved training script (with metadata)...")

# Check if dataset exists
dataset_path = 'data/crop_recommendation_4500.csv'
if not os.path.exists(dataset_path):
    print(f"❌ ERROR: Dataset not found at {dataset_path}")
    exit(1)

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

print("📂 Loading dataset (with encoding fallback)...")
try:
    data = pd.read_csv(dataset_path)
except UnicodeDecodeError:
    data = pd.read_csv(dataset_path, encoding='cp1252')

print(f"✅ Dataset loaded successfully! Shape: {data.shape}")

if 'label' not in data.columns:
    print("❌ ERROR: Dataset must contain a 'label' column")
    exit(1)

# Basic sanity checks
feature_cols = [c for c in data.columns if c != 'label']
for c in feature_cols:
    if not np.issubdtype(data[c].dtype, np.number):
        data[c] = pd.to_numeric(data[c], errors='coerce')

before = len(data)
data = data.dropna(subset=feature_cols)
after = len(data)
if before != after:
    print(f"⚠️ Dropped {before-after} rows with non-numeric feature values")

X = data[feature_cols]
y = data['label']

print("🧠 Splitting data (stratified)...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

# Create a pipeline with scaling and RandomForest
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(random_state=42))
])

# Small GridSearch for RandomForest
print("🌲 Running GridSearchCV (small grid) for RandomForest...")
param_grid = {
    'rf__n_estimators': [100, 300],
    'rf__max_depth': [None, 10, 20],
    'rf__min_samples_split': [2, 5],
    'rf__min_samples_leaf': [1, 2],
    'rf__class_weight': ['balanced', 'balanced_subsample']
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
gs = GridSearchCV(pipeline, param_grid, cv=cv, scoring='balanced_accuracy', n_jobs=-1, verbose=1)

gs.fit(X_train, y_train)
best = gs.best_estimator_
print(f"✅ Best params: {gs.best_params_}")

# Evaluate
print("📊 Evaluating best model on test set...")
y_pred = best.predict(X_test)
acc = accuracy_score(y_test, y_pred)
bal_acc = balanced_accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc*100:.2f}%")
print(f"Balanced accuracy: {bal_acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model and metadata
os.makedirs('models', exist_ok=True)
model_path = 'models/crop_model.pkl'
with open(model_path, 'wb') as f:
    pickle.dump(best, f)

metadata = {
    'trained_at': datetime.utcnow().isoformat() + 'Z',
    'dataset_path': dataset_path,
    'dataset_sha256': file_sha256(dataset_path),
    'n_rows': len(data),
    'n_classes': int(y.nunique()),
    'best_params': gs.best_params_,
    'accuracy': float(acc),
    'balanced_accuracy': float(bal_acc)
}
meta_path = 'models/metadata.json'
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2)

print(f"💾 Model saved to {model_path}")
print(f"💾 Metadata saved to {meta_path}")
print("🎉 Done!")
