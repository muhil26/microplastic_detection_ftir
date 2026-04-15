"""
Generate a test mixture spectrum and run prediction.
This creates a synthetic mixture of known plastics to verify the model works.
"""

import numpy as np
import pandas as pd
import subprocess
import os

# Load training data
print("[INFO] Loading training data...")
df = pd.read_csv("microplastics_ftir.csv")
id_col = df.columns[0]
raw = df[id_col].astype(str)
nums = raw.str.extract(r'^(\d+)\s*-').astype(int)[0].values

feat_df = df.iloc[:, 1:]
feat_df = feat_df.apply(pd.to_numeric, errors='coerce')
X = feat_df.values.astype(np.float64)

# Clean NaN/Inf
X = np.where(np.isinf(X), np.nan, X)
col_median = np.nanmedian(X, axis=0)
X = np.where(np.isnan(X), col_median, X)
X = X.astype(np.float32)

print(f"[INFO] Data shape: {X.shape}")

# Get spectra by class
class_ids = sorted(set(nums.tolist()))
old2new = {o: n for n, o in enumerate(class_ids)}
y = np.array([old2new[v] for v in nums], dtype=np.int64)

spectra_by_class = {}
for cls in class_ids:
    mask = (nums == cls)
    spectra_by_class[cls] = X[mask]

print(f"[INFO] Classes: {len(class_ids)}")
for i, cls in enumerate(class_ids[:6]):
    print(f"       [{i}] Class {cls}: {len(spectra_by_class[cls])} samples")
print("       ...")

# Create synthetic mixture (2-3 plastics)
print("\n[INFO] Creating test mixture...")
np.random.seed(42)

# Select 2-3 random classes
selected_classes = np.random.choice(class_ids, size=3, replace=False)
print(f"[INFO] Mixing classes: {selected_classes}")

# Generate weights that sum to 1
weights = np.random.dirichlet(np.ones(len(selected_classes)))
print(f"[INFO] Weights: {dict(zip(selected_classes, [f'{w:.2f}' for w in weights]))}")

# Pick random spectrum from each class and combine
mixture = np.zeros(X.shape[1])
true_composition = []

for cls, weight in zip(selected_classes, weights):
    spectra = spectra_by_class[cls]
    idx = np.random.randint(len(spectra))
    mixture += weight * spectra[idx]

    # Get class name
    sample_row = df.iloc[np.where(nums == cls)[0][0]]
    name = sample_row[id_col].split(" - ")[-1].split()[0][:35]
    true_composition.append(f"{name} ({weight*100:.1f}%)")

# Add small noise
mixture += np.random.normal(0, 0.001, mixture.shape)

print(f"\n[INFO] TRUE COMPOSITION:")
for comp in true_composition:
    print(f"       - {comp}")

# Save as CSV (single row, absorbance values only)
test_csv = "test_mixture_sample.csv"
pd.DataFrame([mixture]).to_csv(test_csv, index=False, header=False)
print(f"\n[INFO] Test spectrum saved to: {test_csv}")

# Run prediction
print("\n" + "=" * 60)
print("RUNNING PREDICTION")
print("=" * 60)

cmd = [
    "python", "predict_mixture.py",
    "--csv", test_csv,
    "--data", "microplastics_ftir.csv",
    "--model", "outputs_mixture/mixture_cnn.pt",
    "--scaler", "outputs_mixture/mixture_scaler.pkl",
    "--out", "test_mixture_result.png"
]

subprocess.run(cmd)

print(f"\n[INFO] Results chart saved to: test_mixture_result.png")
print("\n[INFO] Compare the DETECTED plastics with TRUE COMPOSITION above")
