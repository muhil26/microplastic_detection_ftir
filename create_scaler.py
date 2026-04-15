"""Create scaler from training data for the existing model."""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import torch

# Load model to get expected feature count
ckpt = torch.load('outputs_mixture/mixture_cnn.pt')
n_features = ckpt.get('n_features', 7089)
class_names = ckpt['class_names']
print(f"[INFO] Model expects {n_features} features")
print(f"[INFO] Classes: {[c.split()[0] for c in class_names]}")

# Load training data
df = pd.read_csv('microplastics_ftir.csv')
feat_df = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
X = feat_df.values.astype(np.float64)

# Clean
X = np.where(np.isinf(X), np.nan, X)
col_median = np.nanmedian(X, axis=0)
X = np.where(np.isnan(X), col_median, X)

# Keep only first n_features columns if needed
if X.shape[1] > n_features:
    X = X[:, :n_features]
    print(f"[INFO] Trimmed to {n_features} features")

# Fit scaler
scaler = StandardScaler()
scaler.fit(X.astype(np.float32))

# Save
joblib.dump(scaler, 'outputs_mixture/mixture_scaler.pkl')
print(f"[INFO] Scaler saved: outputs_mixture/mixture_scaler.pkl")
print(f"[INFO] Scaler shape: {scaler.mean_.shape}")
