"""
predict_mixture.py
==================
Predicts which plastics are PRESENT in a mixture from a user-supplied CSV.

Unlike the single-label model, this uses:
- Sigmoid activation (independent probabilities per class)
- Multi-label output (multiple plastics can be "present" simultaneously)

Usage:
  python predict_mixture.py --csv my_sample.csv --data microplastics_ftir.csv
"""

import argparse, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REQUIRED_FEATURES = 7089  # Will be updated based on model


# ════════════════════════════════════════════════════════════════════════════
#  Model (must match training definition)
# ════════════════════════════════════════════════════════════════════════════

class ResBlock(nn.Module):
    def __init__(self, ch, k, drop=0.25):
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=p, bias=False),
            nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(drop),
            nn.Conv1d(ch, ch, k, padding=p, bias=False), nn.BatchNorm1d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.net(x) + x)


class MultiLabelCNN(nn.Module):
    def __init__(self, n_classes, drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 25, stride=2, padding=12, bias=False),
            nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 64, 9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(64), nn.GELU(),
        )
        self.res1 = ResBlock(64, 7, drop)
        self.pool1 = nn.MaxPool1d(2)
        self.res2 = ResBlock(64, 5, drop)
        self.pool2 = nn.MaxPool1d(2)
        self.res3 = ResBlock(64, 3, drop)

        self.gavg = nn.AdaptiveAvgPool1d(1)
        self.gmax = nn.AdaptiveMaxPool1d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256, bias=False), nn.BatchNorm1d(256),
            nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 64, bias=False), nn.BatchNorm1d(64),
            nn.GELU(), nn.Dropout(0.15),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.res1(x))
        x = self.pool2(self.res2(x))
        x = self.res3(x)
        return self.head(torch.cat([self.gavg(x), self.gmax(x)], dim=1))


# ════════════════════════════════════════════════════════════════════════════
#  Data loading
# ════════════════════════════════════════════════════════════════════════════

def get_training_col_medians(training_csv):
    """Compute per-column medians from training data for NaN replacement."""
    print("[INFO] Computing training column medians...")
    df = pd.read_csv(training_csv)
    feat_df = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
    X = feat_df.values.astype(np.float64)
    X = np.where(np.isinf(X), np.nan, X)
    medians = np.nanmedian(X, axis=0)
    n_features = len(medians)
    print(f"[INFO] Computed medians for {n_features} wavenumber columns")
    return medians, n_features


def load_user_csv(csv_path, col_medians, n_features=7089):
    """
    Read user's single-row CSV with absorbance values.
    Applies same NaN cleaning as training.

    Args:
        csv_path: Path to CSV file
        col_medians: Median values from training data for NaN replacement
        n_features: Expected number of features (wavenumbers)
    """
    try:
        df = pd.read_csv(csv_path, header=None)
    except Exception as e:
        raise ValueError(f"Could not read CSV: {e}")

    # Check if first row is header
    first_row = df.iloc[0]
    try:
        pd.to_numeric(first_row)
    except (ValueError, TypeError):
        print("[INFO] Detected header row — skipping")
        df = pd.read_csv(csv_path, header=0)

    if len(df) > 1:
        print(f"[WARN] CSV has {len(df)} rows — using first row only")

    row = df.iloc[0]
    spectrum = pd.to_numeric(row, errors='coerce').values.astype(np.float64)

    # Validate feature count
    if len(spectrum) != n_features:
        raise ValueError(
            f"Feature count mismatch: expected {n_features} features, "
            f"but CSV has {len(spectrum)}. Please check your CSV file."
        )

    # Clean using training medians
    spectrum = np.where(np.isinf(spectrum), np.nan, spectrum)
    nan_count = np.isnan(spectrum).sum()
    if nan_count > 0:
        print(f"[INFO] Replacing {nan_count} NaN values using training medians")
        spectrum = np.where(np.isnan(spectrum), col_medians, spectrum)

    spectrum = spectrum.astype(np.float32)
    print(f"[INFO] Spectrum loaded: {len(spectrum)} features")

    return spectrum


# ════════════════════════════════════════════════════════════════════════════
#  Prediction
# ════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def predict(model, spectrum, scaler, class_names, threshold=0.5):
    """Predict which plastics are present."""
    x = scaler.transform(spectrum.reshape(1, -1)).astype(np.float32)
    x = np.clip(x, -10, 10)

    xt = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    out = model(xt)
    probs = torch.sigmoid(out).cpu().numpy()[0]

    results = []
    for name, prob in zip(class_names, probs):
        present = prob >= threshold
        results.append({
            'name': name,
            'probability': prob,
            'present': present
        })

    results.sort(key=lambda x: x['probability'], reverse=True)

    return results, probs


def plot_composition(results, csv_name, save_path):
    """Plot detection results with clear PRESENT/ABSENT distinction."""
    names = [r['name'].split()[0] for r in results]
    probs = [r['probability'] * 100 for r in results]
    present = [r['present'] for r in results]

    # Color: green for present, gray for absent
    colors = ['#4ade80' if p else '#444' for p in present]

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.75)))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#111")

    edgecolors = ['#2d5a27' if p else '#333' for p in present]
    bars = ax.barh(range(len(names)), probs, color=colors,
                   edgecolor=edgecolors,
                   height=0.6)

    # Add percentage labels
    for i, (bar, prob) in enumerate(zip(bars, probs)):
        color = "white" if present[i] else "#888"
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{prob:.1f}%", va="center", color=color, fontsize=10)

    # Add threshold line
    ax.axvline(x=50, color='#ff6b6b', linestyle='--', linewidth=1.5,
               label='Detection threshold (50%)')

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Probability (%)", color="white")
    ax.set_title(f"Plastic Detection Results\nInput: {os.path.basename(csv_name)}",
                 color="white", fontsize=12)
    ax.tick_params(colors="white")
    ax.set_xlim(0, 105)
    ax.legend(facecolor="#222", labelcolor="white")

    for s in ax.spines.values():
        s.set_edgecolor("#333")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    print(f"[INFO] Chart saved: {save_path}")
    plt.close()


def print_results(results, threshold=0.5):
    """Print clear detection results."""
    print("\n" + "=" * 65)
    print("  PLASTIC DETECTION RESULTS — MIXTURE ANALYSIS")
    print("=" * 65)

    present_count = 0
    present_names = []

    for r in results:
        status = "PRESENT ✓" if r['present'] else "absent"
        bar_len = int(r['probability'] * 40)
        bar = "█" * bar_len
        marker = "●" if r['present'] else "○"

        # Highlight present plastics
        if r['present']:
            print(f"  {marker} \033[92m{r['name']:<38s}\033[0m {r['probability']*100:6.2f}%  [{status}]")
            present_count += 1
            present_names.append(r['name'].split()[0])
        else:
            print(f"  {marker} {r['name']:<38s} {r['probability']*100:6.2f}%  [{status}]")

    print("=" * 65)

    if present_count > 0:
        print(f"\n  📦 DETECTED: {present_count} plastic(s) PRESENT")
        print(f"     → {', '.join(present_names)}")
    else:
        print(f"\n  ⚠ No plastics detected above {threshold*100:.0f}% threshold")
        print("     (Sample may be unknown material or low quality)")

    print("=" * 65)


# ════════════════════════════════════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True,
                    help="Path to your single-row FTIR CSV file")
    ap.add_argument("--data", required=True,
                    help="Path to microplastics_ftir.csv (for column medians)")
    ap.add_argument("--model", default="outputs_mixture/mixture_cnn.pt")
    ap.add_argument("--scaler", default="outputs_mixture/mixture_scaler.pkl")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Detection threshold (default: use model's trained threshold)")
    ap.add_argument("--out", default="outputs_mixture/mixture_result.png")
    args = ap.parse_args()

    # Load model
    print(f"[INFO] Loading mixture detection model from {args.model}")
    ckpt = torch.load(args.model, map_location=DEVICE)

    class_names = ckpt["class_names"]
    n_classes = ckpt["n_classes"]
    # Use command-line threshold if provided, otherwise use model's trained threshold
    threshold = args.threshold if args.threshold is not None else ckpt.get("threshold", 0.5)

    model = MultiLabelCNN(n_classes, ckpt["dropout"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    scaler = joblib.load(args.scaler)

    # Get expected feature count from checkpoint or use default
    n_features = ckpt.get("n_features", 7089)
    print(f"[INFO] Model ready — detects: {', '.join([c.split()[0] for c in class_names])}")
    print(f"[INFO] Detection threshold: {threshold*100:.0f}%")
    print(f"[INFO] Expected features: {n_features}")

    # Get training column medians and feature count
    col_medians, data_features = get_training_col_medians(args.data)

    # Use model's feature count if not specified in checkpoint
    if n_features == 7089:
        n_features = data_features

    # Load user spectrum
    print(f"\n[INFO] Reading CSV: {args.csv}")
    spectrum = load_user_csv(args.csv, col_medians, n_features)

    # Predict
    results, probs = predict(model, spectrum, scaler, class_names, threshold)

    # Print results
    print_results(results, threshold)

    # Plot
    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)
    plot_composition(results, args.csv, args.out)


if __name__ == "__main__":
    main()
