"""
predict_unknown.py
==================
Predicts the microplastic type from a user-supplied CSV file.

The CSV must contain ONE row of absorbance values with exactly 7089 columns
(same wavenumber order as training data). No header, no Sample_ID column.

The script loads the full training dataset to compute the same column medians
used during training, then applies the saved scaler — guaranteeing the input
is scaled identically to how the model was trained.

Usage:
  python predict_unknown.py --csv my_sample.csv --data microplastics_ftir.csv
"""

import argparse, os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.nn as nn
from collections import Counter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REQUIRED_FEATURES = 7089


# ── Model (identical to training) ────────────────────────────────────────────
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
    def forward(self, x): return self.act(self.net(x) + x)

class MicroplasticCNN(nn.Module):
    def __init__(self, n_classes, drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 25, stride=2, padding=12, bias=False), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 15, stride=2, padding=7,  bias=False), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 64, 9,  stride=2, padding=4,  bias=False), nn.BatchNorm1d(64), nn.GELU(),
        )
        self.res1 = ResBlock(64,7,0.25); self.pool1 = nn.MaxPool1d(2)
        self.res2 = ResBlock(64,5,0.25); self.pool2 = nn.MaxPool1d(2)
        self.res3 = ResBlock(64,3,0.25)
        self.gavg = nn.AdaptiveAvgPool1d(1); self.gmax = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128,256,bias=False), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256,64, bias=False), nn.BatchNorm1d(64),  nn.GELU(), nn.Dropout(0.15),
            nn.Linear(64, n_classes),
        )
    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.res1(x))
        x = self.pool2(self.res2(x))
        x = self.res3(x)
        return self.head(torch.cat([self.gavg(x), self.gmax(x)], 1))


# ── Compute training column medians from full dataset ─────────────────────────
def get_training_col_medians(training_csv):
    """
    Loads the full training CSV and computes per-column medians — the same
    values used when NaN values were replaced during training.
    """
    print("[INFO] Computing training column medians for NaN replacement...")
    df      = pd.read_csv(training_csv)
    feat_df = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
    X       = feat_df.values.astype(np.float64)
    X       = np.where(np.isinf(X), np.nan, X)
    medians = np.nanmedian(X, axis=0)
    print(f"[INFO] Computed medians for {len(medians)} wavenumber columns")
    return medians


# ── Load and clean the user's CSV ─────────────────────────────────────────────
def load_user_csv(csv_path, col_medians):
    """
    Reads the user's single-row CSV.
    Accepts:
      - A CSV with no header (pure numbers)
      - A CSV with a single header row (will be ignored)
      - Multiple rows (first row used, rest ignored with a warning)
    Applies the same NaN cleaning as training using training column medians.
    """
    # Try reading without header first
    try:
        df = pd.read_csv(csv_path, header=None)
    except Exception as e:
        raise ValueError(f"Could not read CSV: {e}")

    # If first row looks like a header (non-numeric), skip it
    first_row = df.iloc[0]
    try:
        pd.to_numeric(first_row)
    except (ValueError, TypeError):
        print("[INFO] Detected header row — skipping it")
        df = pd.read_csv(csv_path, header=0)

    if len(df) > 1:
        print(f"[WARN] CSV has {len(df)} rows — using only the first row")

    row = df.iloc[0]
    spectrum = pd.to_numeric(row, errors='coerce').values.astype(np.float64)

    # Validate feature count
    if len(spectrum) != REQUIRED_FEATURES:
        raise ValueError(
            f"Your CSV has {len(spectrum)} values but the model expects "
            f"{REQUIRED_FEATURES}.\n"
            f"Make sure you export all wavenumber columns with no Sample_ID column."
        )

    # Clean using training medians (not per-row median)
    spectrum = np.where(np.isinf(spectrum), np.nan, spectrum)
    nan_count = np.isnan(spectrum).sum()
    if nan_count > 0:
        print(f"[INFO] Replacing {nan_count} NaN/missing values using training medians")
        spectrum = np.where(np.isnan(spectrum), col_medians, spectrum)

    spectrum = spectrum.astype(np.float32)

    print(f"[INFO] Spectrum loaded: {len(spectrum)} features  "
          f"(range [{spectrum.min():.4f}, {spectrum.max():.4f}])")
    return spectrum


# ── Predict ───────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(model, spectrum, scaler, class_names):
    x = scaler.transform(spectrum.reshape(1, -1)).astype(np.float32)
    x = np.clip(x, -10, 10)

    xt    = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    probs = F.softmax(model(xt), dim=1).cpu().numpy()[0]

    results = dict(sorted(zip(class_names, probs.tolist()),
                           key=lambda t: t[1], reverse=True))

    print("\n" + "═" * 62)
    print("  MICROPLASTIC COMPOSITION ESTIMATE  (unknown sample)")
    print("═" * 62)
    for name, pct in results.items():
        bar = "█" * int(pct * 45)
        print(f"  {name:<40s} {pct*100:6.2f}%  {bar}")
    print("═" * 62)

    top_name, top_pct = list(results.items())[0]
    conf_level = "high" if top_pct > 0.85 else ("medium" if top_pct > 0.60 else "low")

    print(f"\n  Predicted plastic : {top_name}")
    print(f"  Confidence        : {top_pct*100:.2f}%  [{conf_level}]")

    if conf_level == "low":
        print("\n  [!] Low confidence — the sample may be:")
        print("      • A plastic type not in the 6 trained classes")
        print("      • A mixed or contaminated sample")
        print("      • Scanned at different conditions than training data")

    return results


# ── Plot ──────────────────────────────────────────────────────────────────────
def plot_composition(comp, csv_name, save_path):
    items  = sorted(comp.items(), key=lambda t: t[1])
    names  = [i[0] for i in items]
    values = [i[1] * 100 for i in items]
    mx     = max(values) if max(values) > 0 else 1

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.75)))
    fig.patch.set_facecolor("#0d0d0d"); ax.set_facecolor("#111")
    colors = [plt.cm.plasma(v / mx) for v in values]
    bars   = ax.barh(names, values, color=colors, edgecolor="#333", height=0.55)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%", va="center", color="white", fontsize=10)
    ax.set_xlabel("Confidence (%)", color="white")
    ax.set_title(f"Composition Estimate\nInput: {os.path.basename(csv_name)}",
                 color="white", fontsize=12)
    ax.tick_params(colors="white"); ax.set_xlim(0, mx * 1.22)
    for s in ax.spines.values(): s.set_edgecolor("#333")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    print(f"\n[INFO] Chart saved: {save_path}")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv",    required=True,
                    help="Path to your single-row FTIR CSV file")
    ap.add_argument("--data",   required=True,
                    help="Path to microplastics_ftir.csv (training dataset)")
    ap.add_argument("--model",  default="outputs/microplastic_cnn.pt")
    ap.add_argument("--scaler", default="outputs/scaler.pkl")
    ap.add_argument("--out",    default="outputs/composition_unknown.png")
    args = ap.parse_args()

    # Load model
    print(f"[INFO] Loading model from {args.model}")
    ckpt        = torch.load(args.model, map_location=DEVICE)
    class_names = ckpt["class_names"]
    model       = MicroplasticCNN(ckpt["n_classes"], ckpt["dropout"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    scaler = joblib.load(args.scaler)
    print(f"[INFO] Model ready — classifies: {', '.join([c.split()[0] for c in class_names])}")

    # Get training column medians for correct NaN replacement
    col_medians = get_training_col_medians(args.data)

    # Load and clean user's spectrum
    print(f"\n[INFO] Reading your CSV: {args.csv}")
    spectrum = load_user_csv(args.csv, col_medians)

    # Predict
    results = predict(model, spectrum, scaler, class_names)

    # Plot
    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)
    plot_composition(results, args.csv, args.out)


if __name__ == "__main__":
    main()
