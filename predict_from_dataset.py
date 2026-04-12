"""
predict_from_dataset.py — fixed
================================
Loads the full dataset, cleans it the SAME way as training,
then predicts on a selected row. This guarantees the scaler
transforms match what the model expects.

Usage:
  python predict_from_dataset.py --data microplastics_ftir.csv --name LDPE
  python predict_from_dataset.py --data microplastics_ftir.csv --name PET
  python predict_from_dataset.py --data microplastics_ftir.csv --row 500
  python predict_from_dataset.py --data microplastics_ftir.csv          # random
  python predict_from_dataset.py --data microplastics_ftir.csv --list   # show classes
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


# ── Load full dataset with IDENTICAL cleaning as training ─────────────────────
def load_full_dataset(path, min_samples=1000):
    """
    Loads and cleans the ENTIRE dataset the same way microplastics_cnn.py does.
    Returns X (cleaned, float32), y (int labels), class_names, raw labels, class_nums.
    """
    df     = pd.read_csv(path)
    id_col = df.columns[0]
    raw    = df[id_col].astype(str)
    nums   = raw.str.extract(r'^(\d+)\s*-').astype(int)[0].values

    name_map = {}
    for r, n in zip(raw, nums):
        if n not in name_map:
            name_map[n] = r.split(" - ", 1)[-1].strip()[:35]

    # ── EXACT same cleaning as training ──────────────────────────────────────
    feat_df = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
    X_all   = feat_df.values.astype(np.float64)
    X_all   = np.where(np.isinf(X_all), np.nan, X_all)

    # Column medians computed across THE FULL DATASET (same as training)
    col_med  = np.nanmedian(X_all, axis=0)
    nan_mask = np.isnan(X_all)
    X_all[nan_mask] = np.take(col_med, np.where(nan_mask)[1])
    X_all = X_all.astype(np.float32)

    # Filter to trained classes only
    counts  = Counter(nums.tolist())
    keep    = sorted([c for c, n in counts.items() if n >= min_samples])
    mask    = np.isin(nums, keep)
    X       = X_all[mask]
    y_raw   = nums[mask]
    raw_kept = raw.values[mask]
    nums_kept = nums[mask]

    old2new     = {o: n for n, o in enumerate(keep)}
    y           = np.array([old2new[v] for v in y_raw], dtype=np.int64)
    class_names = [name_map[o] for o in keep]

    return X, y, class_names, raw_kept, nums_kept


# ── Predict ───────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(model, spectrum_cleaned, scaler, class_names):
    """spectrum_cleaned is already NaN-free float32 — just scale and predict."""
    x = scaler.transform(spectrum_cleaned.reshape(1, -1)).astype(np.float32)
    x = np.clip(x, -10, 10)

    xt    = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    probs = F.softmax(model(xt), dim=1).cpu().numpy()[0]

    results = dict(sorted(zip(class_names, probs.tolist()),
                           key=lambda t: t[1], reverse=True))

    print("\n" + "═" * 60)
    print("  MICROPLASTIC COMPOSITION ESTIMATE")
    print("═" * 60)
    for name, pct in results.items():
        bar = "█" * int(pct * 45)
        print(f"  {name:<40s} {pct*100:6.2f}%  {bar}")
    print("═" * 60)

    top_name, top_pct = list(results.items())[0]
    print(f"\n  Prediction : {top_name}")
    print(f"  Confidence : {top_pct*100:.2f}%")
    return results


# ── Plot ──────────────────────────────────────────────────────────────────────
def plot_composition(comp, true_label, save_path):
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
    ax.set_title(f"Composition Estimate\nTrue label: {true_label}",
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
    ap.add_argument("--data",   required=True)
    ap.add_argument("--model",  default="outputs/microplastic_cnn.pt")
    ap.add_argument("--scaler", default="outputs/scaler.pkl")
    ap.add_argument("--name",   default=None,
                    help="Partial class name, e.g. LDPE, PET, PP")
    ap.add_argument("--row",    type=int, default=None,
                    help="Row index within the FILTERED dataset (0-based)")
    ap.add_argument("--list",   action="store_true",
                    help="List available classes and exit")
    ap.add_argument("--out",    default="outputs/composition_result.png")
    args = ap.parse_args()

    # Load model
    ckpt        = torch.load(args.model, map_location=DEVICE)
    class_names = ckpt["class_names"]
    model       = MicroplasticCNN(ckpt["n_classes"], ckpt["dropout"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    scaler = joblib.load(args.scaler)
    print(f"[INFO] Model loaded — {len(class_names)} classes")

    # Load full dataset with same cleaning as training
    print(f"[INFO] Loading and cleaning dataset (this ensures correct scaling)...")
    X, y, cls_names, raw_labels, nums = load_full_dataset(args.data)
    print(f"[INFO] {len(y)} samples available across {len(cls_names)} classes")

    if args.list:
        print(f"\n{'Class':<42} {'Count':>6}  {'Indices'}")
        print("─" * 65)
        for i, name in enumerate(cls_names):
            idxs = np.where(y == i)[0]
            print(f"  [{i}] {name:<40} {len(idxs):>6}  rows {idxs[0]}–{idxs[-1]}")
        return

    # Select sample
    if args.name:
        # Search within class_names (exact trained classes)
        matches = [i for i, cn in enumerate(cls_names)
                   if args.name.lower() in cn.lower()]
        if not matches:
            print(f"[ERROR] '{args.name}' not found. Available: {cls_names}")
            return
        cls_idx  = matches[0]
        pool     = np.where(y == cls_idx)[0]
        sel      = np.random.choice(pool)
        true_lbl = raw_labels[sel]
        print(f"[INFO] Selected sample from class [{cls_idx}] {cls_names[cls_idx]}")
        print(f"[INFO] Raw label: {true_lbl}")

    elif args.row is not None:
        sel      = args.row
        true_lbl = raw_labels[sel]
        print(f"[INFO] Selected row {sel}: {true_lbl}")

    else:
        sel      = np.random.randint(len(X))
        true_lbl = raw_labels[sel]
        print(f"[INFO] Random sample row {sel}: {true_lbl}")

    # Predict using already-cleaned spectrum
    spectrum = X[sel]
    results  = predict(model, spectrum, scaler, class_names)

    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)
    plot_composition(results, true_lbl, args.out)


if __name__ == "__main__":
    main()
