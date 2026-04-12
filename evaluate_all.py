"""
evaluate_all.py — fixed
========================
Tests the model on N random samples from each of the 6 trained classes.
Uses the EXACT same data loading + filtering as training so labels always match.

Usage:
  python evaluate_all.py --data microplastics_ftir.csv
  python evaluate_all.py --data microplastics_ftir.csv --n_per_class 50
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

# ── Model (must match training exactly) ─────────────────────────────────────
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
        self.res1 = ResBlock(64,7,drop); self.pool1 = nn.MaxPool1d(2)
        self.res2 = ResBlock(64,5,drop); self.pool2 = nn.MaxPool1d(2)
        self.res3 = ResBlock(64,3,drop)
        self.gavg = nn.AdaptiveAvgPool1d(1); self.gmax = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128,256,bias=False), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(drop),
            nn.Linear(256,64, bias=False), nn.BatchNorm1d(64),  nn.GELU(), nn.Dropout(drop*0.5),
            nn.Linear(64, n_classes),
        )
    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.res1(x))
        x = self.pool2(self.res2(x))
        x = self.res3(x)
        return self.head(torch.cat([self.gavg(x), self.gmax(x)], 1))


# ── Load model + scaler ──────────────────────────────────────────────────────
def load_model(model_path, scaler_path):
    ckpt        = torch.load(model_path, map_location=DEVICE)
    class_names = ckpt["class_names"]
    model       = MicroplasticCNN(ckpt["n_classes"], ckpt["dropout"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    scaler = joblib.load(scaler_path)
    print(f"[INFO] Loaded model with {len(class_names)} classes")
    return model, scaler, class_names


# ── Load data using IDENTICAL logic to training ──────────────────────────────
def load_filtered_data(path, min_samples=1000):
    """Returns X, y (int labels), class_names — guaranteed to match model."""
    print(f"[INFO] Loading: {path}")
    df     = pd.read_csv(path)
    id_col = df.columns[0]
    raw    = df[id_col].astype(str)
    nums   = raw.str.extract(r'^(\d+)\s*-').astype(int)[0].values

    name_map = {}
    for r, n in zip(raw, nums):
        if n not in name_map:
            name_map[n] = r.split(" - ", 1)[-1].strip()[:35]

    # Feature matrix — same cleaning as training
    feat_df = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
    X_all   = feat_df.values.astype(np.float64)
    X_all   = np.where(np.isinf(X_all), np.nan, X_all)
    col_med = np.nanmedian(X_all, axis=0)
    nan_mask = np.isnan(X_all)
    X_all[nan_mask] = np.take(col_med, np.where(nan_mask)[1])
    X_all = X_all.astype(np.float32)

    counts = Counter(nums.tolist())
    keep   = sorted([c for c, cnt in counts.items() if cnt >= min_samples])

    mask        = np.isin(nums, keep)
    X           = X_all[mask]
    y_raw       = nums[mask]
    old2new     = {o: n for n, o in enumerate(keep)}
    y           = np.array([old2new[v] for v in y_raw], dtype=np.int64)
    class_names = [name_map[o] for o in keep]

    print(f"[INFO] {len(class_names)} classes | {len(y)} samples")
    return X, y, class_names


# ── Predict single spectrum ───────────────────────────────────────────────────
@torch.no_grad()
def predict_one(model, spectrum, scaler):
    x = scaler.transform(spectrum.reshape(1, -1)).astype(np.float32)
    x = np.clip(x, -10, 10)
    x = np.nan_to_num(x, nan=0.0)
    xt    = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    probs = F.softmax(model(xt), dim=1).cpu().numpy()[0]
    return int(np.argmax(probs)), float(np.max(probs)), probs


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",        required=True)
    ap.add_argument("--model",       default="outputs/microplastic_cnn.pt")
    ap.add_argument("--scaler",      default="outputs/scaler.pkl")
    ap.add_argument("--n_per_class", type=int, default=30)
    ap.add_argument("--save_dir",    default="outputs")
    args = ap.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    model, scaler, model_classes = load_model(args.model, args.scaler)
    X, y, data_classes = load_filtered_data(args.data)

    # Verify class lists match
    if model_classes != data_classes:
        print("[WARN] Model classes vs data classes differ!")
        print(f"  Model: {model_classes}")
        print(f"  Data : {data_classes}")
        # Use model_classes as ground truth
    class_names = model_classes
    n_classes   = len(class_names)

    np.random.seed(42)

    # ── Per-class evaluation ─────────────────────────────────────────────────
    summary = []   # list of dicts

    print(f"\n[INFO] Testing {args.n_per_class} samples per class...\n")

    for cls_idx in range(n_classes):
        idxs       = np.where(y == cls_idx)[0]
        sample_idx = np.random.choice(idxs,
                                      size=min(args.n_per_class, len(idxs)),
                                      replace=False)
        correct    = 0
        confs      = []
        wrong_as   = []

        for i in sample_idx:
            pred_idx, conf, probs = predict_one(model, X[i], scaler)
            confs.append(conf * 100)
            if pred_idx == cls_idx:
                correct += 1
            else:
                wrong_as.append(class_names[pred_idx].split()[0])

        acc  = correct / len(sample_idx) * 100
        summary.append({
            "name":      class_names[cls_idx],
            "short":     class_names[cls_idx].split()[0],
            "n":         len(sample_idx),
            "correct":   correct,
            "acc":       acc,
            "mean_conf": float(np.mean(confs)),
            "min_conf":  float(np.min(confs)),
            "max_conf":  float(np.max(confs)),
            "confs":     confs,
            "wrong_as":  wrong_as,
        })

    # ── Print summary ─────────────────────────────────────────────────────────
    print("═" * 78)
    print("  PER-CLASS EVALUATION  (using same data pipeline as training)")
    print("═" * 78)
    print(f"  {'':2} {'Class':<42} {'Acc':>6}  {'Mean conf':>9}  {'Min conf':>8}  Errors")
    print("  " + "─" * 74)

    for r in summary:
        icon = "✓" if r["acc"] >= 95 else ("~" if r["acc"] >= 70 else "✗")
        wrong_str = ""
        if r["wrong_as"]:
            wc = Counter(r["wrong_as"])
            wrong_str = "  misclassified as: " + ", ".join(
                f"{k}×{v}" for k, v in wc.most_common())
        print(f"  {icon} {r['name']:<42} {r['acc']:>5.1f}%  "
              f"{r['mean_conf']:>8.1f}%  {r['min_conf']:>7.1f}%{wrong_str}")

    overall = np.mean([r["acc"] for r in summary])
    print("═" * 78)
    print(f"\n  Overall accuracy across {args.n_per_class} samples/class: {overall:.1f}%")
    print(f"  Classes tested: {n_classes}")

    # ── Confidence histogram grid ─────────────────────────────────────────────
    cols   = 3
    rows   = (n_classes + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 3.5))
    fig.patch.set_facecolor("#0d0d0d")
    axes = axes.flatten()

    palette = ["#00e5ff","#ff6b6b","#a78bfa","#fbbf24","#34d399","#f472b6"]

    for i, r in enumerate(summary):
        ax  = axes[i]
        col = palette[i % len(palette)]
        ax.set_facecolor("#1a1a2e")

        ax.hist(r["confs"], bins=15, range=(0,100),
                color=col, alpha=0.85, edgecolor="#222")
        ax.axvline(r["mean_conf"], color="white", lw=1.5,
                   linestyle="--", alpha=0.8, label=f"mean {r['mean_conf']:.0f}%")
        ax.set_title(f"{r['short']}  —  {r['acc']:.0f}% correct",
                     color="white", fontsize=11)
        ax.set_xlabel("Confidence (%)", color="white", fontsize=9)
        ax.set_ylabel("Count", color="white", fontsize=9)
        ax.tick_params(colors="white", labelsize=8)
        ax.set_xlim(0, 100)
        ax.legend(facecolor="#222", labelcolor="white", fontsize=8)
        for s in ax.spines.values(): s.set_edgecolor("#444")

    # Hide unused subplots
    for j in range(len(summary), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Confidence Distribution per Class", color="white",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    out = os.path.join(args.save_dir, "confidence_by_class.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    print(f"\n[INFO] Saved: {out}")
    plt.close()

if __name__ == "__main__":
    main()
