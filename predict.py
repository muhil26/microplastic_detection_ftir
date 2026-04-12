"""
predict.py — Inference-only script
===================================
Load a trained microplastics CNN and predict the composition of a new FTIR spectrum.

Usage:
  python predict.py --spectrum path/to/spectrum.csv
  python predict.py --spectrum path/to/spectrum.csv --model outputs/microplastic_cnn.pt --scaler outputs/scaler.pkl
"""

import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import joblib
import matplotlib.pyplot as plt


# ── Must match training definition exactly ──────────────────────────────────
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from microplastics_cnn import MicroplasticCNN   # re-use architecture

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_path: str, device):
    ckpt = torch.load(model_path, map_location=device)
    model = MicroplasticCNN(
        n_features=ckpt["n_features"],
        n_classes =ckpt["n_classes"],
        dropout   =ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["class_names"]


@torch.no_grad()
def predict(model, spectrum_raw: np.ndarray, scaler, class_names, top_k=None):
    x = scaler.transform(spectrum_raw.reshape(1, -1))
    x = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    probs = F.softmax(model(x), dim=1).cpu().numpy()[0]

    if top_k is None:
        top_k = len(class_names)

    results = sorted(zip(class_names, probs), key=lambda t: t[1], reverse=True)

    print("\n" + "═" * 55)
    print("  MICROPLASTIC COMPOSITION ESTIMATE")
    print("═" * 55)
    for name, pct in results[:top_k]:
        bar = "█" * int(pct * 40)
        print(f"  {name:<32s} {pct*100:6.2f}%  {bar}")
    print("═" * 55)

    # Bar chart
    items  = results[:top_k]
    names  = [i[0] for i in items]
    values = [i[1] * 100 for i in items]

    fig, ax = plt.subplots(figsize=(10, max(4, top_k * 0.5)))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#111")
    cmap   = plt.cm.plasma
    colors = [cmap(v / (max(values) or 1)) for v in values]
    bars   = ax.barh(names[::-1], values[::-1], color=colors[::-1], edgecolor="#333", height=0.6)
    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%", va="center", color="white", fontsize=9)
    ax.set_xlabel("Likelihood (%)", color="white")
    ax.set_title("Microplastic Composition", color="white", fontsize=13)
    ax.tick_params(colors="white"); 
    for s in ax.spines.values(): s.set_edgecolor("#333")
    ax.set_xlim(0, max(values) * 1.2)
    plt.tight_layout()
    plt.savefig("composition_result.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("[INFO] Chart saved: composition_result.png")
    plt.show()
    return dict(results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spectrum", required=True,
                   help="CSV file with a single row of absorbance values (no header, no ID column)")
    p.add_argument("--model",   default="outputs/microplastic_cnn.pt")
    p.add_argument("--scaler",  default="outputs/scaler.pkl")
    p.add_argument("--top_k",   type=int, default=5)
    args = p.parse_args()

    model, class_names = load_model(args.model, DEVICE)
    scaler = joblib.load(args.scaler)

    spectrum = pd.read_csv(args.spectrum, header=None).values.flatten().astype(np.float32)
    predict(model, spectrum, scaler, class_names, top_k=args.top_k)


if __name__ == "__main__":
    main()
