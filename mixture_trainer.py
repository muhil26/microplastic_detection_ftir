"""
Microplastics Mixture Detection — Multi-Label CNN
==================================================
Detects presence of MULTIPLE plastics in a single FTIR spectrum.

Key changes from single-label model:
1. Synthetic mixture generation (linear superposition of spectra)
2. Multi-hot encoded labels (e.g., [1,0,1,0,0,0] = PET + PS present)
3. Sigmoid activation (independent probabilities per class)
4. Binary Cross Entropy loss (instead of Cross Entropy)

Usage:
  python mixture_trainer.py --data microplastics_ftir.csv --epochs 80 --batch 32
"""

import argparse, os, warnings, random
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from itertools import combinations

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, multilabel_confusion_matrix

import joblib

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")


# ════════════════════════════════════════════════════════════════════════════
#  1. DATA — Load and create synthetic mixtures
# ════════════════════════════════════════════════════════════════════════════

def load_data(path, min_samples=100):
    """Load FTIR data and extract spectra with class labels."""
    print(f"[INFO] Loading: {path}")
    df = pd.read_csv(path)
    id_col = df.columns[0]
    raw = df[id_col].astype(str)
    nums = raw.str.extract(r'^(\d+)\s*-').astype(int)[0].values

    name_map = {}
    for r, n in zip(raw, nums):
        if n not in name_map:
            name_map[n] = r.split(" - ", 1)[-1].strip()[:35]

    feat_df = df.iloc[:, 1:]
    feat_df = feat_df.apply(pd.to_numeric, errors='coerce')
    X_all = feat_df.values.astype(np.float64)

    # Clean NaN/Inf
    X_all = np.where(np.isinf(X_all), np.nan, X_all)
    col_median = np.nanmedian(X_all, axis=0)
    nan_mask = np.isnan(X_all)
    X_all[nan_mask] = np.take(col_median, np.where(nan_mask)[1])

    # Drop constant columns
    col_std = X_all.std(axis=0)
    keep_cols = col_std > 1e-10
    X_all = X_all[:, keep_cols]

    X_all = X_all.astype(np.float32)
    print(f"[INFO] Clean feature matrix: {X_all.shape}")

    # Filter classes
    counts = Counter(nums.tolist())
    keep = sorted([c for c, n in counts.items() if n >= min_samples])
    print(f"[INFO] Keeping {len(keep)} classes with >= {min_samples} samples")

    mask = np.isin(nums, keep)
    X = X_all[mask]
    y_raw = nums[mask]
    old2new = {o: n for n, o in enumerate(keep)}
    y = np.array([old2new[v] for v in y_raw], dtype=np.int64)
    class_names = [name_map[o] for o in keep]

    # Store spectra by class for mixture generation
    spectra_by_class = {}
    for i, cls in enumerate(keep):
        mask = (y_raw == cls)
        spectra_by_class[cls] = X[mask]

    print(f"[INFO] Class mapping:")
    for i, name in enumerate(class_names):
        print(f"       [{i}] {name}")

    return X, y, class_names, spectra_by_class, keep


def generate_synthetic_mixtures(spectra_by_class, class_ids, n_mixtures=5000,
                                 max_components=3, noise_std=0.001,
                                 add_realistic_augmentation=True):
    """
    Generate synthetic mixture spectra using linear superposition.

    For each mixture:
    1. Randomly select 2-3 different plastic classes
    2. Pick random spectra from each class
    3. Combine with random weights (sum to 1.0)
    4. Add noise/augmentation to simulate real FTIR variations

    Realistic augmentations (when enabled):
    - Baseline shifts (linear drift from instrument)
    - Small peak shifts (±2 cm⁻¹ wavenumber)
    - Path length variation (scaling)
    - Higher Gaussian noise

    Returns:
        X_mix: mixture spectra
        y_mix: multi-hot encoded labels
    """
    print(f"\n[INFO] Generating {n_mixtures} synthetic mixtures...")
    if add_realistic_augmentation:
        print("[INFO] Using realistic augmentation (baseline shifts, peak shifts, noise)")

    n_classes = len(class_ids)
    X_mix = []
    y_mix = []

    for i in range(n_mixtures):
        # Randomly choose 2 or 3 components
        n_components = random.randint(2, max_components)

        # Select random classes
        selected_classes = random.sample(class_ids, n_components)

        # Generate random weights that sum to 1.0
        weights = np.random.dirichlet(np.ones(n_components))

        # Pick random spectrum from each selected class
        mixture = np.zeros_like(list(spectra_by_class.values())[0][0])
        for cls, weight in zip(selected_classes, weights):
            spectra = spectra_by_class[cls]
            idx = random.randint(0, len(spectra) - 1)
            mixture += weight * spectra[idx]

        # === REALISTIC AUGMENTATION ===
        if add_realistic_augmentation:
            # 1. Baseline shift (linear drift - common in FTIR)
            baseline_slope = np.random.uniform(0, 0.05)
            baseline = np.linspace(0, baseline_slope, len(mixture))
            mixture += baseline

            # 2. Small peak shift (±2 wavenumbers, simulates calibration drift)
            shift = random.randint(-2, 2)
            if shift != 0:
                if shift > 0:
                    mixture = np.pad(mixture[:-shift], (shift, 0), mode='edge')
                else:
                    mixture = np.pad(mixture[-shift:], (0, -shift), mode='edge')

            # 3. Path length variation (sample thickness differences)
            mixture *= np.random.uniform(0.85, 1.15)

            # 4. Higher Gaussian noise (instrument noise)
            noise = np.random.normal(0, noise_std * 3, mixture.shape)
            mixture += noise
        else:
            # Original: just small Gaussian noise
            mixture += np.random.normal(0, noise_std, mixture.shape)

        X_mix.append(mixture)

        # Create multi-hot label
        label = np.zeros(n_classes, dtype=np.float32)
        for cls in selected_classes:
            new_idx = class_ids.index(cls)
            label[new_idx] = 1.0
        y_mix.append(label)

        if (i + 1) % 1000 == 0:
            print(f"       Generated {i + 1}/{n_mixtures} mixtures...")

    X_mix = np.array(X_mix, dtype=np.float32)
    y_mix = np.array(y_mix, dtype=np.float32)

    print(f"[INFO] Generated mixtures: {X_mix.shape}")
    print(f"[INFO] Label distribution:")

    # Count mixture types
    mix_counts = Counter()
    for label in y_mix:
        n_present = int(label.sum())
        mix_counts[n_present] += 1
    for n_comp, count in sorted(mix_counts.items()):
        print(f"       {n_comp}-plastic mixtures: {count}")

    return X_mix, y_mix


# ════════════════════════════════════════════════════════════════════════════
#  2. PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════

def preprocess(X_tr, X_va, X_te):
    """StandardScaler with clipping."""
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_tr).astype(np.float32)
    Xva = sc.transform(X_va).astype(np.float32)
    Xte = sc.transform(X_te).astype(np.float32)

    Xtr = np.clip(Xtr, -10, 10)
    Xva = np.clip(Xva, -10, 10)
    Xte = np.clip(Xte, -10, 10)

    return Xtr, Xva, Xte, sc


def make_loader(X, y, batch, shuffle):
    """DataLoader for multi-label training."""
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    yt = torch.tensor(y, dtype=torch.float32)  # Multi-hot, not class indices
    return DataLoader(TensorDataset(Xt, yt), batch_size=batch,
                      shuffle=shuffle, pin_memory=(DEVICE.type == "cuda"))


# ════════════════════════════════════════════════════════════════════════════
#  3. MODEL — Multi-Label CNN (Sigmoid output)
# ════════════════════════════════════════════════════════════════════════════

class ResBlock(nn.Module):
    def __init__(self, ch, k, drop=0.25):
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=p, bias=False),
            nn.BatchNorm1d(ch), nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(ch, ch, k, padding=p, bias=False),
            nn.BatchNorm1d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.net(x) + x)


class MultiLabelCNN(nn.Module):
    """CNN with independent sigmoid outputs for each plastic class."""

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
            nn.GELU(), nn.Dropout(drop),
            nn.Linear(256, 64, bias=False), nn.BatchNorm1d(64),
            nn.GELU(), nn.Dropout(drop * 0.5),
            nn.Linear(64, n_classes),
            # NO softmax - sigmoid applied per-output in loss
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.res1(x))
        x = self.pool2(self.res2(x))
        x = self.res3(x)
        return self.head(torch.cat([self.gavg(x), self.gmax(x)], dim=1))


# ════════════════════════════════════════════════════════════════════════════
#  4. TRAINING — Multi-Label (BCE Loss)
# ════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_eval(model, loader, crit):
    """Evaluate multi-label model."""
    model.eval()
    tl = tot = 0
    all_preds, all_probs, all_trues = [], [], []

    for Xb, yb in loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        out = model(Xb)
        loss = crit(out, yb)
        probs = torch.sigmoid(out)

        if torch.isfinite(loss):
            tl += loss.item() * len(yb)
        tot += len(yb)

        preds = (probs > 0.5).float()
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        all_trues.extend(yb.cpu().numpy())

    return (tl / tot if tot else 0), np.array(all_preds), np.array(all_probs), np.array(all_trues)


def train_model(model, tr_loader, va_loader, epochs, lr):
    """Train with Binary Cross Entropy loss."""
    crit = nn.BCEWithLogitsLoss()  # Sigmoid + BCE combined
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3,
                            betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr,
        steps_per_epoch=len(tr_loader),
        epochs=epochs, pct_start=0.15,
        anneal_strategy='cos', div_factor=10, final_div_factor=100)
    amp_sc = torch.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    hist = dict(tl=[], vl=[], ta=[], va=[])
    best_loss, best_w = float('inf'), None

    print(f"\n{'Ep':>5} {'Tr-Loss':>9} {'Tr-Acc':>8} {'Va-Loss':>9} {'Va-Acc':>8}  {'LR':>10}")
    print("─" * 58)

    for ep in range(1, epochs + 1):
        model.train()
        tl = correct = tot = 0
        nan_batches = 0

        for Xb, yb in tr_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)

            if torch.isnan(Xb).any():
                nan_batches += 1
                continue

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type,
                                    enabled=(DEVICE.type == "cuda")):
                out = model(Xb)
                loss = crit(out, yb)

            if not torch.isfinite(loss):
                nan_batches += 1
                continue

            amp_sc.scale(loss).backward()
            amp_sc.unscale_(opt)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp_sc.step(opt)
            amp_sc.update()
            sched.step()

            tl += loss.item() * len(yb)
            preds = (torch.sigmoid(out) > 0.5).float()
            correct += (preds == yb).all(dim=1).sum().item()  # Exact match accuracy
            tot += len(yb)

        if nan_batches > 0:
            print(f"  [WARN] ep {ep}: {nan_batches} NaN batches skipped")

        ta = correct / tot if tot else 0
        tl = tl / tot if tot else 0
        vl, _, _, _ = run_eval(model, va_loader, crit)

        hist["tl"].append(tl)
        hist["vl"].append(vl)
        hist["ta"].append(ta)
        hist["va"].append(1 - vl)  # Approx accuracy

        if vl < best_loss:
            best_loss = vl
            best_w = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep % 10 == 0 or ep == 1:
            cur_lr = opt.param_groups[0]['lr']
            print(f"{ep:>5}  {tl:>8.4f}  {ta:>7.2%}  {vl:>8.4f}  {1-vl:>7.2%}  {cur_lr:>10.2e}")

    print(f"\n[INFO] Best val loss: {best_loss:.4f}")
    model.load_state_dict(best_w)
    return hist


# ════════════════════════════════════════════════════════════════════════════
#  5. METRICS & PLOTS
# ════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred, y_prob, class_names, threshold=0.5):
    """Compute per-class precision, recall, F1 for multi-label."""
    y_pred_bin = (y_prob > threshold).astype(float)

    print("\n" + "=" * 62)
    print("  PER-CLASS METRICS")
    print("=" * 62)
    print(f"{'Class':<35} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 62)

    metrics = {}
    for i, name in enumerate(class_names):
        tp = ((y_true[:, i] == 1) & (y_pred_bin[:, i] == 1)).sum()
        fp = ((y_true[:, i] == 0) & (y_pred_bin[:, i] == 1)).sum()
        fn = ((y_true[:, i] == 1) & (y_pred_bin[:, i] == 0)).sum()

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

        metrics[name] = {'precision': prec, 'recall': rec, 'f1': f1}
        print(f"{name:<35} {prec:>10.3f} {rec:>8.3f} {f1:>8.3f}")

    # Overall metrics
    exact_match = (y_pred_bin == y_true).all(axis=1).mean()
    print("-" * 62)
    print(f"Exact Match Accuracy: {exact_match:.2%}")
    print("=" * 62)

    return metrics


def plot_training(hist, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0d0d0d")
    ep = range(1, len(hist["tl"]) + 1)

    for ax in axes:
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(colors="white")
        for s in ax.spines.values():
            s.set_edgecolor("#444")

    axes[0].plot(ep, hist["tl"], "#00e5ff", lw=2, label="Train")
    axes[0].plot(ep, hist["vl"], "#ff6b6b", lw=2, label="Val")
    axes[0].set(title="Loss", xlabel="Epoch")
    axes[0].title.set_color("white")
    axes[0].xaxis.label.set_color("white")
    axes[0].legend(facecolor="#222", labelcolor="white")

    axes[1].plot(ep, [a * 100 for a in hist["ta"]], "#00e5ff", lw=2, label="Train")
    axes[1].plot(ep, [a * 100 for a in hist["va"]], "#ff6b6b", lw=2, label="Val")
    axes[1].set(title="Exact Match Accuracy (%)", xlabel="Epoch")
    axes[1].title.set_color("white")
    axes[1].xaxis.label.set_color("white")
    axes[1].legend(facecolor="#222", labelcolor="white")

    fig.suptitle("Mixture Detection CNN — Training", color="white", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    print(f"[INFO] Saved: {path}")
    plt.close()


def plot_per_class_metrics(metrics, path):
    names = list(metrics.keys())
    precisions = [metrics[n]['precision'] for n in names]
    recalls = [metrics[n]['recall'] for n in names]
    f1s = [metrics[n]['f1'] for n in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#1a1a2e")

    ax.bar(x - width, precisions, width, label='Precision', color='#00e5ff')
    ax.bar(x, recalls, width, label='Recall', color='#ff6b6b')
    ax.bar(x + width, f1s, width, label='F1', color='#4ade80')

    ax.set_xlabel('Plastic Class', color='white')
    ax.set_ylabel('Score', color='white')
    ax.set_title('Per-Class Metrics (Multi-Label)', color='white', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([n.split()[0] for n in names], rotation=45, ha='right')
    ax.tick_params(colors='white')
    ax.legend(facecolor='#222', labelcolor='white')
    ax.set_ylim(0, 1.1)

    for s in ax.spines.values():
        s.set_edgecolor("#444")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    print(f"[INFO] Saved: {path}")
    plt.close()


# ════════════════════════════════════════════════════════════════════════════
#  6. INFERENCE
# ════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_mixture(model, spectrum_raw, scaler, class_names, threshold=0.5):
    """Predict which plastics are present in a spectrum."""
    model.eval()
    x = scaler.transform(spectrum_raw.reshape(1, -1)).astype(np.float32)
    x = np.clip(x, -10, 10)

    if np.isnan(x).any():
        x = np.nan_to_num(x, nan=0.0)

    xt = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    out = model(xt)
    probs = torch.sigmoid(out).cpu().numpy()[0]

    results = []
    for name, prob in zip(class_names, probs):
        present = prob >= threshold
        results.append({'name': name, 'probability': prob, 'present': present})

    results.sort(key=lambda x: x['probability'], reverse=True)

    print("\n" + "=" * 62)
    print("  PLASTIC DETECTION RESULTS")
    print("=" * 62)

    present_count = 0
    for r in results:
        status = "PRESENT" if r['present'] else "absent"
        bar = "█" * int(r['probability'] * 40)
        marker = "✓" if r['present'] else "✗"
        print(f"  {marker} {r['name']:<35s} {r['probability']*100:6.2f}%  [{status}]")
        if r['present']:
            present_count += 1

    print("=" * 62)
    print(f"\n  DETECTED: {present_count} plastic(s) present")
    present_names = [r['name'] for r in results if r['present']]
    if present_names:
        print(f"  → {', '.join(present_names)}")
    else:
        print("  → No plastics detected above threshold")
    print("=" * 62)

    return results


# ════════════════════════════════════════════════════════════════════════════
#  7. MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to microplastics_ftir.csv")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--n_mixtures", type=int, default=5000, help="Number of synthetic mixtures")
    ap.add_argument("--save_dir", default="outputs_mixture")
    ap.add_argument("--threshold", type=float, default=0.5, help="Detection threshold")
    ap.add_argument("--realistic_aug", action="store_true", default=True,
                    help="Use realistic augmentation (baseline shifts, peak shifts, etc.)")
    args = ap.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    # Load data (classes with >= 100 samples)
    print(f"\n[INFO] Loading data with min_samples=100...")
    X_single, y_single, class_names, spectra_by_class, class_ids = load_data(args.data, min_samples=100)
    n_classes = len(class_names)

    print(f"\n[INFO] Training on {n_classes} classes:")
    for i, name in enumerate(class_names):
        print(f"       [{i}] {name}")

    # Generate synthetic mixtures
    X_mix, y_mix = generate_synthetic_mixtures(
        spectra_by_class, class_ids,
        n_mixtures=args.n_mixtures,
        max_components=3,
        add_realistic_augmentation=args.realistic_aug
    )

    # Convert single samples to multi-hot labels
    y_single_multihot = np.zeros((len(X_single), n_classes), dtype=np.float32)
    for i, label in enumerate(y_single):
        y_single_multihot[i, label] = 1.0

    # Combine single + mixture data
    X_all = np.vstack([X_single, X_mix])
    y_all = np.vstack([y_single_multihot, y_mix])

    print(f"\n[INFO] Combined dataset: {X_all.shape[0]} samples, {X_all.shape[1]} features")
    print(f"         Single samples: {len(X_single)}")
    print(f"         Mixture samples: {len(X_mix)}")

    # Split data
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X_all, y_all, test_size=0.25, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=SEED)

    print(f"\n[INFO] Train: {len(y_tr)} | Val: {len(y_va)} | Test: {len(y_te)}")

    # Preprocess
    X_tr, X_va, X_te, scaler = preprocess(X_tr, X_va, X_te)

    # DataLoaders
    tr_loader = make_loader(X_tr, y_tr, args.batch, shuffle=True)
    va_loader = make_loader(X_va, y_va, args.batch, shuffle=False)
    te_loader = make_loader(X_te, y_te, args.batch, shuffle=False)

    # Model
    model = MultiLabelCNN(n_classes, args.dropout).to(DEVICE)
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[INFO] Model parameters: {nparams:,}")

    # Train
    hist = train_model(model, tr_loader, va_loader, args.epochs, args.lr)

    # Evaluate
    crit = nn.BCEWithLogitsLoss()
    te_loss, y_pred, y_prob, y_true = run_eval(model, te_loader, crit)

    print(f"\n{'=' * 62}")
    print(f"  TEST | Loss: {te_loss:.4f}")
    print(f"{'=' * 62}")

    # Metrics
    metrics = compute_metrics(y_true, y_pred, y_prob, class_names, args.threshold)

    # Plots
    plot_training(hist, os.path.join(args.save_dir, "training_curves.png"))
    plot_per_class_metrics(metrics, os.path.join(args.save_dir, "per_class_metrics.png"))

    # Save model
    torch.save({
        "model_state": model.state_dict(),
        "class_names": class_names,
        "n_classes": n_classes,
        "dropout": args.dropout,
        "threshold": args.threshold,
        "n_features": X_tr.shape[1],
    }, os.path.join(args.save_dir, "mixture_cnn.pt"))
    joblib.dump(scaler, os.path.join(args.save_dir, "mixture_scaler.pkl"))

    print(f"\n[INFO] Model saved to {args.save_dir}/")
    print(f"       - mixture_cnn.pt (model weights)")
    print(f"       - mixture_scaler.pkl (scaler)")

    # Demo prediction
    print(f"\n[DEMO] Testing on random mixture sample...")
    idx = np.random.randint(len(X_te))
    spectrum = scaler.inverse_transform(X_te[idx:idx+1])[0]
    true_labels = y_te[idx]
    true_names = [class_names[i] for i in range(n_classes) if true_labels[i] == 1]

    print(f"True composition: {', '.join(true_names) if true_names else 'None'}")
    predict_mixture(model, spectrum, scaler, class_names, args.threshold)


if __name__ == "__main__":
    main()
