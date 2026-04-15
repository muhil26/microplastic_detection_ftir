"""
Microplastics Mixture Detection — Real Mixture Training
========================================================
Trains a multi-label CNN on experimentally verified mixture spectra.

Usage:
  python mixture_trainer_real.py --mixtures real_mixtures.csv --data microplastics_ftir.csv --epochs 100

Expected mixture CSV format:
  Sample_ID,399.19,401.12,403.05,...
  MIX001 - PET PP,0.35,0.32,0.28,...
  MIX002 - PET PVC HDPE,0.41,0.38,0.35,...
  MIX003 - PP+PS,0.29,0.31,0.27,...
"""

import argparse, os, warnings, random
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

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
#  1. DATA LOADING
# ════════════════════════════════════════════════════════════════════════════

def load_reference_data(path, min_samples=50):
    """
    Load individual plastic spectra to establish class definitions.
    Uses lower min_samples since this is just for class reference.
    """
    print(f"[INFO] Loading reference data: {path}")
    df = pd.read_csv(path)
    id_col = df.columns[0]
    raw = df[id_col].astype(str)

    # Extract class numbers from samples like "1 - PET", "2 - PP", etc.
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
    print(f"[INFO] Reference feature matrix: {X_all.shape}")

    # Filter classes (lower threshold for reference)
    counts = Counter(nums.tolist())
    keep = sorted([c for c, n in counts.items() if n >= min_samples])
    print(f"[INFO] Found {len(keep)} reference classes with >= {min_samples} samples")

    class_names = [name_map[o] for o in keep]

    print(f"[INFO] Class mapping:")
    for i, name in enumerate(class_names):
        print(f"       [{i}] {name}")

    return class_names, keep, col_median


def load_real_mixtures(path, class_names, col_median, n_features):
    """
    Load real mixture spectra from CSV.

    Expects format:
      Sample_ID,wavenumber1,wavenumber2,...
      MIX001 - PET PP,0.35,0.32,...
      MIX002 - PET+PVC+HDPE,0.41,0.38,...

    Plastic names are space or + separated after " - " in Sample_ID.
    """
    print(f"\n[INFO] Loading real mixtures: {path}")
    df = pd.read_csv(path)
    n_classes = len(class_names)

    X_mix = []
    y_mix = []
    skipped = 0
    unknown_classes = Counter()

    for idx, row in df.iterrows():
        sample_id = str(row.iloc[0])

        # Try to extract plastic names from Sample_ID
        # Formats: "MIX001 - PET PP", "MIX002 - PET+PVC", "MIX003 - PET,PP,PS"
        if " - " in sample_id:
            parts = sample_id.split(" - ", 1)
            plastic_part = parts[1] if len(parts) > 1 else ""
        else:
            # Try comma separation without " - "
            plastic_part = sample_id

        # Normalize separators: replace + and , with space
        plastic_part = plastic_part.replace('+', ' ').replace(',', ' ')
        plastic_names = [p.strip() for p in plastic_part.split()]

        # Filter out non-plastic words
        plastic_names = [p for p in plastic_names if p and p.upper() not in ['MIX', 'MIXTURE', 'SAMPLE']]

        if not plastic_names:
            print(f"  [WARN] Could not parse class from: {sample_id}")
            skipped += 1
            continue

        # Create multi-hot label
        label = np.zeros(n_classes, dtype=np.float32)
        valid_class_found = False

        for name in plastic_names:
            # Try exact match first
            matched = False
            for i, cn in enumerate(class_names):
                # Match short names (e.g., "PET" matches "PET 1. Orange")
                if name.upper() == cn.split()[0].upper() or name.upper() == cn.upper():
                    label[i] = 1.0
                    matched = True
                    valid_class_found = True
                    break

            if not matched:
                unknown_classes[name] += 1

        if not valid_class_found:
            print(f"  [WARN] No valid classes in: {sample_id} (found: {plastic_names})")
            skipped += 1
            continue

        # Get spectrum
        spectrum = row.iloc[1:].apply(pd.to_numeric, errors='coerce').values.astype(np.float64)
        spectrum = np.where(np.isinf(spectrum), np.nan, spectrum)
        spectrum = np.where(np.isnan(spectrum), col_median, spectrum)
        spectrum = spectrum.astype(np.float32)

        # Ensure correct feature count
        if len(spectrum) != n_features:
            print(f"  [WARN] Feature mismatch for {sample_id}: got {len(spectrum)}, expected {n_features}")
            skipped += 1
            continue

        X_mix.append(spectrum)
        y_mix.append(label)

    if skipped > 0:
        print(f"\n[WARN] Skipped {skipped} samples (unparseable or feature mismatch)")

    if unknown_classes:
        print(f"\n[WARN] Unknown plastic classes encountered:")
        for name, count in unknown_classes.most_common(5):
            print(f"       {name}: {count} samples")
        print("       These will be ignored. Ensure your class names match the reference data.")

    X_mix = np.array(X_mix, dtype=np.float32)
    y_mix = np.array(y_mix, dtype=np.float32)

    print(f"\n[INFO] Loaded {len(X_mix)} real mixture spectra")
    print(f"[INFO] Mixture label distribution:")

    mix_counts = Counter()
    for label in y_mix:
        n_present = int(label.sum())
        mix_counts[n_present] += 1
    for n_comp, count in sorted(mix_counts.items()):
        print(f"       {n_comp}-plastic mixtures: {count}")

    return X_mix, y_mix


def generate_synthetic_mixtures(spectra_by_class, class_ids, class_names, n_mixtures=2000,
                                 max_components=3, noise_std=0.001,
                                 add_realistic_augmentation=True):
    """
    Generate synthetic mixture spectra (optional augmentation).
    """
    print(f"\n[INFO] Generating {n_mixtures} synthetic mixtures for augmentation...")
    if add_realistic_augmentation:
        print("[INFO] Using realistic augmentation")

    n_classes = len(class_ids)
    X_mix = []
    y_mix = []

    for i in range(n_mixtures):
        n_components = random.randint(2, max_components)
        selected_classes = random.sample(class_ids, n_components)
        weights = np.random.dirichlet(np.ones(n_components))

        mixture = np.zeros_like(list(spectra_by_class.values())[0][0])
        for cls, weight in zip(selected_classes, weights):
            spectra = spectra_by_class[cls]
            idx = random.randint(0, len(spectra) - 1)
            mixture += weight * spectra[idx]

        if add_realistic_augmentation:
            baseline_slope = np.random.uniform(0, 0.05)
            baseline = np.linspace(0, baseline_slope, len(mixture))
            mixture += baseline

            shift = random.randint(-2, 2)
            if shift != 0:
                if shift > 0:
                    mixture = np.pad(mixture[:-shift], (shift, 0), mode='edge')
                else:
                    mixture = np.pad(mixture[-shift:], (0, -shift), mode='edge')

            mixture *= np.random.uniform(0.85, 1.15)
            noise = np.random.normal(0, noise_std * 3, mixture.shape)
            mixture += noise
        else:
            mixture += np.random.normal(0, noise_std, mixture.shape)

        X_mix.append(mixture)

        label = np.zeros(n_classes, dtype=np.float32)
        for cls in selected_classes:
            new_idx = class_ids.index(cls)
            label[new_idx] = 1.0
        y_mix.append(label)

        if (i + 1) % 1000 == 0:
            print(f"       Generated {i + 1}/{n_mixtures} mixtures...")

    return np.array(X_mix, dtype=np.float32), np.array(y_mix, dtype=np.float32)


# ════════════════════════════════════════════════════════════════════════════
#  2. PREPROCESSING & MODEL (same as mixture_trainer.py)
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
    yt = torch.tensor(y, dtype=torch.float32)
    return DataLoader(TensorDataset(Xt, yt), batch_size=batch,
                      shuffle=shuffle, pin_memory=(DEVICE.type == "cuda"))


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
#  3. TRAINING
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
    crit = nn.BCEWithLogitsLoss()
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
            correct += (preds == yb).all(dim=1).sum().item()
            tot += len(yb)

        if nan_batches > 0:
            print(f"  [WARN] ep {ep}: {nan_batches} NaN batches skipped")

        ta = correct / tot if tot else 0
        tl = tl / tot if tot else 0
        vl, _, _, _ = run_eval(model, va_loader, crit)

        hist["tl"].append(tl)
        hist["vl"].append(vl)
        hist["ta"].append(ta)
        hist["va"].append(1 - vl)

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
#  4. METRICS & PLOTS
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

    fig.suptitle("Mixture Detection CNN — Training (Real Data)", color="white", fontsize=13)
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
#  5. MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixtures", required=True, help="Path to real mixture CSV")
    ap.add_argument("--data", required=True, help="Path to reference individual plastic data")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--n_mixtures", type=int, default=0,
                    help="Also generate synthetic mixtures for augmentation (0 = disabled)")
    ap.add_argument("--save_dir", default="outputs_mixture")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    # Load reference data for class definitions
    print(f"\n[STEP 1] Loading reference data...")
    class_names, class_ids, col_median = load_reference_data(args.data, min_samples=50)
    n_classes = len(class_names)

    if n_classes == 0:
        print("[ERROR] No valid classes found in reference data!")
        return

    # Load real mixtures
    print(f"\n[STEP 2] Loading real mixture spectra...")
    X_mix, y_mix = load_real_mixtures(args.mixtures, class_names, col_median, n_features=None)

    if len(X_mix) == 0:
        print("[ERROR] No valid mixtures loaded! Check your CSV format.")
        return

    # Get n_features from loaded data
    n_features = X_mix.shape[1]

    # Optionally add synthetic mixtures
    if args.n_mixtures > 0:
        print(f"\n[STEP 3] Generating synthetic augmentation...")
        # Need to reload full reference data for synthetic generation
        df_ref = pd.read_csv(args.data)
        id_col = df_ref.columns[0]
        raw = df_ref[id_col].astype(str)
        nums = raw.str.extract(r'^(\d+)\s*-').astype(int)[0].values

        feat_df = df_ref.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
        X_ref = feat_df.values.astype(np.float64)
        X_ref = np.where(np.isinf(X_ref), np.nan, X_ref)
        X_ref = np.where(np.isnan(X_ref), col_median, X_ref)

        # Drop same columns as reference
        col_std = X_ref.std(axis=0)
        keep_cols = col_std > 1e-10
        X_ref = X_ref[:, keep_cols].astype(np.float32)

        spectra_by_class = {}
        for cls in class_ids:
            mask = (nums == cls)
            spectra_by_class[cls] = X_ref[mask]

        X_syn, y_syn = generate_synthetic_mixtures(
            spectra_by_class, class_ids, class_names,
            n_mixtures=args.n_mixtures,
            add_realistic_augmentation=True
        )

        X_all = np.vstack([X_mix, X_syn])
        y_all = np.vstack([y_mix, y_syn])
        print(f"\n[INFO] Combined dataset: {X_all.shape[0]} samples")
        print(f"         Real mixtures: {len(X_mix)}")
        print(f"         Synthetic: {len(X_syn)}")
    else:
        X_all = X_mix
        y_all = y_mix
        print(f"\n[INFO] Using {len(X_all)} real mixture samples only")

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

    # Inline prediction
    model.eval()
    x = scaler.transform(X_te[idx:idx+1]).astype(np.float32)
    x = np.clip(x, -10, 10)
    xt = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    with torch.no_grad():
        out = model(xt)
        probs = torch.sigmoid(out).cpu().numpy()[0]

    print("\n  PREDICTIONS:")
    for name, prob in zip(class_names, probs):
        status = "PRESENT" if prob >= args.threshold else "absent"
        print(f"    {name:<35} {prob*100:6.2f}%  [{status}]")


if __name__ == "__main__":
    main()
