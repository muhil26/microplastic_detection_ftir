"""
Microplastics FTIR 1D-CNN Classifier — fixed & robust
======================================================
Keeps only classes with >= min_samples (default 1000).
Includes full data cleaning, NaN detection, and stable training.
"""

import argparse, os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")


# ════════════════════════════════════════════════════════════════════════════
#  1. DATA — load, clean, filter
# ════════════════════════════════════════════════════════════════════════════

def load_and_filter(path, min_samples=1000):
    print(f"[INFO] Loading: {path}")
    df = pd.read_csv(path)
    id_col = df.columns[0]
    raw    = df[id_col].astype(str)
    nums   = raw.str.extract(r'^(\d+)\s*-').astype(int)[0].values

    name_map = {}
    for r, n in zip(raw, nums):
        if n not in name_map:
            name_map[n] = r.split(" - ", 1)[-1].strip()[:35]

    # ── Raw feature matrix ──────────────────────────────────────────────────
    feat_df = df.iloc[:, 1:]

    # Force all columns numeric (coerce bad strings → NaN)
    feat_df = feat_df.apply(pd.to_numeric, errors='coerce')

    X_all = feat_df.values.astype(np.float64)   # use float64 for cleaning

    print(f"[INFO] Raw shape: {X_all.shape}")
    print(f"[INFO] NaN count before cleaning: {np.isnan(X_all).sum()}")
    print(f"[INFO] Inf count before cleaning: {np.isinf(X_all).sum()}")

    # ── Clean: replace inf/nan with column median ───────────────────────────
    X_all = np.where(np.isinf(X_all), np.nan, X_all)
    col_median = np.nanmedian(X_all, axis=0)
    nan_mask   = np.isnan(X_all)
    X_all[nan_mask] = np.take(col_median, np.where(nan_mask)[1])

    # ── Drop constant columns (std == 0 → useless, causes division by zero) ─
    col_std   = X_all.std(axis=0)
    keep_cols = col_std > 1e-10
    print(f"[INFO] Dropping {(~keep_cols).sum()} constant/near-zero-variance columns")
    X_all = X_all[:, keep_cols]

    # ── Convert to float32 now that data is clean ───────────────────────────
    X_all = X_all.astype(np.float32)

    # Final sanity check
    assert not np.isnan(X_all).any(), "NaN still present after cleaning!"
    assert not np.isinf(X_all).any(), "Inf still present after cleaning!"
    print(f"[INFO] Clean feature matrix: {X_all.shape}  "
          f"(range [{X_all.min():.4f}, {X_all.max():.4f}])")

    # ── Filter by class size ────────────────────────────────────────────────
    counts = Counter(nums.tolist())
    keep   = sorted([c for c, n in counts.items() if n >= min_samples])
    drop   = {name_map[c]: counts[c] for c in counts if c not in keep}

    print(f"\n[INFO] Dropping {len(drop)} classes with < {min_samples} samples:")
    for name, cnt in sorted(drop.items(), key=lambda t: t[1], reverse=True):
        print(f"         {name:<42s}  n={cnt}")

    mask        = np.isin(nums, keep)
    X           = X_all[mask]
    y_raw       = nums[mask]
    old2new     = {o: n for n, o in enumerate(keep)}
    y           = np.array([old2new[v] for v in y_raw], dtype=np.int64)
    class_names = [name_map[o] for o in keep]

    cnt = Counter(y.tolist())
    print(f"\n[INFO] Kept {len(class_names)} classes | {len(y)} samples | {X.shape[1]} features")
    for i, name in enumerate(class_names):
        print(f"       [{i}] {name:<42s}  n={cnt[i]}")

    return X, y, class_names


# ════════════════════════════════════════════════════════════════════════════
#  2. PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════

def preprocess(X_tr, X_va, X_te):
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_tr).astype(np.float32)
    Xva = sc.transform(X_va).astype(np.float32)
    Xte = sc.transform(X_te).astype(np.float32)

    # Clip extreme values after scaling (handles edge outliers)
    Xtr = np.clip(Xtr, -10, 10)
    Xva = np.clip(Xva, -10, 10)
    Xte = np.clip(Xte, -10, 10)

    assert not np.isnan(Xtr).any(), "NaN in X_tr after scaling!"
    return Xtr, Xva, Xte, sc


def make_loader(X, y, batch, shuffle):
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    yt = torch.tensor(y, dtype=torch.long)
    return DataLoader(TensorDataset(Xt, yt), batch_size=batch,
                      shuffle=shuffle, pin_memory=(DEVICE.type == "cuda"))


# ════════════════════════════════════════════════════════════════════════════
#  3. MODEL — deeper CNN for 7k features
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


class MicroplasticCNN(nn.Module):
    def __init__(self, n_classes, drop=0.3):
        super().__init__()
        # Input: (B, 1, ~7000)
        # Aggressively downsample in stem
        self.stem = nn.Sequential(
            nn.Conv1d(1,  32, kernel_size=25, stride=2,  padding=12, bias=False),
            nn.BatchNorm1d(32), nn.GELU(),                      # ~3500
            nn.Conv1d(32, 64, kernel_size=15, stride=2,  padding=7,  bias=False),
            nn.BatchNorm1d(64), nn.GELU(),                      # ~1750
            nn.Conv1d(64, 64, kernel_size=9,  stride=2,  padding=4,  bias=False),
            nn.BatchNorm1d(64), nn.GELU(),                      # ~875
        )
        self.res1  = ResBlock(64, 7, drop)
        self.pool1 = nn.MaxPool1d(2)                            # ~437
        self.res2  = ResBlock(64, 5, drop)
        self.pool2 = nn.MaxPool1d(2)                            # ~218
        self.res3  = ResBlock(64, 3, drop)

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
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.res1(x))
        x = self.pool2(self.res2(x))
        x = self.res3(x)
        return self.head(torch.cat([self.gavg(x), self.gmax(x)], dim=1))


# ════════════════════════════════════════════════════════════════════════════
#  4. TRAINING
# ════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_eval(model, loader, crit):
    model.eval()
    tl = corr = tot = 0
    preds, probs, trues = [], [], []
    for Xb, yb in loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        out  = model(Xb)
        loss = crit(out, yb)
        prob = F.softmax(out, dim=1)
        if torch.isfinite(loss): tl += loss.item() * len(yb)
        corr += (out.argmax(1) == yb).sum().item(); tot += len(yb)
        preds.extend(out.argmax(1).cpu().numpy())
        probs.extend(prob.cpu().numpy())
        trues.extend(yb.cpu().numpy())
    return (tl/tot if tot else 0), (corr/tot if tot else 0), \
           np.array(preds), np.array(probs), np.array(trues)


def train_model(model, tr_loader, va_loader, epochs, lr):
    crit   = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3,
                               betas=(0.9, 0.999), eps=1e-8)
    sched  = torch.optim.lr_scheduler.OneCycleLR(
                 opt, max_lr=lr,
                 steps_per_epoch=len(tr_loader),
                 epochs=epochs, pct_start=0.15,
                 anneal_strategy='cos', div_factor=10, final_div_factor=100)
    amp_sc = torch.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    hist = dict(tl=[], vl=[], ta=[], va=[])
    best_acc, best_w = 0.0, None

    print(f"\n{'Ep':>5} {'Tr-Loss':>9} {'Tr-Acc':>8} {'Va-Loss':>9} {'Va-Acc':>8}  {'LR':>10}")
    print("─" * 58)

    for ep in range(1, epochs + 1):
        model.train()
        tl = corr = tot = 0
        nan_batches = 0

        for Xb, yb in tr_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)

            # Extra guard: skip any batch that has NaN (shouldn't happen now)
            if torch.isnan(Xb).any():
                nan_batches += 1; continue

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type,
                                    enabled=(DEVICE.type == "cuda")):
                out  = model(Xb)
                loss = crit(out, yb)

            if not torch.isfinite(loss):
                nan_batches += 1; continue

            amp_sc.scale(loss).backward()
            amp_sc.unscale_(opt)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp_sc.step(opt); amp_sc.update()
            sched.step()

            tl   += loss.item() * len(yb)
            corr += (out.argmax(1) == yb).sum().item()
            tot  += len(yb)

        if nan_batches > 0:
            print(f"  [WARN] ep {ep}: {nan_batches} NaN batches skipped")

        ta = corr / tot if tot else 0
        tl = tl   / tot if tot else 0
        vl, va, *_ = run_eval(model, va_loader, crit)

        hist["tl"].append(tl); hist["vl"].append(vl)
        hist["ta"].append(ta); hist["va"].append(va)

        if va > best_acc:
            best_acc = va
            best_w   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep % 10 == 0 or ep == 1:
            cur_lr = opt.param_groups[0]['lr']
            print(f"{ep:>5}  {tl:>8.4f}  {ta:>7.2%}  {vl:>8.4f}  {va:>7.2%}  {cur_lr:>10.2e}")

    print(f"\n[INFO] Best val accuracy: {best_acc:.2%}")
    model.load_state_dict(best_w)
    return hist


# ════════════════════════════════════════════════════════════════════════════
#  5. PLOTS
# ════════════════════════════════════════════════════════════════════════════

def _dark(ax):
    ax.set_facecolor("#1a1a2e"); ax.tick_params(colors="white")
    for s in ax.spines.values(): s.set_edgecolor("#444")

def plot_training(hist, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0d0d0d")
    ep = range(1, len(hist["tl"]) + 1)
    for ax in axes: _dark(ax)
    axes[0].plot(ep, hist["tl"], "#00e5ff", lw=2, label="Train")
    axes[0].plot(ep, hist["vl"], "#ff6b6b", lw=2, label="Val")
    axes[0].set(title="Loss", xlabel="Epoch"); axes[0].title.set_color("white")
    axes[0].xaxis.label.set_color("white"); axes[0].legend(facecolor="#222", labelcolor="white")
    axes[1].plot(ep, [a*100 for a in hist["ta"]], "#00e5ff", lw=2, label="Train")
    axes[1].plot(ep, [a*100 for a in hist["va"]], "#ff6b6b", lw=2, label="Val")
    axes[1].set(title="Accuracy (%)", xlabel="Epoch"); axes[1].title.set_color("white")
    axes[1].xaxis.label.set_color("white"); axes[1].legend(facecolor="#222", labelcolor="white")
    fig.suptitle("Microplastics 1D-CNN — FTIR", color="white", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    print(f"[INFO] Saved: {path}"); plt.close()

def plot_confusion(cm, names, path):
    n = len(names)
    fig, ax = plt.subplots(figsize=(max(7,n), max(6,n-1)))
    fig.patch.set_facecolor("#0d0d0d"); ax.set_facecolor("#0d0d0d")
    cm_n = cm.astype(float) / cm.sum(1, keepdims=True).clip(1)
    sns.heatmap(cm_n, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=names, yticklabels=names, ax=ax,
                linewidths=0.5, linecolor="#333")
    ax.set_xlabel("Predicted", color="white"); ax.set_ylabel("True", color="white")
    ax.set_title("Confusion Matrix (normalised)", color="white")
    ax.tick_params(colors="white", labelsize=9)
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    print(f"[INFO] Saved: {path}"); plt.close()

def plot_composition(comp, path):
    items  = list(comp.items())
    # sort ascending for horizontal bar (bottom = highest)
    items  = sorted(items, key=lambda t: t[1])
    names  = [i[0] for i in items]
    values = [i[1] * 100 for i in items]
    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.7)))
    fig.patch.set_facecolor("#0d0d0d"); ax.set_facecolor("#111")
    mx = max(values) if max(values) > 0 else 1
    colors = [plt.cm.plasma(v / mx) for v in values]
    bars   = ax.barh(names, values, color=colors, edgecolor="#333", height=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.2f}%", va="center", color="white", fontsize=10)
    ax.set_xlabel("Likelihood (%)", color="white")
    ax.set_title("Microplastic Composition Estimate", color="white", fontsize=13)
    ax.tick_params(colors="white"); ax.set_xlim(0, mx * 1.22)
    for s in ax.spines.values(): s.set_edgecolor("#333")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    print(f"[INFO] Saved: {path}"); plt.close()


# ════════════════════════════════════════════════════════════════════════════
#  6. INFERENCE
# ════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_composition(model, spectrum_raw, scaler, class_names):
    model.eval()
    x  = scaler.transform(spectrum_raw.reshape(1, -1)).astype(np.float32)
    x  = np.clip(x, -10, 10)

    # Verify no NaN before inference
    if np.isnan(x).any():
        print("[WARN] NaN in input spectrum after scaling — replacing with 0")
        x = np.nan_to_num(x, nan=0.0)

    xt    = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    out   = model(xt)
    probs = F.softmax(out, dim=1).cpu().numpy()[0]

    # Safety: replace any NaN probs with uniform
    if np.isnan(probs).any():
        print("[WARN] NaN in model output — using uniform distribution")
        probs = np.ones(len(class_names)) / len(class_names)

    results = dict(sorted(zip(class_names, probs.tolist()),
                           key=lambda t: t[1], reverse=True))

    print("\n" + "═" * 58)
    print("  MICROPLASTIC COMPOSITION ESTIMATE")
    print("═" * 58)
    for name, pct in results.items():
        bar = "█" * int(pct * 40)
        print(f"  {name:<40s} {pct*100:6.2f}%  {bar}")
    print("═" * 58)
    return results


# ════════════════════════════════════════════════════════════════════════════
#  7. MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",        required=True)
    ap.add_argument("--predict",     default=None)
    ap.add_argument("--min_samples", type=int,   default=1000)
    ap.add_argument("--epochs",      type=int,   default=100)
    ap.add_argument("--batch",       type=int,   default=64)
    ap.add_argument("--lr",          type=float, default=1e-3)
    ap.add_argument("--dropout",     type=float, default=0.3)
    ap.add_argument("--save_dir",    default="outputs")
    args = ap.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # Load, clean, filter
    X, y, class_names = load_and_filter(args.data, args.min_samples)
    n_classes = len(class_names)

    # Split
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te   = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    print(f"\n[INFO] Train: {len(y_tr)} | Val: {len(y_va)} | Test: {len(y_te)}")

    # Normalise
    X_tr, X_va, X_te, scaler = preprocess(X_tr, X_va, X_te)

    # Double-check after preprocessing
    for name, arr in [("X_tr", X_tr), ("X_va", X_va), ("X_te", X_te)]:
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError(f"NaN/Inf in {name} after preprocessing!")
    print("[INFO] Data sanity check passed — no NaN/Inf\n")

    # Loaders
    tr_loader = make_loader(X_tr, y_tr, args.batch, True)
    va_loader = make_loader(X_va, y_va, args.batch, False)
    te_loader = make_loader(X_te, y_te, args.batch, False)

    # Model
    model  = MicroplasticCNN(n_classes, args.dropout).to(DEVICE)
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Parameters: {nparams:,}")

    # Train
    hist = train_model(model, tr_loader, va_loader, args.epochs, args.lr)

    # Evaluate
    crit = nn.CrossEntropyLoss()
    te_loss, te_acc, y_pred, y_probs, y_true = run_eval(model, te_loader, crit)

    print(f"\n{'═'*62}")
    print(f"  TEST  |  Loss: {te_loss:.4f}  |  Accuracy: {te_acc:.2%}")
    print(f"{'═'*62}\n")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    # Plots
    plot_training(hist, os.path.join(args.save_dir, "training_curves.png"))
    plot_confusion(confusion_matrix(y_true, y_pred), class_names,
                   os.path.join(args.save_dir, "confusion_matrix.png"))

    # Save
    import joblib
    torch.save({"model_state": model.state_dict(), "class_names": class_names,
                "n_classes": n_classes, "dropout": args.dropout},
               os.path.join(args.save_dir, "microplastic_cnn.pt"))
    joblib.dump(scaler, os.path.join(args.save_dir, "scaler.pkl"))
    print(f"[INFO] Model + scaler saved to {args.save_dir}/")

    # Demo composition on a random test sample
    idx      = np.random.randint(len(X_te))
    spectrum = scaler.inverse_transform(X_te[idx:idx+1])[0]
    true_lbl = class_names[y_te[idx]]
    print(f"\n[DEMO] Random test sample (true: {true_lbl})")
    comp = predict_composition(model, spectrum, scaler, class_names)
    plot_composition(comp, os.path.join(args.save_dir, "composition.png"))

    if args.predict:
        sp2 = pd.read_csv(args.predict, header=None).values.flatten().astype(np.float32)
        comp2 = predict_composition(model, sp2, scaler, class_names)
        plot_composition(comp2, os.path.join(args.save_dir, "composition_predict.png"))


if __name__ == "__main__":
    main()
