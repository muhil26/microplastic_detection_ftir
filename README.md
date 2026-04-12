# Microplastics 1D-CNN — FTIR Classifier

## Setup

```bash
pip install torch torchvision numpy pandas scikit-learn matplotlib seaborn joblib
```

## Train

```bash
python microplastics_cnn.py --data your_dataset.csv --epochs 60 --batch 64
```

All outputs go into `outputs/`:
| File | Contents |
|---|---|
| `microplastic_cnn.pt` | Trained model weights + metadata |
| `scaler.pkl` | StandardScaler fitted on training data |
| `training_curves.png` | Loss & accuracy curves |
| `confusion_matrix.png` | Normalised confusion matrix heatmap |
| `composition_demo.png` | Composition bar chart for a random test sample |

## Predict a new spectrum

Prepare a single-row CSV with **only the absorbance values** (same order as training columns, no ID):

```
0.351, 0.351, 0.352, ...
```

Then run:

```bash
python predict.py --spectrum my_sample.csv --top_k 5
```

Output shows percentage likelihood for each microplastic class.

## Dataset format expected

| Column | Example |
|---|---|
| `Sample_ID` (col 0) | `1 - ABS 1. Orange Film` |
| Wavenumber cols | `399.1927`, `399.21`, ... |

The class label is extracted from the **leading integer** before ` - `.

## Model architecture

```
Input (1, n_wavenumbers)
  │
  ├─ Stem Conv1D(1→32, k=15) + BN + ReLU + MaxPool(2)
  ├─ ResBlock(32, k=9)  + MaxPool(2)
  ├─ Conv1D(32→64, k=7) + BN + ReLU
  ├─ ResBlock(64, k=7)  + MaxPool(2)
  ├─ ResBlock(64, k=5)
  ├─ GlobalAvgPool + GlobalMaxPool  →  concat (128,)
  └─ Linear(128→256) → ReLU → Dropout → Linear(256→n_classes)
```

~300 K parameters for ~1869 wavenumber features.

## Hyperparameters

| Param | Default | Notes |
|---|---|---|
| `--epochs` | 60 | Increase to 100+ for best accuracy |
| `--batch` | 64 | Reduce to 32 if GPU OOM |
| `--lr` | 1e-3 | AdamW with cosine annealing |
| `--dropout` | 0.3 | 0.2–0.4 recommended |
