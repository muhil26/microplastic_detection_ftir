# Microplastics 1D-CNN — FTIR Classifier

## Features

- **Single-label classification**: Identify the primary plastic type in a pure sample
- **Mixture detection**: Detect 2-3 plastics present in a mixture (NEW!)

---

## Quick Start

### 1. Setup Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install torch torchvision numpy pandas scikit-learn matplotlib seaborn joblib
```

### 2. Train a Model
Prepare a CSV with `Sample_ID` column (e.g., `1 - ABS...`) and absorbance values, then:
```bash
python microplastics_cnn.py --data your_dataset.csv --epochs 60 --batch 64
```
Outputs saved to `outputs/`: model weights, scaler, and evaluation plots.

### 3. Make Predictitions
Create a single-row CSV with absorbance values only (no header):
```
0.351,0.352,0.353,...
```
Then run:
```bash
python predict.py --spectrum my_sample.csv --top_k 5
```

---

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

---

## Mixture Detection (NEW!)

Detect multiple plastics (2-3) in a single FTIR spectrum sample.

### How it works

1. **Synthetic mixture generation**: Creates training data by linearly combining spectra from 2-3 different plastics (based on Beer-Lambert law — FTIR absorbance is additive)
2. **Multi-label classification**: Model outputs independent probabilities for each plastic class (sigmoid, not softmax)
3. **Threshold detection**: Plastics with probability ≥50% are marked as "PRESENT"

### Train the mixture model

```bash
python mixture_trainer.py --data microplastics_ftir.csv --epochs 80 --batch 32 --n_mixtures 5000
```

Outputs saved to `outputs_mixture/`:
| File | Contents |
|---|---|
| `mixture_cnn.pt` | Trained model weights + metadata |
| `mixture_scaler.pkl` | StandardScaler for preprocessing |
| `training_curves.png` | Loss & accuracy curves |
| `per_class_metrics.png` | Precision/Recall/F1 per plastic |

### Predict a mixture

```bash
python predict_mixture.py --csv my_sample.csv --data microplastics_ftir.csv
```

Example output:
```
  PLASTIC DETECTION RESULTS — MIXTURE ANALYSIS
  =========================================
  ● PET                                      92.34%  [PRESENT ✓]
  ● PP                                       87.12%  [PRESENT ✓]
  ○ HDPE                                     12.45%  [absent]
  ○ PS                                        5.23%  [absent]
  ...
  =========================================
  DETECTED: 2 plastic(s) PRESENT
     → PET, PP
```

### Academic validity

The synthetic mixture approach is scientifically defensible:
- FTIR absorbance follows the **Beer-Lambert law** (linear superposition)
- Characteristic peaks from each plastic appear in mixture spectra
- Published papers use similar synthetic approaches for mixture analysis

Citation suggestion: *Käppler et al., 2016* — microplastics FTIR identification methods

---
