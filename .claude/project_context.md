# Project Context: Microplastic FTIR Mixture Detection
## Last Updated: 2026-04-15

---

## Where We Left Off

### Completed Work

1. **Tested existing model** with synthetic mixture
   - Created `test_mixture.py` - generates test mixtures and runs prediction
   - Model detected 3 plastics (PP 98%, HDPE 89%, PS 64%) in synthetic test
   - Fixed bug in `predict_mixture.py:180` (UnboundLocalError in plot_composition)

2. **Created scaler for existing model**
   - `create_scaler.py` generates `outputs_mixture/mixture_scaler.pkl` from training data

3. **Enhanced `mixture_trainer.py` with realistic augmentation:**
   - Baseline shifts (linear drift, slope 0-0.05)
   - Peak shifts (±2 cm⁻¹ wavenumber)
   - Path length variation (scaling 0.85-1.15)
   - Higher Gaussian noise (3x original)

4. **Simplified training pipeline**
   - Removed held-out class evaluation (not needed - only 6 classes have enough data)
   - Training now uses all 6 available classes

### Current State of Files

| File | Status | Notes |
|------|--------|-------|
| `mixture_trainer.py` | ✅ Modified | Realistic augmentation added, simplified for 6 classes |
| `predict_mixture.py` | ✅ Fixed | Bug fixed at line 180 |
| `test_mixture.py` | ✅ Created | Test script for synthetic mixtures |
| `create_scaler.py` | ✅ Created | Generates scaler from training data |
| `outputs_mixture/mixture_cnn.pt` | ⚠️ Old model | Trained WITHOUT realistic augmentation |
| `outputs_mixture/mixture_scaler.pkl` | ✅ Created | Scaler for current model |

### What Needs to Happen Next

**Next step: Retrain the model with realistic augmentation**

```fish
source venv/bin/activate.fish
python mixture_trainer.py --data microplastics_ftir.csv --epochs 80 --batch 32
```

This will:
- Train on 6 classes: PET, PP, PS, PVC, LDPE, HDPE
- Generate 5000 synthetic mixtures with realistic augmentation
- Save new model to `outputs_mixture/mixture_cnn.pt`
- Save scaler to `outputs_mixture/mixture_scaler.pkl`
- Generate training curves and metrics plots

After training, test with:
```fish
python test_mixture.py
```

---

## Project Background

### User Constraints
- No lab access - cannot collect real mixture FTIR spectra
- Only 6 classes have enough samples (≥100) for training
- Thesis is computational/ML-focused, not experimental

### The 6 Training Classes
1. PET - Polyethylene Terephthalate
2. PP - Polypropylene  
3. PS - Polystyrene
4. PVC - Polyvinyl Chloride
5. LDPE - Low-Density Polyethylene
6. HDPE - High-Density Polyethylene

### Thesis Approach
Frame as: **"A Deep Learning Framework for Microplastic Mixture Detection: Proof-of-Concept Using Synthetic FTIR Spectra"**

- Synthetic mixtures based on Beer-Lambert law (additive absorbance)
- Realistic augmentation to simulate instrument variations
- Acknowledge lab validation as future work

---

## Technical Details

### Model Architecture
- Multi-label CNN with sigmoid activation
- Binary Cross Entropy loss (BCEWithLogitsLoss)
- ~300K parameters, 7089 input features

### Realistic Augmentation Details
```python
# Applied to each synthetic mixture:
baseline = np.linspace(0, random_slope, len(spectrum))  # Drift
spectrum = np.pad(spectrum, shift, mode='edge')         # Peak shift
spectrum *= random.uniform(0.85, 1.15)                  # Thickness
spectrum += normal(0, noise_std*3)                      # Noise
```

### Commands (Fish Shell)
```fish
# Activate environment
source venv/bin/activate.fish

# Train new model
python mixture_trainer.py --data microplastics_ftir.csv --epochs 80 --batch 32

# Test on synthetic mixture
python test_mixture.py

# Test on custom CSV
python predict_mixture.py --csv my_sample.csv --data microplastics_ftir.csv
```
