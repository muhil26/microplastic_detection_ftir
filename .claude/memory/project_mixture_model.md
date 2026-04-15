---
name: Mixture Detection Model Performance
description: Baseline results and improvement strategies for multi-label plastic detection model
type: project
---

**Model:** Multi-label CNN for detecting plastic mixtures in FTIR spectra

**Architecture:** ~242K parameters, 3 ResBlocks, dual pooling (avg+max), sigmoid outputs

**Dataset:**
- 6 classes (PET, PP, PS, PVC, LDPE, HDPE)
- 5000 synthetic mixtures (2-3 plastic combinations)
- Total: 11179 samples (6179 single + 5000 mixtures)
- Train/Val/Test: 8384 / 1397 / 1398

**Baseline Results (80 epochs):**
- Exact Match Accuracy: 77.61%
- Best Validation Loss: 0.1501
- Test Loss: 0.1479
- Per-class F1: 0.88-0.96 (PVC and PS lowest)

**Improvement strategies discussed:**
1. Threshold optimization (currently fixed 0.5)
2. Focal Loss for hard examples
3. Class-weighted BCE (PVC recall 0.831, PS recall 0.849)
4. Increase model capacity (hidden 256→512, add ResBlock)
5. Train longer (120-150 epochs) with label smoothing
6. Label correlation learning (attention/co-occurrence embedding)

**Files:** `mixture_trainer.py`, outputs in `outputs_mixture/`
