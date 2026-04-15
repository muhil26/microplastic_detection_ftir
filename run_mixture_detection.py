"""
Microplastics Mixture Detection — Interactive Menu
===================================================
Unified interface for training and predicting plastic mixtures.

Options:
1. Train on synthetic mixtures (generated from individual plastic spectra)
2. Train on real verified mixture dataset (user-provided CSV)
3. Predict plastics in a mixture sample
"""

import os
import sys
import subprocess
import argparse

# ════════════════════════════════════════════════════════════════════════════
#  File Paths & Checks
# ════════════════════════════════════════════════════════════════════════════

DEFAULT_FTIR_DATA = "microplastics_ftir.csv"
DEFAULT_REAL_MIXTURES = "real_mixtures.csv"
MODEL_DIR = "outputs_mixture"
MODEL_PATH = os.path.join(MODEL_DIR, "mixture_cnn.pt")
SCALER_PATH = os.path.join(MODEL_DIR, "mixture_scaler.pkl")


def check_file_exists(filepath, description):
    """Check if file exists, return path or None."""
    if os.path.exists(filepath):
        print(f"[OK] Found {description}: {filepath}")
        return filepath
    return None


def prompt_for_path(description, default=None):
    """Prompt user to enter a file path."""
    if default:
        prompt = f"Enter path to {description} [{default}]: "
    else:
        prompt = f"Enter path to {description}: "

    path = input(prompt).strip()
    if not path and default:
        return default
    return path


def verify_ftir_data():
    """Ensure FTIR data file is available."""
    path = check_file_exists(DEFAULT_FTIR_DATA, "individual plastic FTIR data")
    if path:
        return path

    print(f"\n[!] Individual plastic FTIR data not found: {DEFAULT_FTIR_DATA}")
    print("    This file should contain pure plastic spectra for synthetic mixture generation.")

    while True:
        path = prompt_for_path("individual plastic FTIR data", DEFAULT_FTIR_DATA)
        if os.path.exists(path):
            print(f"[OK] Using: {path}")
            return path
        print(f"[!] File not found. Please enter a valid path.")


def verify_real_mixtures():
    """Check if real mixture dataset exists."""
    # Check default location
    path = check_file_exists(DEFAULT_REAL_MIXTURES, "real mixture dataset")
    if path:
        return path

    # Also check common alternatives
    alternatives = ["real_mixtures_verified.csv", "mixture_data.csv", "mixtures.csv"]
    for alt in alternatives:
        path = check_file_exists(alt, "real mixture dataset")
        if path:
            return path

    return None


def verify_model_trained():
    """Check if a trained model exists."""
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        print(f"[OK] Found trained model: {MODEL_PATH}")
        return True
    return False


# ════════════════════════════════════════════════════════════════════════════
#  Option 1: Train on Synthetic Mixtures
# ════════════════════════════════════════════════════════════════════════════

def train_synthetic_mixtures():
    """
    Train model using synthetic mixtures generated from individual plastic spectra.
    """
    print("\n" + "=" * 70)
    print("  OPTION 1: TRAIN ON SYNTHETIC MIXTURES")
    print("=" * 70)
    print("\nThis will generate synthetic mixture spectra by combining individual")
    print("plastic FTIR spectra with realistic augmentations (baseline shifts,")
    print("peak shifts, noise) and train the model on them.")

    # Verify FTIR data
    ftir_path = verify_ftir_data()

    print("\n--- Training Configuration ---")
    epochs = input("Number of epochs [80]: ").strip() or "80"
    batch_size = input("Batch size [32]: ").strip() or "32"
    n_mixtures = input("Number of synthetic mixtures to generate [5000]: ").strip() or "5000"
    use_realistic_aug = input("Use realistic augmentation? (y/n) [y]: ").strip().lower()
    use_realistic_aug = use_realistic_aug != 'n'

    cmd = [
        sys.executable, "mixture_trainer.py",
        "--data", ftir_path,
        "--epochs", epochs,
        "--batch", batch_size,
        "--n_mixtures", n_mixtures,
        "--save_dir", MODEL_DIR,
    ]

    if use_realistic_aug:
        cmd.append("--realistic_aug")

    print("\n" + "-" * 70)
    print(f"Running: {' '.join(cmd)}")
    print("-" * 70 + "\n")

    result = subprocess.run(cmd)

    if result.returncode == 0:
        print("\n[SUCCESS] Training completed!")
        print(f"        Model saved to: {MODEL_DIR}/")
    else:
        print(f"\n[ERROR] Training failed with exit code {result.returncode}")


# ════════════════════════════════════════════════════════════════════════════
#  Option 2: Train on Real Verified Mixtures
# ════════════════════════════════════════════════════════════════════════════

def train_real_mixtures():
    """
    Train model using real verified mixture dataset.
    """
    print("\n" + "=" * 70)
    print("  OPTION 2: TRAIN ON REAL VERIFIED MIXTURES")
    print("=" * 70)
    print("\nThis trains the model on experimentally measured mixture spectra")
    print("with known plastic compositions.")
    print("\nExpected CSV format:")
    print("  Sample_ID,399.19,401.12,...")
    print("  MIX001 - PET PP,,0.42,...")
    print("  MIX002 - PET PVC HDPE,,0.31,...")

    # Check for existing real mixture file
    mixture_path = verify_real_mixtures()

    if not mixture_path:
        print("\n[!] No real mixture dataset found.")
        print("    Please provide the path to your verified mixture CSV file.")
        print("    (The file should contain FTIR spectra of known plastic mixtures)")

        while True:
            mixture_path = prompt_for_path("real mixture dataset")
            if os.path.exists(mixture_path):
                print(f"[OK] Using: {mixture_path}")
                break
            print(f"[!] File not found. Please enter a valid path.")
    else:
        print(f"\n[OK] Using real mixture dataset: {mixture_path}")

    # Also need individual plastic data for class reference
    print("\n--- Additional Requirements ---")
    print("Individual plastic spectra are also needed for class definitions.")
    ftir_path = verify_ftir_data()

    print("\n--- Training Configuration ---")
    epochs = input("Number of epochs [100]: ").strip() or "100"
    batch_size = input("Batch size [32]: ").strip() or "32"
    combine_synthetic = input("Also generate synthetic mixtures for augmentation? (y/n) [n]: ").strip().lower()
    n_synthetic = "0"
    if combine_synthetic == 'y':
        n_synthetic = input("Number of synthetic mixtures [2000]: ").strip() or "2000"

    cmd = [
        sys.executable, "mixture_trainer_real.py",
        "--mixtures", mixture_path,
        "--data", ftir_path,
        "--epochs", epochs,
        "--batch", batch_size,
        "--save_dir", MODEL_DIR,
    ]

    if n_synthetic != "0":
        cmd.extend(["--n_mixtures", n_synthetic])

    print("\n" + "-" * 70)
    print(f"Running: {' '.join(cmd)}")
    print("-" * 70 + "\n")

    # Check if real trainer script exists
    if not os.path.exists("mixture_trainer_real.py"):
        print("\n[!] Real mixture trainer script not found: mixture_trainer_real.py")
        print("    This script is needed to train on real mixture data.")
        print("    Please ensure the script is available in the current directory.")
        return

    result = subprocess.run(cmd)

    if result.returncode == 0:
        print("\n[SUCCESS] Training on real mixtures completed!")
        print(f"        Model saved to: {MODEL_DIR}/")
    else:
        print(f"\n[ERROR] Training failed with exit code {result.returncode}")


# ════════════════════════════════════════════════════════════════════════════
#  Option 3: Predict Mixture Composition
# ════════════════════════════════════════════════════════════════════════════

def predict_mixture():
    """
    Predict plastic composition of a mixture sample.
    """
    print("\n" + "=" * 70)
    print("  OPTION 3: PREDICT MIXTURE COMPOSITION")
    print("=" * 70)
    print("\nAnalyze an FTIR spectrum to detect which plastics are present.")

    # Check if model is trained
    if not verify_model_trained():
        print("\n[!] No trained model found!")
        print("    Please train the model first using Option 1 or Option 2.")

        choice = input("\nWould you like to train now? (y/n): ").strip().lower()
        if choice == 'y':
            print("\nSelect training type:")
            print("  1. Synthetic mixtures (from individual plastic data)")
            print("  2. Real verified mixture dataset")
            subchoice = input("Enter choice [1]: ").strip() or "1"

            if subchoice == "1":
                train_synthetic_mixtures()
            else:
                train_real_mixtures()

            # Re-check model
            if not verify_model_trained():
                print("\n[!] Training did not produce a valid model. Exiting.")
                return
        else:
            print("\nExiting. Please train the model before running predictions.")
            return

    # Get sample file path
    print("\n--- Sample File ---")
    print("Enter the path to your sample CSV file containing FTIR spectrum.")
    print("(Single row with absorbance values at each wavenumber)")

    while True:
        sample_path = prompt_for_path("sample spectrum CSV")
        if os.path.exists(sample_path):
            print(f"[OK] Using sample: {sample_path}")
            break
        print(f"[!] File not found. Please enter a valid path.")

    # Get data file for column medians
    ftir_path = verify_ftir_data()

    # Optional: output path
    out_path = input("\nOutput image path [outputs_mixture/result.png]: ").strip()
    if not out_path:
        out_path = os.path.join(MODEL_DIR, "result.png")

    # Optional: threshold
    threshold = input("Detection threshold (0-1) [0.5]: ").strip()
    if not threshold:
        threshold = "0.5"

    cmd = [
        sys.executable, "predict_mixture.py",
        "--csv", sample_path,
        "--data", ftir_path,
        "--model", MODEL_PATH,
        "--scaler", SCALER_PATH,
        "--out", out_path,
        "--threshold", threshold,
    ]

    print("\n" + "-" * 70)
    print(f"Running: {' '.join(cmd)}")
    print("-" * 70 + "\n")

    result = subprocess.run(cmd)

    if result.returncode == 0:
        print(f"\n[SUCCESS] Prediction complete!")
        print(f"        Results chart: {out_path}")
    else:
        print(f"\n[ERROR] Prediction failed with exit code {result.returncode}")


# ════════════════════════════════════════════════════════════════════════════
#  Main Menu
# ════════════════════════════════════════════════════════════════════════════

def print_menu():
    """Display main menu."""
    print("\n")
    print("=" * 70)
    print("  MICROPLASTICS MIXTURE DETECTION — MAIN MENU")
    print("=" * 70)
    print("\n  Select an option:")
    print("\n  1. Train on synthetic mixtures")
    print("     Generate mixtures from individual plastic FTIR spectra and train")
    print("\n  2. Train on real verified mixtures")
    print("     Train using experimentally measured mixture data")
    print("\n  3. Predict mixture composition")
    print("     Analyze a sample spectrum to detect plastics present")
    print("\n  4. Exit")
    print("=" * 70)


def main():
    """Main entry point."""
    print("\n" + "=" * 70)
    print("  Welcome to Microplastics Mixture Detection System")
    print("=" * 70)

    while True:
        print_menu()
        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == "1":
            train_synthetic_mixtures()
        elif choice == "2":
            train_real_mixtures()
        elif choice == "3":
            predict_mixture()
        elif choice == "4":
            print("\n[INFO] Exiting. Goodbye!")
            break
        else:
            print("\n[!] Invalid choice. Please enter 1, 2, 3, or 4.")

        # Ask if user wants to continue
        cont = input("\nReturn to main menu? (y/n) [y]: ").strip().lower()
        if cont == 'n':
            print("\n[INFO] Exiting. Goodbye!")
            break


if __name__ == "__main__":
    main()
