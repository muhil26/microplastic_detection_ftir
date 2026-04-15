#!/usr/bin/env fish

function header
    echo ""
    set_color --bold cyan
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  Microplastics FTIR Classifier"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    set_color normal
    echo ""
end

function divider
    set_color cyan
    echo "  ──────────────────────────────────────────────────"
    set_color normal
end

function info
    set_color green; echo -n "  ► "; set_color normal; echo $argv
end

function warn
    set_color yellow; echo -n "  [!] "; set_color normal; echo $argv
end

function err_msg
    set_color red; echo -n "  [X] "; set_color normal; echo $argv
end

function ok
    set_color green; echo -n "  [OK]"; set_color normal; echo $argv
end

# ── activate venv ─────────────────────────────────────────────────────────────
header

info "Activating virtual environment..."
if test -f venv/bin/activate.fish
    source venv/bin/activate.fish
    ok "venv activated"
else
    err_msg "venv/bin/activate.fish not found."
    err_msg "Run this script from inside the microplastics/ folder."
    exit 1
end

set datafile "microplastics_ftir.csv"
if not test -f $datafile
    err_msg "Dataset not found: $datafile"
    exit 1
end
ok "Dataset found: $datafile"

# ── menu ──────────────────────────────────────────────────────────────────────
echo ""
set_color --bold; echo "  What do you want to do?"; set_color normal
echo ""
set_color cyan; echo -n "  [1]"; set_color normal; echo "  Train single-label model"
set_color cyan; echo -n "  [2]"; set_color normal; echo "  Evaluate (per-class accuracy & confidence)"
set_color cyan; echo -n "  [3]"; set_color normal; echo "  Predict — pick a plastic by name"
set_color cyan; echo -n "  [4]"; set_color normal; echo "  Predict — pick a random sample"
set_color cyan; echo -n "  [5]"; set_color normal; echo "  Predict — from your own CSV file"
echo ""
set_color yellow; echo -n "  MIXTURE DETECTION (2-3 plastics)"
set_color normal; echo ""
set_color cyan; echo -n "  [6]"; set_color normal; echo "  Train MIXTURE detection model"
set_color cyan; echo -n "  [7]"; set_color normal; echo "  Predict MIXTURE from your CSV"
echo ""
set_color cyan; echo -n "  [0]"; set_color normal; echo "  Exit"
echo ""

read -P "  Enter choice [0-7]: " choice

switch $choice

# ── TRAIN ─────────────────────────────────────────────────────────────────────
case 1
    divider
    echo ""
    read -P "  Epochs     [press Enter for 100]: " epochs
    if test -z "$epochs"; set epochs 100; end

    read -P "  Batch size [press Enter for  64]: " batch
    if test -z "$batch"; set batch 64; end

    if test $batch -lt 8
        warn "Batch size too small — setting to 8"
        set batch 8
    end

    echo ""
    info "Starting training: $epochs epochs, batch size $batch"
    echo ""
    python microplastics_cnn.py \
        --data $datafile \
        --epochs $epochs \
        --batch $batch \
        --save_dir outputs

    if test $status -eq 0
        echo ""
        ok "Training complete. Outputs saved to outputs/"
        info "outputs/microplastic_cnn.pt  — model weights"
        info "outputs/scaler.pkl           — data normaliser"
        info "outputs/training_curves.png  — loss & accuracy plot"
        info "outputs/confusion_matrix.png — per-class heatmap"
        info "outputs/composition.png      — demo prediction chart"
    else
        err_msg "Training failed. Check the error above."
    end

# ── EVALUATE ──────────────────────────────────────────────────────────────────
case 2
    divider
    echo ""
    if not test -f outputs/microplastic_cnn.pt
        warn "No trained model found. Run option [1] first."
        exit 1
    end

    read -P "  Samples per class [press Enter for 30]: " n
    if test -z "$n"; set n 30; end

    echo ""
    info "Evaluating model on $n samples per class..."
    echo ""
    python evaluate_all.py \
        --data $datafile \
        --n_per_class $n

    if test $status -eq 0
        echo ""
        ok "Evaluation complete."
        info "Chart saved to outputs/confidence_by_class.png"
    else
        err_msg "Evaluation failed."
    end

# ── PREDICT BY NAME ───────────────────────────────────────────────────────────
case 3
    divider
    echo ""
    if not test -f outputs/microplastic_cnn.pt
        warn "No trained model found. Run option [1] first."
        exit 1
    end

    echo "  Available classes:"
    set_color cyan; echo -n "    PET  "; set_color normal; echo "PET plastic (bottles)"
    set_color cyan; echo -n "    PP   "; set_color normal; echo "Polypropylene (straws)"
    set_color cyan; echo -n "    PS   "; set_color normal; echo "Polystyrene (coffee lids)"
    set_color cyan; echo -n "    PVC  "; set_color normal; echo "PVC (raincoats, pipes)"
    set_color cyan; echo -n "    LDPE "; set_color normal; echo "Low-density polyethylene"
    set_color cyan; echo -n "    HDPE "; set_color normal; echo "High-density polyethylene"
    set_color cyan; echo -n "    PA   "; set_color normal; echo "Polyamide (nylon)"
    set_color cyan; echo -n "    EVA  "; set_color normal; echo "Ethylene-vinyl acetate"
    set_color cyan; echo -n "    TPU  "; set_color normal; echo "Thermoplastic polyurethane"
    set_color cyan; echo -n "    PMMA "; set_color normal; echo "Polymethyl methacrylate"
    set_color cyan; echo -n "    PTFE "; set_color normal; echo "Polytetrafluoroethylene"
    set_color cyan; echo -n "    PUR  "; set_color normal; echo "Polyurethane"
    echo ""

    read -P "  Enter plastic name (e.g. LDPE, PET, PP, PA, EVA, TPU): " plasticname
    if test -z "$plasticname"
        err_msg "No name entered."
        exit 1
    end

    echo ""
    info "Predicting composition for: $plasticname"
    echo ""
    python predict_from_dataset.py \
        --data $datafile \
        --name "$plasticname" \
        --out outputs/composition_result.png

    if test $status -eq 0
        echo ""
        ok "Prediction complete."
        info "Chart saved to outputs/composition_result.png"
    else
        err_msg "Prediction failed. Is the name spelled correctly?"
    end

# ── PREDICT RANDOM ────────────────────────────────────────────────────────────
case 4
    divider
    echo ""
    if not test -f outputs/microplastic_cnn.pt
        warn "No trained model found. Run option [1] first."
        exit 1
    end

    info "Picking a random sample from the trained classes..."
    echo ""
    python predict_from_dataset.py \
        --data $datafile \
        --out outputs/composition_result.png

    if test $status -eq 0
        echo ""
        ok "Prediction complete."
        info "Chart saved to outputs/composition_result.png"
    else
        err_msg "Prediction failed."
    end

# ── PREDICT FROM YOUR OWN CSV (SINGLE-LABEL) ──────────────────────────────────
case 5
    divider
    echo ""
    if not test -f outputs/microplastic_cnn.pt
        warn "No trained model found. Run option [1] first."
        exit 1
    end

    set_color --bold; echo "  How your CSV file should look:"; set_color normal
    echo ""
    echo "  • One row of absorbance values only"
    echo "  • No header row, no Sample_ID column"
    echo "  • Exactly 7089 comma-separated numbers"
    echo "  • Same wavenumber order as your training data"
    echo ""
    echo "  Example (first few values):"
    set_color cyan
    echo "  0.3515,0.3515,0.3516,0.3518,0.3521, ..."
    set_color normal
    echo ""
    read -P "  Enter path to your CSV file: " csvpath

    if test -z "$csvpath"
        err_msg "No path entered."
        exit 1
    end

    if not test -f "$csvpath"
        err_msg "File not found: $csvpath"
        err_msg "Check the path and try again."
        exit 1
    end

    echo ""
    info "Running prediction on: $csvpath"
    echo ""
    python predict_unknown.py \
        --csv "$csvpath" \
        --data $datafile \
        --model outputs/microplastic_cnn.pt \
        --scaler outputs/scaler.pkl \
        --out outputs/composition_unknown.png

    if test $status -eq 0
        echo ""
        ok "Prediction complete."
        info "Chart saved to outputs/composition_unknown.png"
    else
        err_msg "Prediction failed. Check that your CSV has exactly 7089 columns."
    end

# ── TRAIN MIXTURE MODEL ───────────────────────────────────────────────────────
case 6
    divider
    echo ""
    info "Training MIXTURE DETECTION model..."
    echo ""
    warn "This will generate synthetic mixtures and train a multi-label model."
    read -P "  Epochs [press Enter for 80]: " epochs
    if test -z "$epochs"; set epochs 80; end

    read -P "  Number of mixtures [press Enter for 5000]: " n_mix
    if test -z "$n_mix"; set n_mix 5000; end

    echo ""
    python mixture_trainer.py \
        --data $datafile \
        --epochs $epochs \
        --batch 32 \
        --n_mixtures $n_mix \
        --save_dir outputs_mixture

    if test $status -eq 0
        echo ""
        ok "Mixture model training complete!"
        info "outputs_mixture/mixture_cnn.pt     — mixture detection model"
        info "outputs_mixture/mixture_scaler.pkl — scaler"
        info "outputs_mixture/training_curves.png — training plot"
    else
        err_msg "Training failed. Check errors above."
    end

# ── PREDICT MIXTURE ───────────────────────────────────────────────────────────
case 7
    divider
    echo ""
    if not test -f outputs_mixture/mixture_cnn.pt
        warn "No mixture model found. Run option [6] first."
        exit 1
    end

    set_color --bold; echo "  How your CSV file should look:"; set_color normal
    echo ""
    echo "  • One row of absorbance values only"
    echo "  • No header row, no Sample_ID column"
    echo "  • Exactly 7089 comma-separated numbers"
    echo ""
    echo "  Example:"
    set_color cyan
    echo "  0.3515,0.3515,0.3516,0.3518,0.3521, ..."
    set_color normal
    echo ""
    read -P "  Enter path to your CSV file: " csvpath

    if test -z "$csvpath"
        err_msg "No path entered."
        exit 1
    end

    if not test -f "$csvpath"
        err_msg "File not found: $csvpath"
        exit 1
    end

    echo ""
    info "Detecting plastics in mixture: $csvpath"
    echo ""
    python predict_mixture.py \
        --csv "$csvpath" \
        --data $datafile \
        --model outputs_mixture/mixture_cnn.pt \
        --scaler outputs_mixture/mixture_scaler.pkl \
        --out outputs_mixture/mixture_result.png \
        --threshold 0.5

    if test $status -eq 0
        echo ""
        ok "Mixture detection complete."
        info "Chart saved to outputs_mixture/mixture_result.png"
    else
        err_msg "Prediction failed. Check that your CSV has exactly 7089 columns."
    end

# ── EXIT ──────────────────────────────────────────────────────────────────────
case 0
    echo ""
    info "Goodbye."

case '*'
    echo ""
    err_msg "Invalid choice: '$choice' — please enter 0-7."
    exit 1

end

echo ""
