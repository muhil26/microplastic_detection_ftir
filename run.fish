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
    set_color yellow; echo -n "  ⚠  "; set_color normal; echo $argv
end

function err_msg
    set_color red; echo -n "  ✗  "; set_color normal; echo $argv
end

function ok
    set_color green; echo -n "  ✓  "; set_color normal; echo $argv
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
set_color cyan; echo -n "  [1]"; set_color normal; echo "  Train the model"
set_color cyan; echo -n "  [2]"; set_color normal; echo "  Evaluate (per-class accuracy & confidence)"
set_color cyan; echo -n "  [3]"; set_color normal; echo "  Predict — pick a plastic by name"
set_color cyan; echo -n "  [4]"; set_color normal; echo "  Predict — pick a random sample"
set_color cyan; echo -n "  [5]"; set_color normal; echo "  Run everything (train → evaluate → predict demo)"
set_color cyan; echo -n "  [6]"; set_color normal; echo "  Predict — from your own CSV file"
set_color cyan; echo -n "  [0]"; set_color normal; echo "  Exit"
echo ""

read -P "  Enter choice [0-6]: " choice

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
    echo ""

    read -P "  Enter plastic name (e.g. LDPE, PET, PP): " plasticname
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

# ── RUN EVERYTHING ────────────────────────────────────────────────────────────
case 5
    divider
    echo ""
    warn "This will train for 100 epochs (~4-5 min on GPU), then evaluate, then predict."
    read -P "  Continue? [y/N]: " confirm
    if not string match -qi "y" $confirm
        info "Cancelled."
        exit 0
    end

    echo ""
    info "Step 1/3 — Training..."
    echo ""
    python microplastics_cnn.py \
        --data $datafile \
        --epochs 100 \
        --batch 64 \
        --save_dir outputs
    if test $status -ne 0; err_msg "Training failed."; exit 1; end

    echo ""
    divider
    info "Step 2/3 — Evaluating..."
    echo ""
    python evaluate_all.py --data $datafile --n_per_class 30
    if test $status -ne 0; err_msg "Evaluation failed."; exit 1; end

    echo ""
    divider
    info "Step 3/3 — Demo prediction..."
    echo ""
    python predict_from_dataset.py --data $datafile --out outputs/composition_result.png
    if test $status -ne 0; err_msg "Prediction failed."; exit 1; end

    echo ""
    divider
    ok "All done! Check the outputs/ folder."

# ── PREDICT FROM YOUR OWN CSV ─────────────────────────────────────────────────
case 6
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

# ── EXIT ──────────────────────────────────────────────────────────────────────
case 0
    echo ""
    info "Goodbye."

case '*'
    echo ""
    err_msg "Invalid choice: '$choice' — please enter 0-6."
    exit 1

end

echo ""
