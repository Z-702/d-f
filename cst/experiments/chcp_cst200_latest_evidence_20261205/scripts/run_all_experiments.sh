#!/bin/bash
# Batch run improved Evidence model on all three datasets
# Usage: bash scripts/run_all_experiments.sh

set -e

# Configuration
BASE_DIR="/data01/zixi/ISBI/result/chcp_cst200_latest_evidence_20261205"
CODE_DIR="${BASE_DIR}/code"
CONFIG_DIR="${BASE_DIR}/configs"

# GPU allocation
GPU_CST=0
GPU_BROCA=1
GPU_WERNICKE=2

echo "======================================"
echo "Running Improved Evidence Experiments"
echo "======================================"
echo ""

# Function to run experiment
run_experiment() {
    local config=$1
    local gpu=$2
    local name=$3

    echo "→ Starting ${name} on GPU ${gpu}"

    for fold in 1 2 3; do
        echo "  Fold ${fold}..."
        CUDA_VISIBLE_DEVICES=${gpu} python ${CODE_DIR}/run_improved_evidence.py \
            --config ${config} \
            --fold ${fold} \
            > ${BASE_DIR}/logs/${name}_fold${fold}.log 2>&1 &

        # Wait for this fold to finish before starting next
        # (Remove wait if you want parallel folds on different GPUs)
        wait
    done

    echo "✓ ${name} complete"
}

# Create log directory
mkdir -p ${BASE_DIR}/logs

# Experiment 1: CST 4-way classification
echo ""
echo "=== Experiment 1: CST 4-way Classification ==="
run_experiment \
    ${CONFIG_DIR}/cst_improved.json \
    ${GPU_CST} \
    "CST"

# Experiment 2: AF Broca binary classification
echo ""
echo "=== Experiment 2: AF Broca Binary Classification ==="
run_experiment \
    ${CONFIG_DIR}/af_broca_improved.json \
    ${GPU_BROCA} \
    "AF_Broca"

# Experiment 3: AF Wernicke binary classification
echo ""
echo "=== Experiment 3: AF Wernicke Binary Classification ==="
run_experiment \
    ${CONFIG_DIR}/af_wernicke_improved.json \
    ${GPU_WERNICKE} \
    "AF_Wernicke"

echo ""
echo "======================================"
echo "All experiments complete!"
echo "======================================"
echo ""
echo "To aggregate results, run:"
echo "  python ${CODE_DIR}/aggregate_results.py"
