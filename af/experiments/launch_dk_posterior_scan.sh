#!/bin/bash
# Batch launch DK posterior ROI scan with GPU acceleration
# Usage: bash launch_dk_posterior_scan.sh

set -e

RESULT_DIR="/data01/zixi/ISBI/result"
SOURCE_SCRIPT="${RESULT_DIR}/chcp_af_lana_wm3mm200_20261130/code/run_lana_wm.py"
TIMESTAMP=$(date +%Y%m%d)

# Check source script exists
if [ ! -f "$SOURCE_SCRIPT" ]; then
    echo "❌ Source script not found: $SOURCE_SCRIPT"
    exit 1
fi

echo "=================================================="
echo "🚀 DK Posterior ROI Scan - Batch Launcher"
echo "=================================================="
echo "Source: $SOURCE_SCRIPT"
echo "Date: $TIMESTAMP"
echo ""

# Define experiments: ROI_NAME DK_LABEL GPU_ID
EXPERIMENTS=(
    "pSTG superiortemporal 1"
    "pMTG middletemporal 3"
    "pSTS bankssts 1"
)

for exp in "${EXPERIMENTS[@]}"; do
    read -r ROI_NAME DK_LABEL GPU_ID <<< "$exp"

    RUN_NAME="chcp_af_dk_${ROI_NAME}_wm3mm_${TIMESTAMP}"
    RUN_DIR="${RESULT_DIR}/${RUN_NAME}"
    CODE_DIR="${RUN_DIR}/code"
    NEW_SCRIPT="${CODE_DIR}/run_dk_${ROI_NAME}.py"
    LOG_FILE="${RUN_DIR}/train.log"

    echo "📋 Preparing: $ROI_NAME"
    echo "   ROI: DK $DK_LABEL"
    echo "   GPU: $GPU_ID"
    echo "   Output: $RUN_DIR"

    # Create directories
    mkdir -p "$CODE_DIR"

    # Copy and modify script
    echo "   Copying script..."
    cp "$SOURCE_SCRIPT" "$NEW_SCRIPT"

    # Modify script with sed
    # 1. Enable GPU
    sed -i "s/CUDA_VISIBLE_DEVICES=\"\"/CUDA_VISIBLE_DEVICES=\"${GPU_ID}\"/" "$NEW_SCRIPT"
    sed -i "s/gpus=0/gpus=1/" "$NEW_SCRIPT"

    # 2. Change output directory
    # This requires modifying ROOT or run path - depends on script structure
    # For now, we'll pass it via environment variable or symlink

    # 3. Modify posterior compartment description (cosmetic, for record)
    if [ "$DK_LABEL" = "superiortemporal" ]; then
        POSTERIOR_DESC="DK superiortemporal (pSTG) posterior to Heschl 5th percentile"
    elif [ "$DK_LABEL" = "middletemporal" ]; then
        POSTERIOR_DESC="DK middletemporal (pMTG) posterior to Heschl 5th percentile"
    elif [ "$DK_LABEL" = "bankssts" ]; then
        POSTERIOR_DESC="DK bankssts (pSTS) posterior to Heschl 5th percentile"
    fi

    # Note: The actual ROI selection logic in run_lana_wm.py uses LanA atlas
    # To use DK labels instead, we need to modify the core logic
    # This is complex - let's create a simpler wrapper

    echo "   ⚠️  Script copied but requires manual modification for DK ROI selection"
    echo ""
done

echo "=================================================="
echo "⚠️  Important Next Steps:"
echo "=================================================="
echo ""
echo "The LanA script uses surface probability mapping, not simple DK labels."
echo "To scan different DK posterior ROIs, we need to:"
echo ""
echo "1. Modify the label generation logic to:"
echo "   - Skip LanA atlas loading"
echo "   - Use DK labels directly (superiortemporal, middletemporal, bankssts)"
echo "   - Apply the same posterior Y threshold"
echo ""
echo "2. This requires editing the annotation() and make_volumes() functions"
echo ""
echo "Would you like me to:"
echo "  A) Create a simpler script that reuses existing DK labels + BOLD data"
echo "  B) Provide sed commands to patch the specific functions"
echo "  C) Write a wrapper that modifies labels post-hoc"
echo ""
