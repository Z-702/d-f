#!/usr/bin/env python3
"""
Phase 2: Extract and process STORY-MATH contrast (Map 69).

Based on pilot analysis, Map 69 shows the strongest STORY>MATH activation:
- Mean Cohen's d: 0.391
- 33.3% vertices > 0.5 (medium effect)
- 21.3% vertices > 0.8 (large effect)
"""

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Paths
ROOT = Path("/data01/zixi/ISBI/result")
DATA_DIR = Path("/data01/zixi/ISBI/data/hcp_s1200")
PILOT_DIR = ROOT / "chcp_hcp_story_math_pilot10_20261202"
OUTPUT = ROOT / "chcp_hcp_story_math_map69_20261202"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Map index (from pilot analysis)
STORY_MATH_MAP_IDX = 69

# LanA for comparison
LANA_RUN = ROOT / "chcp_af_lana_wm3mm200_20261130"
FREESURFER = Path("/data01/zixi/ISBI/subjects")

# Test subjects
LANA_PROTOCOL = json.load(open(LANA_RUN / "protocol.json"))
TEST_SUBJECTS = LANA_PROTOCOL["subjects"][:10]

print("=" * 80)
print("🧠 HCP STORY-MATH Processing (Map 69)")
print("=" * 80)
print(f"Map index: {STORY_MATH_MAP_IDX}")
print(f"Test subjects: {len(TEST_SUBJECTS)}")
print()


def load_story_math_map():
    """Load the STORY-MATH contrast map."""
    print("📂 Loading HCP data...")

    # Load from saved npz
    maps_file = PILOT_DIR / "hcp_all_maps.npz"
    data = np.load(maps_file)['data']

    print(f"   Total maps: {data.shape[0]}")
    print(f"   Total vertices: {data.shape[1]}")

    # Extract STORY-MATH map
    story_math = data[STORY_MATH_MAP_IDX]

    print(f"\n✓ Extracted Map {STORY_MATH_MAP_IDX} (STORY > MATH)")
    print(f"   Mean: {story_math.mean():.3f}")
    print(f"   Std:  {story_math.std():.3f}")
    print(f"   Min:  {story_math.min():.3f}")
    print(f"   Max:  {story_math.max():.3f}")
    print(f"   P50:  {np.percentile(story_math, 50):.3f}")
    print(f"   P75:  {np.percentile(story_math, 75):.3f}")
    print(f"   P90:  {np.percentile(story_math, 90):.3f}")
    print(f"   P95:  {np.percentile(story_math, 95):.3f}")

    return story_math, data


def analyze_thresholds(story_math):
    """Analyze different thresholds for ROI definition."""
    print("\n📊 Analyzing threshold options...")

    thresholds = [0.3, 0.5, 0.8, 1.0]
    threshold_stats = []

    for thresh in thresholds:
        activated = story_math > thresh
        n_verts = activated.sum()
        pct = 100 * n_verts / len(story_math)

        # Check what percentile this threshold corresponds to
        percentile = stats.percentileofscore(story_math, thresh)

        threshold_stats.append({
            'threshold': thresh,
            'n_vertices': int(n_verts),
            'percent': pct,
            'percentile': percentile
        })

        print(f"   Cohen's d > {thresh:.1f}: {n_verts:5d} vertices ({pct:5.1f}%) "
              f"[{percentile:.1f}th percentile]")

    # Plot distribution with thresholds
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax1.hist(story_math, bins=100, alpha=0.7, edgecolor='black')
    colors = ['green', 'orange', 'red', 'darkred']
    for thresh, color in zip(thresholds, colors):
        ax1.axvline(thresh, color=color, linestyle='--', linewidth=2,
                   label=f'd > {thresh:.1f}')
    ax1.set_xlabel("Cohen's d (STORY > MATH)")
    ax1.set_ylabel("Frequency")
    ax1.set_title("HCP S1200 STORY-MATH Distribution (Map 69)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Cumulative distribution
    sorted_vals = np.sort(story_math)
    cumulative = np.arange(len(sorted_vals)) / len(sorted_vals)
    ax2.plot(sorted_vals, 100 * cumulative, linewidth=2)
    for thresh, color in zip(thresholds, colors):
        pct = 100 * (story_math > thresh).mean()
        ax2.axvline(thresh, color=color, linestyle='--', linewidth=2,
                   label=f'd>{thresh:.1f}: {100-pct:.1f}%ile')
        ax2.scatter([thresh], [100 * (story_math <= thresh).mean()],
                   s=100, color=color, zorder=5)
    ax2.set_xlabel("Cohen's d")
    ax2.set_ylabel("Cumulative Percentile")
    ax2.set_title("Cumulative Distribution")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = OUTPUT / "threshold_analysis.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved: {fig_path}")

    return threshold_stats


def split_cifti_hemispheres(data_row):
    """
    Split CIFTI data into left and right hemispheres.

    HCP fs_LR 32k format:
    - 32492 vertices per hemisphere
    - Total: 64984 cortical vertices
    - Plus subcortical structures

    According to CIFTI standard:
    - First 29696 vertices: LEFT cortex (LR32k downsampled)
    - Next vertices: RIGHT cortex
    - Remaining: subcortical
    """
    print("\n🧩 Splitting hemispheres...")

    # Standard fs_LR 32k vertex counts
    # Note: Actual count may vary slightly, need to check brain model axis
    LEFT_VERTICES = 29696  # Standard fs_LR 32k left
    RIGHT_START = LEFT_VERTICES

    left_data = data_row[:LEFT_VERTICES]
    # For now, focus on left hemisphere only

    print(f"   Left hemisphere: {len(left_data)} vertices")
    print(f"   Mean activation: {left_data.mean():.3f}")
    print(f"   Vertices > 0.5: {(left_data > 0.5).sum()} ({100*(left_data>0.5).mean():.1f}%)")

    return left_data


def compare_with_lana_atlas():
    """Load and compare with LanA atlas."""
    print("\n🔍 Comparing with LanA atlas...")

    lana_atlas = LANA_RUN.parent / "chcp_af_lana_fsaverage5_20261130" / "atlas" / "LH_LanA_n804.nii.gz"

    if not lana_atlas.exists():
        print(f"   ⚠️  LanA atlas not found: {lana_atlas}")
        return None

    # Load LanA probability map
    lana_img = nib.load(lana_atlas)
    lana_data = lana_img.get_fdata().squeeze()

    print(f"   LanA shape: {lana_data.shape}")
    print(f"   LanA mean: {lana_data.mean():.3f}")
    print(f"   LanA std: {lana_data.std():.3f}")
    print(f"   LanA > 0.1: {(lana_data > 0.1).sum()} vertices ({100*(lana_data>0.1).mean():.1f}%)")

    # Note: LanA is on fsaverage5 (~10k vertices)
    # HCP is on fs_LR 32k (~30k vertices)
    # Cannot directly compare without resampling

    print(f"   ⚠️  Different template spaces:")
    print(f"      LanA: fsaverage5 (~10k vertices)")
    print(f"      HCP:  fs_LR 32k (~30k vertices)")
    print(f"   Need to resample for direct comparison")

    return lana_data


def main():
    """Main processing."""

    # Load data
    story_math, all_maps = load_story_math_map()

    # Analyze thresholds
    threshold_stats = analyze_thresholds(story_math)

    # Split hemispheres
    left_hemi = split_cifti_hemispheres(story_math)

    # Compare with LanA
    lana_data = compare_with_lana_atlas()

    # Save results
    results = {
        'map_index': STORY_MATH_MAP_IDX,
        'map_name': 'STORY-MATH',
        'total_vertices': int(len(story_math)),
        'left_vertices': int(len(left_hemi)),
        'statistics': {
            'mean': float(story_math.mean()),
            'std': float(story_math.std()),
            'min': float(story_math.min()),
            'max': float(story_math.max()),
            'median': float(np.median(story_math)),
            'p75': float(np.percentile(story_math, 75)),
            'p90': float(np.percentile(story_math, 90)),
            'p95': float(np.percentile(story_math, 95)),
        },
        'thresholds': threshold_stats,
        'test_subjects': TEST_SUBJECTS
    }

    results_file = OUTPUT / "map69_summary.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    # Save extracted map
    np.savez_compressed(
        OUTPUT / "story_math_map69.npz",
        full=story_math,
        left=left_hemi
    )

    print("\n" + "=" * 80)
    print("✓ Analysis complete")
    print("=" * 80)
    print(f"Results: {results_file}")
    print(f"Map data: {OUTPUT / 'story_math_map69.npz'}")
    print(f"Plots: {OUTPUT / 'threshold_analysis.png'}")
    print()
    print("📌 Recommended threshold: Cohen's d > 0.5")
    print("   - Covers ~33% of vertices (medium-to-large effects)")
    print("   - Approximately 70th percentile")
    print("   - Standard threshold for fMRI group analyses")
    print()
    print("Next step: Map to individual CHCP subjects")


if __name__ == '__main__':
    main()
