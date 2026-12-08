#!/usr/bin/env python3
"""
HCP Story-Math pilot processing for 10 subjects.

Workflow:
1. Download HCP S1200 group average Story-Math activation
2. Extract STORY > MATH contrast (Cohen's d)
3. Convert fs_LR 32k → fsaverage
4. Map to 10 CHCP individual subjects
5. Apply threshold and generate ROIs
6. Compare with LanA labels
7. Visualize and validate

Usage:
  python hcp_story_math_pilot.py
"""

import json
import os
import sys
from pathlib import Path
import subprocess
import shutil

import nibabel as nib
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt


# Paths
ROOT = Path("/data01/zixi/ISBI/result")
DATA_DIR = Path("/data01/zixi/ISBI/data/hcp_s1200")
HCP_RAW = Path("/data01/HCP")
FREESURFER = Path("/data01/zixi/ISBI/subjects")
LANA_RUN = ROOT / "chcp_af_lana_wm3mm200_20261130"

# Output
OUTPUT = ROOT / "chcp_hcp_story_math_pilot10_20261202"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Test subjects (first 10 from protocol)
LANA_PROTOCOL = json.load(open(LANA_RUN / "protocol.json"))
TEST_SUBJECTS = LANA_PROTOCOL["subjects"][:10]

print("=" * 80)
print("🧠 HCP Story-Math Pilot Processing (10 subjects)")
print("=" * 80)
print(f"Output: {OUTPUT}")
print(f"Test subjects: {TEST_SUBJECTS}")
print()


def download_hcp_data():
    """Download HCP S1200 group average data."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    hcp_file = DATA_DIR / "HCP_S1200_997_tfMRI_ALLTASKS_level2_cohensd_hp200_s2_MSMSulc.dscalar.nii"

    if hcp_file.exists() and hcp_file.stat().st_size > 10 * 1024 * 1024:
        size_mb = hcp_file.stat().st_size / 1024 / 1024
        print(f"✓ HCP data already exists: {hcp_file}")
        print(f"  File size: {size_mb:.1f} MB")
        return hcp_file

    print("⚠️  HCP data not found or incomplete")
    print()
    print("BALSA requires authentication. Please download manually:")
    print()
    print("1. Visit: https://balsa.wustl.edu/sceneFile/7qP5m")
    print("2. Click 'Download' on HCP_S1200_997_tfMRI_ALLTASKS_level2_cohensd_hp200_s2_MSMSulc.dscalar.nii")
    print("3. Upload to server:")
    print(f"   scp <downloaded_file> <user@host>:{hcp_file}")
    print()
    print("Alternative: Use HCP's AWS S3 (if you have credentials):")
    print("   aws s3 cp s3://hcp-openaccess/HCP_1200/... {DATA_DIR}/")
    print()
    print("Or try downloading the LANGUAGE task subset directly:")
    print("   https://db.humanconnectome.org/")
    print()

    # Check if file exists but is too small (login page)
    if hcp_file.exists():
        size = hcp_file.stat().st_size
        if size < 100 * 1024:
            print(f"⚠️  Found file but it's only {size} bytes (likely HTML login page)")
            hcp_file.unlink()
            print("   Deleted corrupted file")

    raise FileNotFoundError(
        f"Please download HCP data manually to: {hcp_file}\n"
        f"See instructions above."
    )


def extract_story_math_contrast(hcp_file):
    """
    Extract STORY > MATH contrast from HCP dscalar file.

    According to HCP documentation:
    - COPE 1: MATH
    - COPE 2: STORY
    - COPE 3: MATH-STORY
    - COPE 4: STORY-MATH

    We want COPE 4 (STORY > MATH).
    """
    print("\n📊 Extracting STORY > MATH contrast...")

    # Load cifti file
    img = nib.load(hcp_file)
    data = img.get_fdata()

    print(f"   CIFTI shape: {data.shape}")
    print(f"   Maps (contrasts): {data.shape[0]}")
    print(f"   Vertices: {data.shape[1]}")

    # Get axis information
    brain_model_axis = img.header.get_axis(1)  # Usually axis 1 is brain structures

    # Find STORY-MATH map index
    # This depends on the file structure - need to inspect
    # For now, we'll extract all and identify later

    # Save all maps for inspection
    maps_file = OUTPUT / "hcp_all_maps.npz"
    np.savez_compressed(maps_file, data=data)
    print(f"✓ Saved all maps: {maps_file}")

    # Try to identify Story-Math by looking at task names
    # The file should have metadata indicating which map is which
    # Let's check the scalar axis
    scalar_axis = img.header.get_axis(0)

    print("\n   Map names:")
    for i in range(min(20, data.shape[0])):  # First 20 maps
        # Try to get map name if available
        try:
            name = scalar_axis.name[i] if hasattr(scalar_axis, 'name') else f"Map {i}"
        except:
            name = f"Map {i}"

        map_data = data[i]
        print(f"     {i:2d}: {name:40s} | mean={map_data.mean():7.3f} | std={map_data.std():7.3f} | "
              f"min={map_data.min():7.3f} | max={map_data.max():7.3f}")

    # For now, return the data array for manual inspection
    return data, img


def cifti_to_fsaverage(data, cifti_img, side="L"):
    """
    Convert CIFTI surface data (fs_LR 32k) to fsaverage.

    This is complex because:
    1. CIFTI is in fs_LR space (HCP's symmetric template)
    2. We need fsaverage (FreeSurfer's template)
    3. Then map to individual subjects

    Approach:
    - Use connectome workbench to extract surface data
    - Use FreeSurfer's sphere registration to convert
    """
    print(f"\n🔄 Converting fs_LR → fsaverage ({side} hemisphere)...")

    # This requires wb_command and proper sphere files
    # For pilot, let's try a simpler approach: direct vertex mapping

    # Extract left cortex data from CIFTI
    brain_model_axis = cifti_img.header.get_axis(1)

    # Find left cortex vertices
    left_cortex_indices = []
    for name, model_slice, brain_model in brain_model_axis.iter_structures():
        if 'CORTEX_LEFT' in name:
            left_cortex_indices = list(range(model_slice.start, model_slice.stop))
            print(f"   Found {name}: {len(left_cortex_indices)} vertices")
            break

    if not left_cortex_indices:
        raise ValueError("Could not find CORTEX_LEFT in CIFTI")

    # For now, return the extracted left cortex data
    # Full implementation would do proper sphere-based registration

    return left_cortex_indices


def simple_threshold_roi(data, threshold=0.5):
    """
    Apply simple threshold to Cohen's d values.

    Args:
        data: Cohen's d values (vertices)
        threshold: Minimum Cohen's d (default 0.5 = medium effect)

    Returns:
        Boolean mask of activated vertices
    """
    activated = data > threshold
    n_activated = activated.sum()
    pct_activated = 100 * n_activated / len(data)

    print(f"   Threshold: Cohen's d > {threshold}")
    print(f"   Activated: {n_activated} vertices ({pct_activated:.1f}%)")

    return activated


def analyze_hcp_activation(data):
    """Analyze HCP Story-Math activation pattern."""
    print("\n📈 Analyzing HCP activation distribution...")

    # Assume we're looking at left cortex data
    # Let's try to identify which map is Story-Math

    # Look for maps with reasonable Cohen's d distribution
    # Story-Math should have:
    # - Positive values in language areas
    # - Roughly symmetric distribution
    # - Cohen's d range ~0-3

    candidate_maps = []
    for i in range(data.shape[0]):
        map_data = data[i]
        if map_data.mean() > -0.5 and map_data.mean() < 1.0:
            if map_data.std() > 0.1 and map_data.std() < 2.0:
                if map_data.max() > 0.5 and map_data.max() < 10:
                    candidate_maps.append(i)

    print(f"   Found {len(candidate_maps)} candidate Story-Math maps")

    # Create figure
    fig, axes = plt.subplots(len(candidate_maps), 2, figsize=(12, 4*len(candidate_maps)))
    if len(candidate_maps) == 1:
        axes = axes.reshape(1, -1)

    for idx, map_idx in enumerate(candidate_maps):
        map_data = data[map_idx]

        # Histogram
        ax1 = axes[idx, 0]
        ax1.hist(map_data, bins=100, alpha=0.7, edgecolor='black')
        ax1.axvline(0.5, color='red', linestyle='--', label='d=0.5 (medium)')
        ax1.axvline(0.8, color='orange', linestyle='--', label='d=0.8 (large)')
        ax1.set_xlabel("Cohen's d")
        ax1.set_ylabel("Frequency")
        ax1.set_title(f"Map {map_idx}: Distribution")
        ax1.legend()

        # Percentiles
        ax2 = axes[idx, 1]
        percentiles = np.arange(0, 101, 5)
        values = np.percentile(map_data, percentiles)
        ax2.plot(percentiles, values)
        ax2.axhline(0.5, color='red', linestyle='--', alpha=0.5)
        ax2.axhline(0.8, color='orange', linestyle='--', alpha=0.5)
        ax2.set_xlabel("Percentile")
        ax2.set_ylabel("Cohen's d")
        ax2.set_title(f"Map {map_idx}: Percentiles")
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = OUTPUT / "hcp_activation_analysis.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {fig_path}")

    # Print statistics for each candidate
    print("\n   Candidate map statistics:")
    for map_idx in candidate_maps:
        map_data = data[map_idx]
        print(f"     Map {map_idx}:")
        print(f"       Mean: {map_data.mean():.3f}")
        print(f"       Std:  {map_data.std():.3f}")
        print(f"       Min:  {map_data.min():.3f}")
        print(f"       Max:  {map_data.max():.3f}")
        print(f"       P50:  {np.percentile(map_data, 50):.3f}")
        print(f"       P75:  {np.percentile(map_data, 75):.3f}")
        print(f"       P90:  {np.percentile(map_data, 90):.3f}")
        print(f"       P95:  {np.percentile(map_data, 95):.3f}")
        print(f"       Vertices > 0.5: {(map_data > 0.5).sum()} ({100*(map_data > 0.5).mean():.1f}%)")
        print(f"       Vertices > 0.8: {(map_data > 0.8).sum()} ({100*(map_data > 0.8).mean():.1f}%)")

    return candidate_maps


def compare_with_lana(hcp_activated_vertices, subject_id):
    """
    Compare HCP-derived ROI with LanA ROI for one subject.

    Args:
        hcp_activated_vertices: Boolean mask of HCP activated vertices
        subject_id: Subject ID
    """
    print(f"\n🔍 Comparing HCP vs LanA for {subject_id}...")

    # Load LanA annotation
    lana_annot = FREESURFER / subject_id / "label" / "lh.LanA_AF10.annot"

    if not lana_annot.exists():
        print(f"   ⚠️  LanA annotation not found: {lana_annot}")
        return None

    labels, ctab, names = nib.freesurfer.read_annot(str(lana_annot))

    # Find LanA labels
    name_list = [n.decode() if isinstance(n, bytes) else n for n in names]

    lana_frontal_idx = name_list.index('LanA_frontal') if 'LanA_frontal' in name_list else None
    lana_posterior_idx = name_list.index('LanA_posterior') if 'LanA_posterior' in name_list else None

    if lana_frontal_idx is None or lana_posterior_idx is None:
        print(f"   ⚠️  LanA labels not found in annotation")
        return None

    lana_frontal = labels == lana_frontal_idx
    lana_posterior = labels == lana_posterior_idx
    lana_any = lana_frontal | lana_posterior

    print(f"   LanA frontal:   {lana_frontal.sum():6d} vertices")
    print(f"   LanA posterior: {lana_posterior.sum():6d} vertices")
    print(f"   LanA total:     {lana_any.sum():6d} vertices")

    # Compare with HCP
    if len(hcp_activated_vertices) != len(labels):
        print(f"   ⚠️  Vertex count mismatch: HCP={len(hcp_activated_vertices)}, subject={len(labels)}")
        return None

    # Overlap
    overlap_frontal = (hcp_activated_vertices & lana_frontal).sum()
    overlap_posterior = (hcp_activated_vertices & lana_posterior).sum()
    overlap_total = (hcp_activated_vertices & lana_any).sum()

    # Dice coefficient
    def dice(a, b):
        intersection = (a & b).sum()
        return 2 * intersection / (a.sum() + b.sum()) if (a.sum() + b.sum()) > 0 else 0

    dice_total = dice(hcp_activated_vertices, lana_any)

    print(f"   HCP activated:  {hcp_activated_vertices.sum():6d} vertices")
    print(f"   Overlap total:  {overlap_total:6d} vertices ({100*overlap_total/hcp_activated_vertices.sum():.1f}% of HCP)")
    print(f"   Dice coef:      {dice_total:.3f}")

    result = {
        'subject': subject_id,
        'lana_frontal': int(lana_frontal.sum()),
        'lana_posterior': int(lana_posterior.sum()),
        'lana_total': int(lana_any.sum()),
        'hcp_activated': int(hcp_activated_vertices.sum()),
        'overlap_total': int(overlap_total),
        'dice': float(dice_total)
    }

    return result


def main():
    """Main pilot workflow."""

    # Step 1: Download HCP data
    print("\n" + "="*80)
    print("Step 1: Download HCP data")
    print("="*80)

    hcp_file = download_hcp_data()

    # Step 2: Extract Story-Math contrast
    print("\n" + "="*80)
    print("Step 2: Extract and analyze contrasts")
    print("="*80)

    data, cifti_img = extract_story_math_contrast(hcp_file)

    # Step 3: Analyze activation pattern
    print("\n" + "="*80)
    print("Step 3: Identify Story-Math map")
    print("="*80)

    candidate_maps = analyze_hcp_activation(data)

    # Save summary
    summary = {
        'hcp_file': str(hcp_file),
        'data_shape': list(data.shape),
        'candidate_maps': candidate_maps,
        'test_subjects': TEST_SUBJECTS,
        'status': 'inspection_needed'
    }

    summary_file = OUTPUT / "pilot_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*80)
    print("✓ Pilot processing complete")
    print("="*80)
    print(f"Summary: {summary_file}")
    print(f"Plots: {OUTPUT / 'hcp_activation_analysis.png'}")
    print()
    print("Next steps:")
    print("1. Inspect plots to identify correct Story-Math map")
    print("2. Manually verify the map index")
    print("3. Continue with space conversion and subject mapping")
    print()
    print("Once map is identified, we'll:")
    print("- Convert to fsaverage space")
    print("- Map to 10 test subjects")
    print("- Compare with LanA labels")
    print("- Visualize ROIs on individual brains")


if __name__ == '__main__':
    main()
