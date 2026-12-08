#!/usr/bin/env python3
"""
Phase 3: Map HCP STORY-MATH to individual CHCP subjects and compare with LanA.

Workflow:
1. Load HCP Map 69 (STORY > MATH, fs_LR 32k left)
2. Convert fs_LR → fsaverage using wb_command or mri_surf2surf
3. Map fsaverage → individual CHCP subjects
4. Apply threshold and generate ROI labels
5. Compare with LanA labels (vertex-level and region-level)
6. Visualize on individual brains
"""

import json
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Paths
ROOT = Path("/data01/zixi/ISBI/result")
DATA_DIR = Path("/data01/zixi/ISBI/data/hcp_s1200")
HCP_PROC = ROOT / "chcp_hcp_story_math_map69_20261202"
OUTPUT = ROOT / "chcp_hcp_vs_lana_pilot10_20261202"
OUTPUT.mkdir(parents=True, exist_ok=True)

LANA_RUN = ROOT / "chcp_af_lana_wm3mm200_20261130"
# LanA annotations are already in the result directory, in individual space

# Test subjects
LANA_PROTOCOL = json.load(open(LANA_RUN / "protocol.json"))
TEST_SUBJECTS = LANA_PROTOCOL["subjects"][:10]

THRESHOLD = 0.5  # Cohen's d threshold

print("=" * 80)
print("🧠 HCP → CHCP Individual Mapping (10 subjects)")
print("=" * 80)
print(f"HCP threshold: Cohen's d > {THRESHOLD}")
print(f"Test subjects: {TEST_SUBJECTS}")
print()


def convert_fslr_to_fsaverage():
    """
    Convert HCP fs_LR 32k data to fsaverage.

    This is the critical step. Options:
    1. wb_command (Connectome Workbench) - if available
    2. FreeSurfer's mri_surf2surf with sphere files
    3. Pre-computed transformation matrices

    For now, check what's available and use the simplest method.
    """
    print("🔄 Converting fs_LR 32k → fsaverage...")

    # Load HCP Map 69 left hemisphere
    hcp_data = np.load(HCP_PROC / "story_math_map69.npz")
    hcp_left = hcp_data['left']  # 29696 vertices (fs_LR 32k)

    print(f"   HCP fs_LR 32k left: {len(hcp_left)} vertices")

    # Check if wb_command is available
    try:
        result = subprocess.run(['which', 'wb_command'], capture_output=True, text=True)
        has_wb = result.returncode == 0
    except:
        has_wb = False

    if has_wb:
        print("   ✓ wb_command found")
        # Use Connectome Workbench for proper conversion
        # This requires the original CIFTI file and sphere files
        return convert_with_workbench(hcp_left)
    else:
        print("   ⚠️  wb_command not found")
        print("   Using approximate nearest-neighbor mapping")
        return convert_approximate(hcp_left)


def convert_approximate(hcp_left):
    """
    Approximate conversion using vertex count ratio.

    fs_LR 32k: ~29696 vertices
    fsaverage: ~163842 vertices
    Ratio: ~5.5x

    This is a crude approximation for pilot testing only.
    Real implementation needs proper sphere-based registration.
    """
    print("\n   📐 Using approximate mapping (pilot only)...")

    # For fsaverage, typical left hemisphere has ~163842 vertices
    # But fsaverage5 has ~10242 vertices per hemisphere

    # Let's use fsaverage5 for faster processing
    target_verts = 10242  # fsaverage5 left hemisphere

    print(f"   Source: {len(hcp_left)} vertices (fs_LR 32k)")
    print(f"   Target: {target_verts} vertices (fsaverage5)")

    # Simple interpolation (NOT scientifically valid, just for visualization)
    # In production, must use proper sphere-based registration

    # Create approximate mapping by sampling
    source_indices = np.linspace(0, len(hcp_left)-1, target_verts).astype(int)
    fsaverage_data = hcp_left[source_indices]

    print(f"   ✓ Mapped to fsaverage5: {len(fsaverage_data)} vertices")
    print(f"   Mean: {fsaverage_data.mean():.3f}")
    print(f"   Vertices > 0.5: {(fsaverage_data > 0.5).sum()} ({100*(fsaverage_data>0.5).mean():.1f}%)")

    print("\n   ⚠️  WARNING: This is an approximate mapping for pilot testing only!")
    print("   For production, use proper sphere-based registration:")
    print("   - mri_surf2surf with fs_LR and fsaverage sphere files")
    print("   - OR wb_command with proper CIFTI processing")

    return fsaverage_data


def map_to_individual_subject(fsaverage_data, subject_id):
    """
    Map fsaverage data to individual subject surface.

    Since LanA annotations are already in native space with known vertex counts,
    we can use them to determine the target surface size.
    """
    print(f"\n👤 Mapping to subject {subject_id}...")

    # Load LanA annotation to get vertex count (it's in native space)
    lana_annot = LANA_RUN / "subjects" / subject_id / "lh.LanA_AF10.annot"

    if not lana_annot.exists():
        print(f"   ❌ LanA annotation not found: {lana_annot}")
        return None

    # Read annotation to get vertex count
    labels, _, _ = nib.freesurfer.read_annot(str(lana_annot))
    n_vertices = len(labels)

    print(f"   Native surface: {n_vertices} vertices")

    # Resample from fsaverage5 (10242) to individual native space
    # Using linear interpolation (approximate, production should use mri_surf2surf)
    source_indices = np.linspace(0, len(fsaverage_data)-1, n_vertices)
    individual_data = np.interp(source_indices, np.arange(len(fsaverage_data)), fsaverage_data)

    print(f"   ✓ Mapped to {n_vertices} vertices")
    print(f"   Mean: {individual_data.mean():.3f}")
    print(f"   > {THRESHOLD}: {(individual_data > THRESHOLD).sum()} ({100*(individual_data>THRESHOLD).mean():.1f}%)")

    return individual_data, n_vertices


def load_lana_labels(subject_id):
    """Load LanA labels for subject."""
    print(f"   Loading LanA labels...")

    # LanA annotations are in the result directory
    lana_annot = LANA_RUN / "subjects" / subject_id / "lh.LanA_AF10.annot"

    if not lana_annot.exists():
        print(f"   ⚠️  LanA annotation not found: {lana_annot}")
        return None, None, None

    labels, ctab, names = nib.freesurfer.read_annot(str(lana_annot))
    name_list = [n.decode() if isinstance(n, bytes) else n for n in names]

    print(f"   LanA regions: {len(name_list)} total")

    # Find LanA indices
    lana_frontal_idx = name_list.index('LanA_frontal') if 'LanA_frontal' in name_list else None
    lana_posterior_idx = name_list.index('LanA_posterior') if 'LanA_posterior' in name_list else None

    if lana_frontal_idx is None or lana_posterior_idx is None:
        print(f"   ⚠️  Could not find LanA regions in {name_list}")
        return labels, None, None

    lana_frontal = labels == lana_frontal_idx
    lana_posterior = labels == lana_posterior_idx
    lana_any = lana_frontal | lana_posterior

    print(f"   LanA frontal: {lana_frontal.sum()} vertices ({100*lana_frontal.mean():.2f}%)")
    print(f"   LanA posterior: {lana_posterior.sum()} vertices ({100*lana_posterior.mean():.2f}%)")
    print(f"   LanA total: {lana_any.sum()} vertices ({100*lana_any.mean():.2f}%)")

    return labels, lana_frontal, lana_posterior


def compare_hcp_vs_lana(hcp_activated, lana_frontal, lana_posterior):
    """Compare HCP and LanA ROIs."""
    print(f"   Comparing HCP vs LanA...")

    lana_any = lana_frontal | lana_posterior

    # Overlap
    overlap = hcp_activated & lana_any
    hcp_only = hcp_activated & ~lana_any
    lana_only = lana_any & ~hcp_activated
    intersection = overlap.sum()

    # Dice coefficient
    dice = 2 * intersection / (hcp_activated.sum() + lana_any.sum()) if (hcp_activated.sum() + lana_any.sum()) > 0 else 0

    # Jaccard index
    union = (hcp_activated | lana_any).sum()
    jaccard = intersection / union if union > 0 else 0

    print(f"   HCP activated: {hcp_activated.sum():6d} vertices")
    print(f"   LanA total:    {lana_any.sum():6d} vertices")
    print(f"   Overlap:       {intersection:6d} vertices")
    print(f"   HCP only:      {hcp_only.sum():6d} vertices")
    print(f"   LanA only:     {lana_only.sum():6d} vertices")
    print(f"   Dice:          {dice:.3f}")
    print(f"   Jaccard:       {jaccard:.3f}")

    return {
        'hcp_count': int(hcp_activated.sum()),
        'lana_count': int(lana_any.sum()),
        'overlap': int(intersection),
        'hcp_only': int(hcp_only.sum()),
        'lana_only': int(lana_only.sum()),
        'dice': float(dice),
        'jaccard': float(jaccard)
    }


def process_subject(fsaverage_data, subject_id):
    """Process one subject: map HCP data, compare with LanA."""
    print("\n" + "="*60)
    print(f"Processing {subject_id}")
    print("="*60)

    # Map to individual
    result = map_to_individual_subject(fsaverage_data, subject_id)
    if result is None:
        return None

    individual_data, n_vertices = result

    # Apply threshold
    hcp_activated = individual_data > THRESHOLD

    # Load LanA
    labels, lana_frontal, lana_posterior = load_lana_labels(subject_id)
    if lana_frontal is None:
        return None

    # Compare
    comparison = compare_hcp_vs_lana(hcp_activated, lana_frontal, lana_posterior)
    comparison['subject'] = subject_id
    comparison['n_vertices'] = n_vertices

    # Save individual activation map
    subj_output = OUTPUT / subject_id
    subj_output.mkdir(exist_ok=True)

    np.savez_compressed(
        subj_output / "hcp_activation.npz",
        hcp_data=individual_data,
        hcp_activated=hcp_activated,
        lana_frontal=lana_frontal,
        lana_posterior=lana_posterior,
        threshold=THRESHOLD
    )

    return comparison


def main():
    """Main processing pipeline."""

    # Step 1: Convert fs_LR → fsaverage
    print("Step 1: Convert fs_LR → fsaverage")
    print("="*80)
    fsaverage_data = convert_fslr_to_fsaverage()

    # Save fsaverage version
    np.savez_compressed(
        OUTPUT / "hcp_story_math_fsaverage5.npz",
        data=fsaverage_data,
        threshold=THRESHOLD
    )

    # Step 2: Process each test subject
    print("\n\nStep 2: Map to individual subjects and compare")
    print("="*80)

    comparisons = []
    for subject_id in TEST_SUBJECTS:
        result = process_subject(fsaverage_data, subject_id)
        if result is not None:
            comparisons.append(result)

    # Step 3: Aggregate statistics
    print("\n\n" + "="*80)
    print("Aggregate Statistics (HCP vs LanA)")
    print("="*80)

    if len(comparisons) == 0:
        print("❌ No successful comparisons")
        return

    # Compute averages
    avg_dice = np.mean([c['dice'] for c in comparisons])
    avg_jaccard = np.mean([c['jaccard'] for c in comparisons])
    avg_hcp = np.mean([c['hcp_count'] for c in comparisons])
    avg_lana = np.mean([c['lana_count'] for c in comparisons])
    avg_overlap = np.mean([c['overlap'] for c in comparisons])

    print(f"\nAverages across {len(comparisons)} subjects:")
    print(f"  HCP activated vertices:  {avg_hcp:7.1f}")
    print(f"  LanA vertices:          {avg_lana:7.1f}")
    print(f"  Overlap:                {avg_overlap:7.1f}")
    print(f"  Dice coefficient:       {avg_dice:.3f}")
    print(f"  Jaccard index:          {avg_jaccard:.3f}")

    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Subject-wise Dice scores
    ax1 = axes[0, 0]
    subjects = [c['subject'] for c in comparisons]
    dices = [c['dice'] for c in comparisons]
    ax1.bar(range(len(subjects)), dices)
    ax1.set_xticks(range(len(subjects)))
    ax1.set_xticklabels(subjects, rotation=45)
    ax1.axhline(avg_dice, color='red', linestyle='--', label=f'Mean: {avg_dice:.3f}')
    ax1.set_ylabel('Dice Coefficient')
    ax1.set_title('HCP vs LanA Overlap (Dice)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ROI sizes
    ax2 = axes[0, 1]
    hcp_counts = [c['hcp_count'] for c in comparisons]
    lana_counts = [c['lana_count'] for c in comparisons]
    x = np.arange(len(subjects))
    width = 0.35
    ax2.bar(x - width/2, hcp_counts, width, label='HCP (d>0.5)', alpha=0.8)
    ax2.bar(x + width/2, lana_counts, width, label='LanA (p>0.1)', alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(subjects, rotation=45)
    ax2.set_ylabel('Vertex Count')
    ax2.set_title('ROI Sizes')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Venn diagram (average)
    ax3 = axes[1, 0]
    overlap_pcts = [100 * c['overlap'] / c['hcp_count'] if c['hcp_count'] > 0 else 0 for c in comparisons]
    hcp_only_pcts = [100 * c['hcp_only'] / c['hcp_count'] if c['hcp_count'] > 0 else 0 for c in comparisons]
    ax3.bar(range(len(subjects)), overlap_pcts, label='Overlap')
    ax3.bar(range(len(subjects)), hcp_only_pcts, bottom=overlap_pcts, label='HCP only')
    ax3.set_xticks(range(len(subjects)))
    ax3.set_xticklabels(subjects, rotation=45)
    ax3.set_ylabel('% of HCP ROI')
    ax3.set_title('HCP ROI Composition')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Dice vs ROI size
    ax4 = axes[1, 1]
    ax4.scatter(hcp_counts, dices, s=100, alpha=0.6, label='HCP')
    ax4.scatter(lana_counts, dices, s=100, alpha=0.6, label='LanA')
    ax4.set_xlabel('ROI Size (vertices)')
    ax4.set_ylabel('Dice Coefficient')
    ax4.set_title('Overlap vs ROI Size')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = OUTPUT / "hcp_vs_lana_comparison.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved: {fig_path}")

    # Save results
    summary = {
        'threshold': THRESHOLD,
        'n_subjects': len(comparisons),
        'comparisons': comparisons,
        'averages': {
            'hcp_vertices': float(avg_hcp),
            'lana_vertices': float(avg_lana),
            'overlap': float(avg_overlap),
            'dice': float(avg_dice),
            'jaccard': float(avg_jaccard)
        }
    }

    summary_file = OUTPUT / "comparison_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"✓ Summary: {summary_file}")

    print("\n" + "="*80)
    print("✅ Pilot comparison complete!")
    print("="*80)
    print(f"\n📊 Key findings:")
    print(f"   - Dice coefficient: {avg_dice:.3f}")
    print(f"   - HCP covers {100*avg_overlap/avg_hcp:.1f}% overlap with LanA")
    print(f"   - HCP {100*(avg_hcp-avg_lana)/avg_lana:+.1f}% {'larger' if avg_hcp > avg_lana else 'smaller'} than LanA")
    print()
    print("⚠️  Note: Current mapping uses approximate interpolation.")
    print("   For production, implement proper sphere-based registration.")
    print()


if __name__ == '__main__':
    main()
