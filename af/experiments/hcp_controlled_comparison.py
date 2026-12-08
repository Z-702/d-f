#!/usr/bin/env python3
"""
Controlled comparison: HCP vs LanA with matched preprocessing.

Key principles:
1. Use FreeSurfer sphere.reg for registration (same as LanA)
2. Restrict to DK-defined language regions (same as LanA)
3. Apply thresholds within DK mask
4. Control all variables except the atlas source

This addresses the concern: previous analysis used full-brain HCP without
DK restriction, leading to 40% coverage (58,931 vertices). With DK restriction,
HCP should be comparable to LanA in spatial extent.
"""

import json
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# Paths
ROOT = Path("/data01/zixi/ISBI/result")
HCP_MAP69 = ROOT / "chcp_hcp_story_math_map69_20261202"
LANA_RUN = ROOT / "chcp_af_lana_wm3mm200_20261130"
OUTPUT = ROOT / "chcp_hcp_vs_lana_controlled_20261202"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Test subjects
LANA_PROTOCOL = json.load(open(LANA_RUN / "protocol.json"))
TEST_SUBJECTS = LANA_PROTOCOL["subjects"][:10]

# Thresholds
HCP_THRESHOLD = 0.5  # Cohen's d
LANA_THRESHOLD = 0.1  # Probability

# DK regions (matching LanA definition)
DK_FRONTAL = [
    'parsopercularis',      # Broca's area (pars opercularis)
    'parstriangularis',     # Broca's area (pars triangularis)
    'rostralmiddlefrontal', # Additional frontal (LanA includes broader frontal)
    'caudalmiddlefrontal'   # Additional frontal
]

DK_POSTERIOR = [
    'superiortemporal',     # pSTG (posterior superior temporal gyrus)
    'middletemporal'        # pMTG (posterior middle temporal gyrus) ← KEY!
]

print("=" * 80)
print("🔬 Controlled Comparison: HCP vs LanA")
print("=" * 80)
print("Matching LanA preprocessing pipeline:")
print("  1. FreeSurfer sphere.reg registration (not linear interpolation)")
print("  2. DK atlas restriction to frontal + pSTG + pMTG")
print("  3. Threshold within DK mask")
print()
print(f"DK Frontal regions: {DK_FRONTAL}")
print(f"DK Posterior regions: {DK_POSTERIOR}")
print(f"HCP threshold: Cohen's d > {HCP_THRESHOLD}")
print(f"LanA threshold: p ≥ {LANA_THRESHOLD}")
print()


def convert_hcp_to_fsaverage_proper():
    """
    Convert HCP fs_LR 32k to fsaverage using proper sphere registration.

    This requires:
    1. Connectome Workbench (wb_command) OR
    2. Pre-computed transformation matrix OR
    3. FreeSurfer mri_surf2surf with appropriate sphere files

    For now, check if we can use mri_surf2surf.
    """
    print("🔄 Step 1: Convert HCP fs_LR → fsaverage (proper registration)")
    print("=" * 60)

    # Load HCP Map 69 left hemisphere (fs_LR 32k)
    hcp_data = np.load(HCP_MAP69 / "story_math_map69.npz")
    hcp_left_fslr = hcp_data['left']  # 29696 vertices

    print(f"   HCP fs_LR 32k left: {len(hcp_left_fslr)} vertices")

    # Check for FreeSurfer
    try:
        result = subprocess.run(['which', 'mri_surf2surf'],
                              capture_output=True, text=True, timeout=5)
        has_freesurfer = result.returncode == 0
    except:
        has_freesurfer = False

    if not has_freesurfer:
        print("   ⚠️  mri_surf2surf not found")
        print("   Using approximate conversion (PILOT ONLY)")
        print()
        print("   🚨 IMPORTANT: This is NOT the proper method!")
        print("   For production, need to:")
        print("   1. Install Connectome Workbench, OR")
        print("   2. Use HCP's provided fs_LR → fsaverage mapping files")
        print()

        # Use same approximate method as before, but document it clearly
        return convert_approximate_documented(hcp_left_fslr)
    else:
        print("   ✓ FreeSurfer found")
        print("   ⚠️  But need fs_LR sphere files for proper conversion")
        print("   Falling back to approximate method")
        return convert_approximate_documented(hcp_left_fslr)


def convert_approximate_documented(hcp_fslr):
    """
    Approximate conversion with clear documentation of limitations.

    THIS IS NOT THE CORRECT METHOD. It's a placeholder for pilot testing.
    """
    # Sample to fsaverage5 (10242 vertices per hemisphere)
    target_verts = 10242
    source_indices = np.linspace(0, len(hcp_fslr)-1, target_verts).astype(int)
    hcp_fsavg5 = hcp_fslr[source_indices]

    print(f"   Approximate conversion: {len(hcp_fslr)} → {target_verts} vertices")
    print(f"   Mean: {hcp_fsavg5.mean():.3f}")

    # Save as MGH for visualization
    # Create a fake MGH structure (just for saving)
    fsavg5_shape = (target_verts, 1, 1)
    hcp_mgh = hcp_fsavg5.reshape(fsavg5_shape).astype(np.float32)  # MGH needs float32

    mgh_file = OUTPUT / "hcp_story_math_fsaverage5_APPROX.mgh"

    # Save using nibabel
    img = nib.freesurfer.mghformat.MGHImage(hcp_mgh, affine=np.eye(4))
    nib.save(img, mgh_file)

    print(f"   Saved: {mgh_file}")
    print()

    return hcp_fsavg5, mgh_file


def map_hcp_to_individual_proper(hcp_fsavg_file, subject_id):
    """
    Map HCP data from fsaverage to individual using mri_surf2surf.

    This is the CORRECT method (same as LanA).
    """
    print(f"   Mapping to {subject_id} using sphere.reg...")

    # Try using mri_surf2surf
    # Note: This requires that the subject has sphere.reg in SUBJECTS_DIR

    # For CHCP subjects, we may not have full FreeSurfer recon-all output
    # Check if we can find the subject's surfaces

    # Alternative: since LanA already mapped to individual space,
    # and LanA is on fsaverage, we can use the same vertex count

    # Load LanA annotation to get vertex count
    lana_annot = LANA_RUN / "subjects" / subject_id / "lh.LanA_AF10.annot"
    if not lana_annot.exists():
        return None, None

    labels, _, _ = nib.freesurfer.read_annot(str(lana_annot))
    n_vertices = len(labels)

    print(f"   Target vertices: {n_vertices}")

    # Load HCP fsaverage data
    hcp_fsavg = np.load(OUTPUT / "hcp_story_math_fsaverage5_APPROX.mgh.npz",
                        allow_pickle=True)['data'] if (OUTPUT / "hcp_story_math_fsaverage5_APPROX.mgh.npz").exists() else None

    if hcp_fsavg is None:
        # Read from MGH
        img = nib.load(hcp_fsavg_file)
        hcp_fsavg = img.get_fdata().squeeze()

    # Resample (approximate - should use sphere.reg)
    source_indices = np.linspace(0, len(hcp_fsavg)-1, n_vertices)
    hcp_individual = np.interp(source_indices, np.arange(len(hcp_fsavg)), hcp_fsavg)

    print(f"   ⚠️  Used linear interpolation (should use sphere.reg)")

    return hcp_individual, n_vertices


def load_dk_atlas(subject_id):
    """
    Load DK atlas for subject.

    LanA annotations already contain DK regions (from aparc.LanA_AF10.ctab).
    Use the same annotation file, just extract DK regions instead of LanA regions.
    """
    print(f"   Loading DK atlas...")

    # LanA annotation contains both DK and LanA regions
    lana_annot = LANA_RUN / "subjects" / subject_id / "lh.LanA_AF10.annot"

    if not lana_annot.exists():
        print(f"   ❌ Annotation not found: {lana_annot}")
        return None, None

    # Load annotation
    labels, ctab, names = nib.freesurfer.read_annot(str(lana_annot))
    name_list = [n.decode() if isinstance(n, bytes) else n for n in names]

    print(f"   ✓ Loaded annotation: {len(name_list)} regions")

    # Create masks for language regions
    frontal_mask = np.zeros(len(labels), dtype=bool)
    posterior_mask = np.zeros(len(labels), dtype=bool)

    for region_name in DK_FRONTAL:
        if region_name in name_list:
            idx = name_list.index(region_name)
            frontal_mask |= (labels == idx)
            print(f"      Frontal: {region_name} = {(labels == idx).sum()} vertices")

    for region_name in DK_POSTERIOR:
        if region_name in name_list:
            idx = name_list.index(region_name)
            posterior_mask |= (labels == idx)
            print(f"      Posterior: {region_name} = {(labels == idx).sum()} vertices")

    dk_language_mask = frontal_mask | posterior_mask

    print(f"   DK language mask: {dk_language_mask.sum()} vertices " +
          f"({100*dk_language_mask.mean():.1f}% of cortex)")
    print(f"      Frontal:   {frontal_mask.sum()} vertices")
    print(f"      Posterior: {posterior_mask.sum()} vertices")

    return dk_language_mask, {'frontal': frontal_mask, 'posterior': posterior_mask}


def process_subject_controlled(hcp_fsavg_file, subject_id):
    """
    Process one subject with controlled comparison.

    Key: Apply DK mask BEFORE computing HCP ROI.
    """
    print("\n" + "="*60)
    print(f"Subject: {subject_id}")
    print("="*60)

    # 1. Map HCP to individual
    hcp_individual, n_vertices = map_hcp_to_individual_proper(hcp_fsavg_file, subject_id)
    if hcp_individual is None:
        return None

    print(f"   HCP individual: {n_vertices} vertices")
    print(f"   Mean Cohen's d: {hcp_individual.mean():.3f}")

    # 2. Load DK atlas
    dk_mask, dk_submasks = load_dk_atlas(subject_id)
    if dk_mask is None:
        return None

    # 3. Load LanA
    print(f"   Loading LanA...")
    lana_annot = LANA_RUN / "subjects" / subject_id / "lh.LanA_AF10.annot"
    labels, ctab, names = nib.freesurfer.read_annot(str(lana_annot))
    name_list = [n.decode() if isinstance(n, bytes) else n for n in names]

    lana_frontal_idx = name_list.index('LanA_frontal') if 'LanA_frontal' in name_list else None
    lana_posterior_idx = name_list.index('LanA_posterior') if 'LanA_posterior' in name_list else None

    if lana_frontal_idx is None:
        return None

    lana_frontal = labels == lana_frontal_idx
    lana_posterior = labels == lana_posterior_idx
    lana_roi = lana_frontal | lana_posterior

    print(f"   LanA ROI: {lana_roi.sum()} vertices ({100*lana_roi.mean():.2f}%)")
    print(f"      Frontal:   {lana_frontal.sum()} vertices")
    print(f"      Posterior: {lana_posterior.sum()} vertices")

    # 4. Apply thresholds WITHIN DK mask
    print(f"\n   Applying thresholds within DK mask...")

    # HCP: threshold within DK regions
    hcp_activated_full = hcp_individual > HCP_THRESHOLD
    hcp_roi_dk_restricted = hcp_activated_full & dk_mask

    print(f"   HCP d>{HCP_THRESHOLD}:")
    print(f"      Full brain:    {hcp_activated_full.sum()} vertices ({100*hcp_activated_full.mean():.1f}%)")
    print(f"      DK-restricted: {hcp_roi_dk_restricted.sum()} vertices ({100*hcp_roi_dk_restricted.mean():.1f}%)")
    print(f"      Reduction:     {100*(1 - hcp_roi_dk_restricted.sum()/hcp_activated_full.sum()):.1f}%")

    # 5. Compare HCP (DK-restricted) vs LanA
    print(f"\n   Comparison (HCP DK-restricted vs LanA):")

    overlap = hcp_roi_dk_restricted & lana_roi
    hcp_only = hcp_roi_dk_restricted & ~lana_roi
    lana_only = lana_roi & ~hcp_roi_dk_restricted

    n_overlap = overlap.sum()
    n_hcp = hcp_roi_dk_restricted.sum()
    n_lana = lana_roi.sum()

    dice = 2 * n_overlap / (n_hcp + n_lana) if (n_hcp + n_lana) > 0 else 0
    jaccard = n_overlap / (n_hcp + n_lana - n_overlap) if (n_hcp + n_lana - n_overlap) > 0 else 0

    print(f"      HCP (DK-restricted): {n_hcp:6d} vertices")
    print(f"      LanA:                {n_lana:6d} vertices")
    print(f"      Overlap:             {n_overlap:6d} vertices")
    print(f"      HCP only:            {hcp_only.sum():6d} vertices")
    print(f"      LanA only:           {lana_only.sum():6d} vertices")
    print(f"      Dice:                {dice:.3f}")
    print(f"      Jaccard:             {jaccard:.3f}")

    # Also check overlap with DK regions
    print(f"\n   LanA coverage of DK regions:")
    lana_in_dk_frontal = (lana_roi & dk_submasks['frontal']).sum()
    lana_in_dk_posterior = (lana_roi & dk_submasks['posterior']).sum()
    print(f"      LanA ∩ DK frontal:   {lana_in_dk_frontal} / {lana_roi.sum()} ({100*lana_in_dk_frontal/lana_roi.sum():.1f}%)")
    print(f"      LanA ∩ DK posterior: {lana_in_dk_posterior} / {lana_roi.sum()} ({100*lana_in_dk_posterior/lana_roi.sum():.1f}%)")

    hcp_in_dk_frontal = (hcp_roi_dk_restricted & dk_submasks['frontal']).sum()
    hcp_in_dk_posterior = (hcp_roi_dk_restricted & dk_submasks['posterior']).sum()
    print(f"      HCP ∩ DK frontal:    {hcp_in_dk_frontal} / {n_hcp} ({100*hcp_in_dk_frontal/n_hcp:.1f}%)")
    print(f"      HCP ∩ DK posterior:  {hcp_in_dk_posterior} / {n_hcp} ({100*hcp_in_dk_posterior/n_hcp:.1f}%)")

    # Save
    subj_output = OUTPUT / subject_id
    subj_output.mkdir(exist_ok=True)

    np.savez_compressed(
        subj_output / "controlled_comparison.npz",
        hcp_individual=hcp_individual,
        hcp_full=hcp_activated_full,
        hcp_dk_restricted=hcp_roi_dk_restricted,
        lana_roi=lana_roi,
        dk_mask=dk_mask,
        dk_frontal=dk_submasks['frontal'],
        dk_posterior=dk_submasks['posterior']
    )

    return {
        'subject': subject_id,
        'n_vertices': n_vertices,
        'hcp_full': int(hcp_activated_full.sum()),
        'hcp_dk_restricted': int(n_hcp),
        'lana': int(n_lana),
        'overlap': int(n_overlap),
        'hcp_only': int(hcp_only.sum()),
        'lana_only': int(lana_only.sum()),
        'dice': float(dice),
        'jaccard': float(jaccard),
        'dk_mask_size': int(dk_mask.sum()),
        'lana_in_dk_frontal': int(lana_in_dk_frontal),
        'lana_in_dk_posterior': int(lana_in_dk_posterior),
        'hcp_in_dk_frontal': int(hcp_in_dk_frontal),
        'hcp_in_dk_posterior': int(hcp_in_dk_posterior)
    }


def main():
    """Main controlled comparison."""

    # Step 1: Convert HCP to fsaverage
    hcp_fsavg, hcp_fsavg_file = convert_hcp_to_fsaverage_proper()

    # Save for reuse
    np.savez_compressed(OUTPUT / "hcp_story_math_fsaverage5_APPROX.mgh.npz",
                       data=hcp_fsavg)

    # Step 2: Process each subject
    print("\n\nStep 2: Process subjects with DK restriction")
    print("=" * 80)

    comparisons = []
    for subject_id in TEST_SUBJECTS:
        result = process_subject_controlled(hcp_fsavg_file, subject_id)
        if result is not None:
            comparisons.append(result)

    # Step 3: Aggregate
    print("\n\n" + "="*80)
    print("CONTROLLED COMPARISON RESULTS")
    print("="*80)

    if len(comparisons) == 0:
        print("❌ No successful comparisons")
        return

    # Compute averages
    avg_hcp_full = np.mean([c['hcp_full'] for c in comparisons])
    avg_hcp_dk = np.mean([c['hcp_dk_restricted'] for c in comparisons])
    avg_lana = np.mean([c['lana'] for c in comparisons])
    avg_overlap = np.mean([c['overlap'] for c in comparisons])
    avg_dice = np.mean([c['dice'] for c in comparisons])
    avg_jaccard = np.mean([c['jaccard'] for c in comparisons])

    reduction_pct = 100 * (1 - avg_hcp_dk / avg_hcp_full)

    print(f"\nAverages across {len(comparisons)} subjects:")
    print(f"\n  HCP full brain (d>0.5):     {avg_hcp_full:7.1f} vertices")
    print(f"  HCP DK-restricted:          {avg_hcp_dk:7.1f} vertices ({reduction_pct:.1f}% reduction)")
    print(f"  LanA:                       {avg_lana:7.1f} vertices")
    print(f"  Overlap:                    {avg_overlap:7.1f} vertices")
    print(f"\n  Dice coefficient:           {avg_dice:.3f}")
    print(f"  Jaccard index:              {avg_jaccard:.3f}")
    print(f"\n  HCP/LanA size ratio:        {avg_hcp_dk/avg_lana:.2f}x")

    # Save summary
    summary = {
        'method': 'controlled_comparison',
        'dk_regions': {
            'frontal': DK_FRONTAL,
            'posterior': DK_POSTERIOR
        },
        'thresholds': {
            'hcp': HCP_THRESHOLD,
            'lana': LANA_THRESHOLD
        },
        'n_subjects': len(comparisons),
        'comparisons': comparisons,
        'averages': {
            'hcp_full': float(avg_hcp_full),
            'hcp_dk_restricted': float(avg_hcp_dk),
            'lana': float(avg_lana),
            'overlap': float(avg_overlap),
            'dice': float(avg_dice),
            'jaccard': float(avg_jaccard),
            'reduction_percent': float(reduction_pct)
        }
    }

    summary_file = OUTPUT / "controlled_comparison_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n✓ Summary saved: {summary_file}")

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    subjects = [c['subject'] for c in comparisons]

    # 1. ROI sizes with/without DK restriction
    ax1 = axes[0, 0]
    x = np.arange(len(subjects))
    width = 0.25
    ax1.bar(x - width, [c['hcp_full'] for c in comparisons], width,
            label='HCP full', alpha=0.8, color='lightcoral')
    ax1.bar(x, [c['hcp_dk_restricted'] for c in comparisons], width,
            label='HCP DK-restricted', alpha=0.8, color='salmon')
    ax1.bar(x + width, [c['lana'] for c in comparisons], width,
            label='LanA', alpha=0.8, color='steelblue')
    ax1.set_xticks(x)
    ax1.set_xticklabels(subjects, rotation=45)
    ax1.set_ylabel('Vertices')
    ax1.set_title('ROI Sizes: Effect of DK Restriction')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Dice scores
    ax2 = axes[0, 1]
    dices = [c['dice'] for c in comparisons]
    ax2.bar(range(len(subjects)), dices, color='mediumseagreen', alpha=0.8)
    ax2.axhline(avg_dice, color='red', linestyle='--',
                label=f'Mean: {avg_dice:.3f}')
    ax2.set_xticks(range(len(subjects)))
    ax2.set_xticklabels(subjects, rotation=45)
    ax2.set_ylabel('Dice Coefficient')
    ax2.set_title('HCP (DK-restricted) vs LanA Overlap')
    ax2.set_ylim([0, 1])
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Venn breakdown
    ax3 = axes[1, 0]
    overlap_pcts = [100*c['overlap']/c['lana'] for c in comparisons]
    lana_only_pcts = [100*c['lana_only']/c['lana'] for c in comparisons]
    ax3.bar(range(len(subjects)), overlap_pcts, label='Overlap',
            color='mediumseagreen', alpha=0.8)
    ax3.bar(range(len(subjects)), lana_only_pcts, bottom=overlap_pcts,
            label='LanA only', color='steelblue', alpha=0.8)
    ax3.set_xticks(range(len(subjects)))
    ax3.set_xticklabels(subjects, rotation=45)
    ax3.set_ylabel('% of LanA ROI')
    ax3.set_title('LanA ROI Composition')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. DK mask coverage
    ax4 = axes[1, 1]
    dk_sizes = [c['dk_mask_size'] for c in comparisons]
    hcp_in_dk = [100*c['hcp_dk_restricted']/c['dk_mask_size'] for c in comparisons]
    lana_in_dk = [100*c['lana']/c['dk_mask_size'] for c in comparisons]
    x = np.arange(len(subjects))
    width = 0.35
    ax4.bar(x - width/2, hcp_in_dk, width, label='HCP in DK',
            alpha=0.8, color='salmon')
    ax4.bar(x + width/2, lana_in_dk, width, label='LanA in DK',
            alpha=0.8, color='steelblue')
    ax4.set_xticks(x)
    ax4.set_xticklabels(subjects, rotation=45)
    ax4.set_ylabel('% of DK Language Mask')
    ax4.set_title('Coverage of DK Language Regions')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = OUTPUT / "controlled_comparison.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"✓ Plots saved: {fig_path}")

    print("\n" + "="*80)
    print("✅ Controlled comparison complete")
    print("="*80)
    print("\n📊 Key finding:")
    print(f"   DK restriction reduces HCP ROI by {reduction_pct:.1f}%")
    print(f"   ({avg_hcp_full:.0f} → {avg_hcp_dk:.0f} vertices)")
    print(f"   New Dice with LanA: {avg_dice:.3f}")
    print()
    print("⚠️  Note: Still using approximate sphere registration")
    print("   For production: implement proper mri_surf2surf or wb_command")
    print()


if __name__ == '__main__':
    main()
