#!/usr/bin/env python3
"""
Analyze HCP activation VALUES within LanA-defined ROIs.

Instead of comparing ROI extents (which failed due to labeling issues),
analyze the distribution of HCP Cohen's d values within LanA ROIs.

Questions:
1. What is the mean/median HCP activation in LanA ROIs?
2. What % of LanA vertices are activated in HCP (d > 0.5)?
3. How does LanA compare to random cortical regions of similar size?
"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats

# Paths
ROOT = Path("/data01/zixi/ISBI/result")
HCP_DATA = ROOT / "chcp_hcp_vs_lana_pilot10_20261202"
LANA_RUN = ROOT / "chcp_af_lana_wm3mm200_20261130"
OUTPUT = ROOT / "chcp_hcp_lana_activation_20261202"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Test subjects
TEST_SUBJECTS = ['3001', '3003', '3004', '3006', '3007',
                 '3008', '3009', '3011', '3012', '3013']

# Threshold
HCP_THRESHOLD = 0.5


print("=" * 80)
print("🔬 HCP Activation Analysis within LanA ROIs")
print("=" * 80)
print("Question: Are LanA regions preferentially activated in HCP?")
print()


def analyze_subject(subject_id):
    """Analyze HCP activation within LanA ROI for one subject."""
    print(f"\n{'='*60}")
    print(f"Subject: {subject_id}")
    print(f"{'='*60}")

    # Load HCP data for this subject
    hcp_file = HCP_DATA / subject_id / "hcp_activation.npz"
    if not hcp_file.exists():
        print(f"   ❌ HCP data not found")
        return None

    hcp_data = np.load(hcp_file)
    hcp_cohen_d = hcp_data['hcp_data']  # Cohen's d values
    lana_frontal = hcp_data['lana_frontal']
    lana_posterior = hcp_data['lana_posterior']
    lana_roi = lana_frontal | lana_posterior

    n_total = len(hcp_cohen_d)
    n_lana = lana_roi.sum()

    print(f"   Total vertices: {n_total}")
    print(f"   LanA ROI: {n_lana} vertices ({100*n_lana/n_total:.2f}%)")

    # 1. HCP activation within LanA
    hcp_in_lana = hcp_cohen_d[lana_roi]
    hcp_outside_lana = hcp_cohen_d[~lana_roi]

    print(f"\n   HCP Cohen's d in LanA:")
    print(f"      Mean: {hcp_in_lana.mean():.3f}")
    print(f"      Median: {np.median(hcp_in_lana):.3f}")
    print(f"      Std: {hcp_in_lana.std():.3f}")
    print(f"      Range: [{hcp_in_lana.min():.3f}, {hcp_in_lana.max():.3f}]")
    print(f"      % > 0.5: {100*(hcp_in_lana > HCP_THRESHOLD).mean():.1f}%")
    print(f"      % > 0.8: {100*(hcp_in_lana > 0.8).mean():.1f}%")

    print(f"\n   HCP Cohen's d outside LanA:")
    print(f"      Mean: {hcp_outside_lana.mean():.3f}")
    print(f"      Median: {np.median(hcp_outside_lana):.3f}")
    print(f"      % > 0.5: {100*(hcp_outside_lana > HCP_THRESHOLD).mean():.1f}%")

    # 2. Statistical comparison
    # Test if HCP activation is higher in LanA than outside
    t_stat, p_value = scipy.stats.ttest_ind(hcp_in_lana, hcp_outside_lana)

    print(f"\n   t-test (LanA vs. rest of cortex):")
    print(f"      t = {t_stat:.3f}")
    print(f"      p = {p_value:.3e}")
    if p_value < 0.001:
        direction = "HIGHER" if t_stat > 0 else "LOWER"
        print(f"      *** LanA vertices have {direction} HCP activation (p < 0.001)")

    # 3. Effect size (Cohen's d for the t-test, not to be confused with HCP Cohen's d)
    pooled_std = np.sqrt(((len(hcp_in_lana)-1)*hcp_in_lana.var() +
                          (len(hcp_outside_lana)-1)*hcp_outside_lana.var()) /
                         (len(hcp_in_lana) + len(hcp_outside_lana) - 2))
    effect_size = (hcp_in_lana.mean() - hcp_outside_lana.mean()) / pooled_std

    print(f"      Effect size (Cohen's d): {effect_size:.3f}")

    # 4. Percentile ranking
    # What percentile is the mean LanA activation in the whole brain?
    mean_lana_activation = hcp_in_lana.mean()
    percentile = scipy.stats.percentileofscore(hcp_cohen_d, mean_lana_activation)

    print(f"\n   Mean LanA activation is at {percentile:.1f}th percentile of whole brain")

    return {
        'subject': subject_id,
        'n_vertices': int(n_total),
        'n_lana': int(n_lana),
        'lana_pct': float(100*n_lana/n_total),
        'hcp_in_lana_mean': float(hcp_in_lana.mean()),
        'hcp_in_lana_median': float(np.median(hcp_in_lana)),
        'hcp_in_lana_std': float(hcp_in_lana.std()),
        'hcp_outside_lana_mean': float(hcp_outside_lana.mean()),
        'hcp_outside_lana_median': float(np.median(hcp_outside_lana)),
        'lana_pct_above_05': float(100*(hcp_in_lana > 0.5).mean()),
        'lana_pct_above_08': float(100*(hcp_in_lana > 0.8).mean()),
        'outside_pct_above_05': float(100*(hcp_outside_lana > 0.5).mean()),
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'effect_size': float(effect_size),
        'percentile_ranking': float(percentile)
    }


def main():
    """Analyze all subjects."""

    results = []
    for subject_id in TEST_SUBJECTS:
        result = analyze_subject(subject_id)
        if result is not None:
            results.append(result)

    if len(results) == 0:
        print("\n❌ No successful analyses")
        return

    # Aggregate statistics
    print("\n\n" + "="*80)
    print("AGGREGATE RESULTS")
    print("="*80)

    avg_lana_mean = np.mean([r['hcp_in_lana_mean'] for r in results])
    avg_outside_mean = np.mean([r['hcp_outside_lana_mean'] for r in results])
    avg_lana_pct_05 = np.mean([r['lana_pct_above_05'] for r in results])
    avg_outside_pct_05 = np.mean([r['outside_pct_above_05'] for r in results])
    avg_effect_size = np.mean([r['effect_size'] for r in results])
    avg_percentile = np.mean([r['percentile_ranking'] for r in results])

    print(f"\nAverages across {len(results)} subjects:")
    print(f"\n  HCP activation in LanA ROI:")
    print(f"     Mean Cohen's d: {avg_lana_mean:.3f}")
    print(f"     % above d=0.5:  {avg_lana_pct_05:.1f}%")
    print(f"\n  HCP activation outside LanA:")
    print(f"     Mean Cohen's d: {avg_outside_mean:.3f}")
    print(f"     % above d=0.5:  {avg_outside_pct_05:.1f}%")
    print(f"\n  Difference:")
    print(f"     Δ mean: {avg_lana_mean - avg_outside_mean:+.3f}")
    print(f"     Effect size: {avg_effect_size:.3f}")
    print(f"     Mean LanA at {avg_percentile:.1f}th percentile")

    # All p-values significant?
    all_sig = all(r['p_value'] < 0.001 for r in results)
    print(f"\n  Statistical significance:")
    print(f"     All subjects p < 0.001: {'YES ✓' if all_sig else 'NO'}")

    # Interpretation
    print(f"\n{'='*80}")
    print("INTERPRETATION")
    print("="*80)

    if avg_lana_mean > avg_outside_mean and all_sig:
        print("\n✓ LanA regions show HIGHER HCP activation than rest of cortex")
        print(f"  - Effect size: {avg_effect_size:.2f} " +
              f"({'small' if abs(avg_effect_size)<0.3 else 'medium' if abs(avg_effect_size)<0.8 else 'large'})")
        print(f"  - LanA activation is at {avg_percentile:.0f}th percentile")
        print("\n  This suggests LanA captures task-relevant language regions.")
    else:
        print("\n⚠️  No significant elevation of HCP activation in LanA")
        print("   Possible reasons:")
        print("   - LanA is based on resting-state connectivity, not task activation")
        print("   - HCP task (story listening) may engage different regions")
        print("   - Spatial alignment issues")

    # Save
    summary = {
        'n_subjects': len(results),
        'threshold': HCP_THRESHOLD,
        'results': results,
        'averages': {
            'hcp_in_lana_mean': float(avg_lana_mean),
            'hcp_outside_lana_mean': float(avg_outside_mean),
            'lana_pct_above_05': float(avg_lana_pct_05),
            'outside_pct_above_05': float(avg_outside_pct_05),
            'effect_size': float(avg_effect_size),
            'percentile_ranking': float(avg_percentile)
        }
    }

    summary_file = OUTPUT / "hcp_lana_activation_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n✓ Summary saved: {summary_file}")

    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    subjects = [r['subject'] for r in results]

    # 1. Mean HCP activation: in LanA vs outside
    ax1 = axes[0, 0]
    x = np.arange(len(subjects))
    width = 0.35
    ax1.bar(x - width/2, [r['hcp_in_lana_mean'] for r in results], width,
            label='In LanA', alpha=0.8, color='steelblue')
    ax1.bar(x + width/2, [r['hcp_outside_lana_mean'] for r in results], width,
            label='Outside LanA', alpha=0.8, color='lightgray')
    ax1.axhline(HCP_THRESHOLD, color='red', linestyle='--', alpha=0.5, label='d=0.5 threshold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(subjects, rotation=45)
    ax1.set_ylabel("Mean HCP Cohen's d")
    ax1.set_title('HCP Activation: In LanA vs Outside')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # 2. % above threshold
    ax2 = axes[0, 1]
    ax2.bar(x - width/2, [r['lana_pct_above_05'] for r in results], width,
            label='In LanA', alpha=0.8, color='steelblue')
    ax2.bar(x + width/2, [r['outside_pct_above_05'] for r in results], width,
            label='Outside LanA', alpha=0.8, color='lightgray')
    ax2.set_xticks(x)
    ax2.set_xticklabels(subjects, rotation=45)
    ax2.set_ylabel('% vertices with d > 0.5')
    ax2.set_title('HCP Activation Rate: In LanA vs Outside')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. Effect sizes
    ax3 = axes[1, 0]
    effect_sizes = [r['effect_size'] for r in results]
    colors = ['green' if es > 0 else 'red' for es in effect_sizes]
    ax3.bar(range(len(subjects)), effect_sizes, color=colors, alpha=0.7)
    ax3.axhline(0, color='black', linestyle='-', linewidth=0.8)
    ax3.axhline(0.2, color='gray', linestyle='--', alpha=0.5, label='Small effect')
    ax3.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Medium effect')
    ax3.set_xticks(range(len(subjects)))
    ax3.set_xticklabels(subjects, rotation=45)
    ax3.set_ylabel("Cohen's d (effect size)")
    ax3.set_title('Effect Size: LanA vs Rest of Cortex')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. Distribution for one example subject
    ax4 = axes[1, 1]
    example_subject = results[0]['subject']
    hcp_data = np.load(HCP_DATA / example_subject / "hcp_activation.npz")
    hcp_cohen_d = hcp_data['hcp_data']
    lana_roi = hcp_data['lana_frontal'] | hcp_data['lana_posterior']

    ax4.hist(hcp_cohen_d[~lana_roi], bins=50, alpha=0.5, label='Outside LanA',
             color='lightgray', density=True)
    ax4.hist(hcp_cohen_d[lana_roi], bins=50, alpha=0.7, label='In LanA',
             color='steelblue', density=True)
    ax4.axvline(HCP_THRESHOLD, color='red', linestyle='--', label='d=0.5 threshold')
    ax4.set_xlabel("HCP Cohen's d")
    ax4.set_ylabel('Density')
    ax4.set_title(f'HCP Activation Distribution (Subject {example_subject})')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = OUTPUT / "hcp_lana_activation.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"✓ Plots saved: {fig_path}")

    print("\n" + "="*80)
    print("✅ Analysis complete")
    print("="*80)


if __name__ == '__main__':
    main()
