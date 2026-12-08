#!/usr/bin/env python3
"""
Alternative: Use individual HCP subject BOLD data instead of group average.

Since BALSA requires login, we can:
1. Use HCP raw data if available on server (/data01/HCP/)
2. Process Language task (STORY and MATH) for available subjects
3. Create our own group average or use individual activation maps

This might actually be better because:
- We can match CHCP processing exactly
- More flexibility in threshold selection
- Can validate registration quality
"""

import json
from pathlib import Path
import nibabel as nib
import numpy as np

HCP_RAW = Path("/data01/HCP")
OUTPUT = Path("/data01/zixi/ISBI/result/chcp_hcp_check_data_20261202")
OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("🔍 Checking available HCP data")
print("=" * 80)

# Check what's in /data01/HCP/
if not HCP_RAW.exists():
    print(f"❌ HCP directory not found: {HCP_RAW}")
    print("   Cannot proceed without HCP data")
    exit(1)

print(f"\n📂 Listing {HCP_RAW}...")

# List subjects
subjects = []
for item in HCP_RAW.iterdir():
    if item.is_dir() and item.name.isdigit():
        subjects.append(item.name)

subjects = sorted(subjects)

print(f"   Found {len(subjects)} subjects")
if len(subjects) > 0:
    print(f"   First 10: {subjects[:10]}")
    print(f"   Last 10: {subjects[-10:]}")

# Check if subjects have Language task data
print(f"\n📊 Checking for Language task data...")

sample_subjects = subjects[:5] if len(subjects) >= 5 else subjects

for sid in sample_subjects:
    subj_dir = HCP_RAW / sid
    print(f"\n   Subject {sid}:")

    # Check T1w directory structure
    t1w_dir = subj_dir / "T1w"
    if t1w_dir.exists():
        print(f"     ✓ T1w directory exists")

        # Check for Results directory (task fMRI)
        results_dir = t1w_dir / "Results"
        if results_dir.exists():
            print(f"     ✓ Results directory exists")

            # List available tasks
            tasks = [d.name for d in results_dir.iterdir() if d.is_dir()]
            print(f"       Tasks: {tasks}")

            # Check for LANGUAGE task specifically
            lang_task = [t for t in tasks if 'LANGUAGE' in t.upper() or 'STORY' in t.upper()]
            if lang_task:
                print(f"       ✓ Language task found: {lang_task}")

                # Check for cope files (activation contrasts)
                for task in lang_task:
                    task_dir = results_dir / task
                    cope_files = list(task_dir.glob("*cope*.nii*"))
                    stat_files = list(task_dir.glob("*stat*.nii*"))
                    print(f"         {task}: {len(cope_files)} cope files, {len(stat_files)} stat files")
            else:
                print(f"       ⚠️  No language task found")
        else:
            print(f"     ❌ No Results directory")

    # Check MNINonLinear directory (standardized space)
    mni_dir = subj_dir / "MNINonLinear"
    if mni_dir.exists():
        print(f"     ✓ MNINonLinear directory exists")

        # Check for surface data
        fsaverage_dir = mni_dir / "fsaverage_LR32k"
        if fsaverage_dir.exists():
            print(f"     ✓ fsaverage_LR32k exists")

        # Check for Results
        results_dir = mni_dir / "Results"
        if results_dir.exists():
            tasks = [d.name for d in results_dir.iterdir() if d.is_dir()]
            lang_task = [t for t in tasks if 'LANGUAGE' in t.upper() or 'STORY' in t.upper()]
            if lang_task:
                print(f"     ✓ MNI space language task: {lang_task}")

# Save summary
summary = {
    'hcp_raw_dir': str(HCP_RAW),
    'total_subjects': len(subjects),
    'sample_checked': sample_subjects,
    'subjects_list': subjects
}

summary_file = OUTPUT / "hcp_data_check.json"
with open(summary_file, 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n✓ Summary saved: {summary_file}")

print("\n" + "=" * 80)
print("Next steps based on available data:")
print("=" * 80)

if len(subjects) > 0:
    print("\n✅ Option A: Use HCP individual subjects")
    print("   1. Process Language task for available HCP subjects")
    print("   2. Create group-level activation map")
    print("   3. Use for CHCP labeling")
    print()
    print("✅ Option B: Download HCP group average manually")
    print("   1. Register at https://db.humanconnectome.org/")
    print("   2. Download Language task group stats")
    print("   3. Convert to fsaverage space")
else:
    print("\n❌ No HCP data found")
    print("   Must download HCP S1200 group average manually")

print()
