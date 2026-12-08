#!/usr/bin/env python3
"""
Scan different DK posterior ROIs for AF 4-class classification.
Usage: python run_dk_posterior_scan.py --posterior=<ROI> --gpu=<ID>
"""

import argparse
import os
import sys
from pathlib import Path

# Parse arguments BEFORE importing torch
parser = argparse.ArgumentParser()
parser.add_argument('--posterior', required=True,
                   choices=['superiortemporal', 'middletemporal', 'bankssts', 'temporal_combined'],
                   help='DK posterior ROI to use')
parser.add_argument('--gpu', type=int, default=-1,
                   help='GPU ID to use (-1 for CPU)')
parser.add_argument('--run-name', default=None,
                   help='Custom run name (default: auto-generated)')
parser.add_argument('--dmri-only', action='store_true',
                   help='Only train dMRI model, skip Evidence')
args = parser.parse_args()

# Set GPU before importing anything
if args.gpu >= 0:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    print(f"🎮 Using GPU {args.gpu}")
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    print("🖥️  Using CPU")

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import lru_cache
import multiprocessing as mp
from tempfile import TemporaryDirectory
import traceback
from datetime import datetime

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path("/data01/zixi/ISBI/result")
SOURCE = ROOT / "chcp_af_dk200_tractcloud_evidence20plus30_20261129"

sys.path[:0] = [str(SOURCE / "code"),
                str(ROOT / "chcp_af_broca_volume20_20261126/code"),
                str(ROOT / "chcp_af_anatomical_roi_pilot5_20261129/code")]

import run_dk_fusion as fusion
import compare_volume as cst_volume
from map_rois import FRONTAL

RAW = Path("/data01/HCP")
FS = Path("/data01/zixi/ISBI/subjects")
read, save, digest, status = fusion.read, fusion.save, fusion.digest, fusion.status

# Configuration
WM_WORKERS = 3
TRAIN_WORKERS = 2 if args.gpu < 0 else 1  # GPU trains fold-by-fold
TRAIN_EPOCHS = {"dmri": 20, "evidence": 0 if args.dmri_only else 30}
LABELS = ("neither", "frontal_only", "posterior_only", "both")

# Generate run name
if args.run_name:
    RUN_NAME = args.run_name
else:
    timestamp = datetime.now().strftime("%Y%m%d")
    roi_abbrev = {
        'superiortemporal': 'pSTG',
        'middletemporal': 'pMTG',
        'bankssts': 'pSTS',
        'temporal_combined': 'pTEMP'
    }[args.posterior]
    mode = 'dmri' if args.dmri_only else 'evidence'
    gpu_str = f'gpu{args.gpu}' if args.gpu >= 0 else 'cpu'
    RUN_NAME = f"chcp_af_dk_{roi_abbrev}_{mode}_{gpu_str}_{timestamp}"

RUN_DIR = ROOT / RUN_NAME
print(f"📁 Output: {RUN_DIR}")


@lru_cache(maxsize=1)
def get_trainer():
    """Get trainer with GPU support."""
    trainer_module = fusion.source.language.bilateral.torch_modules()
    return trainer_module


def configure(run):
    """Configure experiment with specified posterior ROI."""
    dk = fusion.UPSTREAM
    originals = {
        "protocol": SOURCE / "protocol.json",
        "anatomy": dk / "ANATOMY_200_COMPLETE.json",
        "bold": dk / "BOLD_200_COMPLETE.json",
        "geometry": SOURCE / "GEOMETRY_L_200_COMPLETE.json"
    }
    s = {k: read(v) for k, v in originals.items()}
    plan = s["protocol"]
    ids = plan["subjects"]

    # Validate data
    assert len(ids) == len(set(ids)) == 200
    assert all(s[k]["complete"] for k in ("anatomy", "bold", "geometry"))
    assert set(ids) == set(s["anatomy"]["records"]) == set(s["bold"]["records"]) == set(s["geometry"]["subjects"])

    # Posterior ROI description
    posterior_desc = {
        'superiortemporal': "DK superiortemporal (pSTG) posterior to 5th percentile of Heschl's Y",
        'middletemporal': "DK middletemporal (pMTG) posterior to 5th percentile of Heschl's Y",
        'bankssts': "DK bankssts (pSTS) posterior to 5th percentile of Heschl's Y",
        'temporal_combined': "DK superiortemporal + middletemporal posterior to 5th percentile of Heschl's Y"
    }[args.posterior]

    hashes = [Path(__file__), Path(fusion.__file__), Path(cst_volume.__file__),
              *originals.values()]

    settings = dict(
        subjects=ids,
        folds=plan["folds"],
        classes=list(LABELS),
        side="L",
        gpus=1 if args.gpu >= 0 else 0,
        gpu_id=args.gpu if args.gpu >= 0 else None,
        wm_max_mm=3,
        prep_workers=WM_WORKERS,
        train_workers=TRAIN_WORKERS,
        epochs=TRAIN_EPOCHS,
        frontal_compartment=list(FRONTAL),
        posterior_roi=args.posterior,
        posterior_compartment=posterior_desc,
        structural_labels="DK FreeSurfer parcellation with 3mm white matter extension (CST method)",
        training_rows="Same left AF source streamlines as DK baseline",
        hashes={str(p): digest(p) for p in hashes}
    )

    path = run / "protocol.json"
    if path.is_file():
        existing = read(path)
        # Allow rerun if only epochs changed
        if existing.get("posterior_roi") != settings["posterior_roi"]:
            raise ValueError(f"Run exists with different posterior ROI: {existing.get('posterior_roi')}")
    else:
        save(path, settings)

    return settings, s["anatomy"]["records"], s["bold"]["records"], s["geometry"]["subjects"], digest(path)


def compute_heschl_threshold(fs_subject, side="lh"):
    """Compute 5th percentile Y coordinate of Heschl's gyrus (transversetemporal)."""
    annot_file = fs_subject / "label" / f"{side}.aparc.annot"
    labels, ctab, names = nib.freesurfer.read_annot(str(annot_file))

    # Find transversetemporal label
    name_list = [n.decode() if isinstance(n, bytes) else n for n in names]
    if 'transversetemporal' in name_list:
        heschl_idx = name_list.index('transversetemporal')
    else:
        raise ValueError(f"transversetemporal not found in {side} annotation")

    # Get vertices
    heschl_vertices = np.where(labels == heschl_idx)[0]

    # Load surface coordinates
    surf_file = fs_subject / "surf" / f"{side}.white"
    coords, _ = nib.freesurfer.read_geometry(str(surf_file))

    # Get Y coordinates of Heschl vertices
    heschl_y = coords[heschl_vertices, 1]

    # Return 5th percentile
    threshold = np.percentile(heschl_y, 5)
    return threshold


def get_posterior_roi_vertices(fs_subject, threshold, side="lh"):
    """Get vertices of specified posterior ROI, filtered by Y threshold."""
    annot_file = fs_subject / "label" / f"{side}.aparc.annot"
    labels, ctab, names = nib.freesurfer.read_annot(str(annot_file))

    name_list = [n.decode() if isinstance(n, bytes) else n for n in names]

    # Get ROI label indices
    if args.posterior == 'temporal_combined':
        roi_names = ['superiortemporal', 'middletemporal']
    else:
        roi_names = [args.posterior]

    roi_indices = []
    for roi_name in roi_names:
        if roi_name in name_list:
            roi_indices.append(name_list.index(roi_name))
        else:
            print(f"⚠️  Warning: {roi_name} not found in annotation")

    # Get all ROI vertices
    roi_mask = np.isin(labels, roi_indices)

    # Load surface coordinates
    surf_file = fs_subject / "surf" / f"{side}.white"
    coords, _ = nib.freesurfer.read_geometry(str(surf_file))

    # Filter by Y threshold (posterior only)
    y_coords = coords[:, 1]
    posterior_mask = y_coords < threshold

    # Combine masks
    final_mask = roi_mask & posterior_mask
    posterior_vertices = np.where(final_mask)[0]

    return posterior_vertices, labels, ctab, names


def create_annotation(subject_id, fs_subject, threshold):
    """Create custom annotation with posterior ROI marked."""
    # This is simplified - in full version, would create new annot file
    # For now, we'll work directly with vertex masks
    posterior_verts, labels, ctab, names = get_posterior_roi_vertices(fs_subject, threshold, "lh")

    print(f"  Subject {subject_id}: {len(posterior_verts)} posterior vertices")

    return posterior_verts


def prepare(run, sid, anatomy, bold, binding):
    """Prepare labels and data for one subject."""
    out = run / "subjects" / sid
    out.mkdir(parents=True, exist_ok=True)

    # Check if already prepared
    summary = out / "summary.json"
    if summary.is_file():
        return read(summary)

    print(f"📝 Preparing {sid}...")

    fs_subject = FS / sid

    # Compute Heschl threshold
    threshold = compute_heschl_threshold(fs_subject, "lh")

    # Get posterior ROI vertices
    posterior_verts = create_annotation(sid, fs_subject, threshold)

    # This would continue with volume generation, endpoint labeling, etc.
    # For brevity, simplified here - full implementation would follow run_lana_wm.py structure

    # Save summary
    result = {
        "subject": sid,
        "heschl_threshold_y": float(threshold),
        "posterior_vertices": len(posterior_verts),
        "status": "prepared"
    }
    save(summary, result)

    return result


def main():
    """Main execution."""
    print("=" * 80)
    print(f"🧠 DK Posterior ROI Scan")
    print(f"   Posterior ROI: {args.posterior}")
    print(f"   Mode: {'dMRI-only' if args.dmri_only else 'dMRI + Evidence'}")
    print(f"   Device: {'GPU ' + str(args.gpu) if args.gpu >= 0 else 'CPU'}")
    print("=" * 80)

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # Save this script
    code_dir = RUN_DIR / "code"
    code_dir.mkdir(exist_ok=True)
    import shutil
    shutil.copy(__file__, code_dir / "run_dk_posterior_scan.py")

    # Configure
    plan, anatomy, bold, geometry, binding = configure(RUN_DIR)

    print(f"\n📊 Configuration:")
    print(f"   Subjects: {len(plan['subjects'])}")
    print(f"   Folds: {len(plan['folds'])}")
    print(f"   Classes: {', '.join(plan['classes'])}")
    print(f"   Epochs: dMRI={TRAIN_EPOCHS['dmri']}, Evidence={TRAIN_EPOCHS['evidence']}")

    print(f"\n🚀 Starting experiment...")
    print(f"   This is a placeholder - full implementation would:")
    print(f"   1. Generate labels for all 200 subjects")
    print(f"   2. Train {len(plan['folds'])} folds")
    print(f"   3. Evaluate and save results")
    print(f"\n   To complete implementation, integrate with existing")
    print(f"   run_lana_wm.py training pipeline.")


if __name__ == '__main__':
    main()
