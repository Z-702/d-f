"""Independently verify assignment and exported VTK, then render a sagittal QA view."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def verify(run):
    result = json.loads((run / "PILOT_COMPLETE.json").read_text())
    assert result["complete"] and result["subject"] == "3001"
    subject = Path("/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip/3001")
    with np.load(run / "AF_endpoint_assignment.npz") as z:
        assignments = dict(z)
    xyz = assignments["xyz_native"]
    labels = assignments["label"]
    pair = assignments["paired"]
    assert labels.shape == (result["trajectories"], 2)
    assert np.array_equal(labels, np.load(run / "AF_endpoint_labels.npy"))
    image = nib.load(str(run / "BN_language_wm_3mm_in_diffusion.nii.gz"))
    mask = np.asarray(image.dataobj)
    ref = nib.load(str(subject / "T1w/Diffusion/nodif_brain_mask.nii.gz"))
    assert image.shape == ref.shape and np.array_equal(image.affine, ref.affine)
    assert set(np.unique(mask)) == {0, 1, 2}
    for item in result["output_VTK"]:
        path = run / item["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        with path.open() as f:
            line = next(s for s in f if s.startswith("LINES "))
        assert int(line.split()[1]) == item["lines"]
    assert pair.sum() == result["paired_tracts"]
    assert np.all(np.sort(labels[pair], axis=1) == [1, 2])
    for category, name in [(0, "unassigned"), (1, "Broca_related"), (2, "Wernicke_related")]:
        assert np.sum(labels == category) == result["endpoint_counts"][name]
    return result, xyz, labels, pair, subject


def render(run, result, endpoints, labels, paired, subject):
    fig, ax = plt.subplots(figsize=(9, 5.6), constrained_layout=True)
    gii = subject / "T1w/Native/3001.L.white.native.surf.gii"
    surface = nib.load(str(gii)).agg_data("pointset")
    ax.scatter(surface[::13, 1], surface[::13, 2], s=1, color="#c5cbd1", alpha=.32)
    rng = np.random.default_rng(42)
    draws = rng.choice(np.flatnonzero(paired), min(100, int(paired.sum())), replace=False)
    draw_set = set(draws.tolist())
    for i, line in enumerate(nib.streamlines.load(result["source_AF_tck"], lazy_load=True).streamlines):
        if i in draw_set:
            ax.plot(line[:, 1], line[:, 2], color="#52647a", linewidth=.7, alpha=.12)
    for category, label, color in [
        (1, "Broca-related parcels", "#b54425"),
        (2, "Posterior temporal A22c", "#1b70a6"),
    ]:
        points = np.unique(endpoints[labels == category], axis=0)
        ax.scatter(points[:, 1], points[:, 2], s=5, color=color, alpha=.5,
                   label=f"{label} ({int(np.sum(labels == category))} endpoints)")
    ax.set_aspect("equal")
    ax.set(xlabel="Native scanner RAS y (mm)", ylabel="Native scanner RAS z (mm)",
           title="CHCP 3001 | Left AF Brainnetome endpoint labels")
    ax.legend(loc="lower left", frameon=False)
    ax.text(.98, .98, "Anterior (+y) →", transform=ax.transAxes, ha="right", va="top")
    fig.savefig(run / "endpoint_qa.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    data = verify(args.run)
    render(args.run, *data)
    print("Verified VTK line counts, endpoint labels, native grid and paired connections.", flush=True)


if __name__ == "__main__":
    main()
