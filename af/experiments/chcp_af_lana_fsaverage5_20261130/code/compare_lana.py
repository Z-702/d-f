"""Compare the volume and FreeSurfer LanA maps on the same five left AF tractograms."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import spearmanr


ROOT = Path("/data01/zixi/ISBI/result")
RAW = Path("/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip")
FREESURFER = Path("/data01/software/freesurfer")
VOLUME = ROOT / "chcp_af_lana_within_roi_20261124/atlas/langloc_n806_p001_atlas.nii"
VOLUME_SHA256 = "a4263240836dbd92bd930c5c34c7e082b64c0faaa441cb42906ccbe944565e68"
PILOT = ROOT / "chcp_af_anatomical_roi_pilot5_20261129"
SUBJECTS = ("3001", "3009", "3033", "3092", "3098")
THRESHOLDS = (.05, .10, .20)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix_stats(matrix):
    common = matrix.diagonal()
    sizes = matrix.sum(1) + matrix.sum(0)
    return dict(n=int(matrix.sum()), agreement=float(common.sum() / matrix.sum()),
                dice=[float(2 * c / n) if n else None for c, n in zip(common, sizes)],
                volume_counts=matrix.sum(1).tolist(), surface_counts=matrix.sum(0).tolist(),
                matrix=matrix.tolist())


def cross_counts(a, b, n):
    return np.bincount(n * a + b, minlength=n*n).reshape(n, n)


def continuous(a, b):
    return dict(n=len(a), spearman=float(spearmanr(a, b).statistic),
                mean_abs_delta=float(np.abs(b - a).mean()), volume_mean=float(a.mean()),
                surface_mean=float(b.mean()))


def align(source, target_dir, sid, scratch):
    native = scratch / f"{sid}.lh.mgh"
    cmd = [str(FREESURFER / "bin/mri_surf2surf"), "--srcsubject", "fsaverage",
           "--trgsubject", sid, "--hemi", "lh", "--sval", str(source), "--tval", str(native),
           "--mapmethod", "nnfr"]
    env = dict(os.environ, FREESURFER_HOME=str(FREESURFER), SUBJECTS_DIR=str(target_dir),
               OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    res = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if res.returncode:
        raise RuntimeError(res.stdout)
    return np.asarray(nib.load(native).dataobj).reshape(-1)


def compare(sid, source, subject_dir, scratch, vol, volume):
    base = RAW / sid
    gs = nib.load(base / "MNINonLinear/Native" / f"{sid}.L.midthickness.native.surf.gii")
    white = nib.load(base / "T1w/Native" / f"{sid}.L.white.native.surf.gii")
    surfdir = subject_dir / sid / "surf"
    spherical, sphere_faces = nib.freesurfer.read_geometry(str(surfdir / "lh.sphere.reg"))
    coords = gs.agg_data("pointset")
    assert len(coords) == len(spherical)
    faces = gs.agg_data("triangle")
    assert np.array_equal(white.agg_data("triangle"), faces)
    assert np.array_equal(np.sort(sphere_faces, axis=1), np.sort(faces, axis=1))

    fsdata = align(source, subject_dir, sid, scratch)
    assert len(fsdata) == len(coords) and np.all(np.isfinite(fsdata))
    assert 0 <= fsdata.min() < fsdata.max() <= 1
    mni_ijk = nib.affines.apply_affine(np.linalg.inv(vol.affine), coords)
    mnidata = map_coordinates(volume, mni_ijk.T, order=1, mode="constant", cval=0.)

    path = PILOT / "subjects" / sid / "L/endpoint_assignments.npz"
    with np.load(path, allow_pickle=False) as ep:
        dk = ep["DK"]
        good = dk >= 0
        assert np.array_equal(good, ep["frontal_temporal"] & (ep["endpoint_distance_mm"] <= 3).all(1))
        rows = np.flatnonzero(good)
        side = ep["frontal_side"][good]
        ends = ep["surface_vertex"]
        vertex = np.column_stack([ends[rows, side], ends[rows, 1-side]])
        j = ep["julich_probability"][rows, side].max(1) >= 25
        post = ((ep["BN_pMTG_extension"][good] & 2) > 0) | ((dk[good] & 2) > 0)

    metrics = {}
    for i, name in enumerate(("frontal", "posterior")):
        for key, subset in (("all_AF_vertices", np.ones(len(rows), bool)),
                            ("anatomical_candidate", j if i == 0 else post)):
            unique = np.unique(vertex[subset, i])
            metrics[f"{name}_{key}"] = continuous(mnidata[unique], fsdata[unique])

    classes = {}
    for t in THRESHOLDS:
        v, f = mnidata[vertex] >= t, fsdata[vertex] >= t
        arms = {}
        for name, front in (("LanA", np.ones(len(rows), bool)), ("LanA_Julich", j)):
            a = (v[:, 0] & front).astype(int) + 2 * (v[:, 1] & post)
            b = (f[:, 0] & front).astype(int) + 2 * (f[:, 1] & post)
            arms[name] = dict(four_class=matrix_stats(cross_counts(a, b, 4)),
                              frontal=matrix_stats(cross_counts(a & 1, b & 1, 2)),
                              posterior=matrix_stats(cross_counts(a >> 1, b >> 1, 2)))
        classes[str(t)] = arms
    return dict(subject=sid, fibers=len(rows), continuous=metrics, thresholds=classes,
                source_endpoint_sha256=sha(path), sphere_sha256=sha(surfdir / "lh.sphere.reg"))


def main(args):
    input_overlay = args.overlay.resolve()
    image = nib.load(input_overlay)
    values = image.get_fdata(dtype=np.float32).reshape(-1)
    native_template = FREESURFER / "subjects/fsaverage"
    fsaverage_sphere = native_template / "surf/lh.sphere.reg"
    coords, _ = nib.freesurfer.read_geometry(str(fsaverage_sphere))
    assert len(values) == len(coords) == 163842 and np.isfinite(values).all()
    assert 0 <= values.min() < values.max() <= 1
    assert sha(VOLUME) == VOLUME_SHA256
    vol = nib.load(VOLUME)
    volume = vol.get_fdata(dtype=np.float32)
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        subject_dir = scratch / "subjects"
        subject_dir.mkdir()
        (subject_dir / "fsaverage").symlink_to(native_template)
        for sid in SUBJECTS:
            (subject_dir / sid).symlink_to(RAW / sid / "T1w" / sid)
        source = scratch / "lh.source.mgh"
        nib.save(nib.MGHImage(values.reshape(-1, 1, 1), np.eye(4)), source)
        rows = [compare(s, source, subject_dir, scratch, vol, volume) for s in SUBJECTS]
    assert sum(x["fibers"] for x in rows) == 24422
    assert np.sum([x["thresholds"]["0.1"]["LanA_Julich"]["four_class"]["volume_counts"]
                   for x in rows], axis=0).tolist() == [9770, 5128, 5683, 3841]

    aggregate = {}
    for t in map(str, THRESHOLDS):
        aggregate[t] = {}
        for name in ("LanA", "LanA_Julich"):
            aggregate[t][name] = {}
            for key in ("four_class", "frontal", "posterior"):
                matrices = [r["thresholds"][t][name][key]["matrix"] for r in rows]
                aggregate[t][name][key] = matrix_stats(np.sum(matrices, axis=0))
    continuous_means = {
        k: {m: float(np.mean([r["continuous"][k][m] for r in rows]))
            for m in ("spearman", "mean_abs_delta")}
        for k in rows[0]["continuous"]
    }
    summary = dict(complete=True, subjects=rows, fiber_count=24422, atlas_description=args.description,
                   volume_sha256=sha(VOLUME), surface_sha256=sha(input_overlay),
                   fsaverage_sphere_sha256=sha(fsaverage_sphere), mapping="mri_surf2surf nnfr; native lh.sphere.reg",
                   continuous_equal_subject_mean=continuous_means, thresholds=aggregate)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temp.replace(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("overlay", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--description", required=True)
    main(parser.parse_args())
