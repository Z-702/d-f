"""Track left AF and construct co-indexed atlas, geometry, Math and Story samples."""
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="2")

import argparse
import concurrent.futures
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

import nibabel as nib
import numpy as np
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.stats import gamma


BASE = Path("/data01/zixi/ISBI/result/chcp144_msmt_wm3mm_20261103")
RAW = Path("/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip")
SCREEN = Path("/data01/zixi/ISBI/result/chcp200_broca_wernicke_motor_20261118")
TRACK = "/data01/zixi/ISBI/code/tractseg_env/bin/Tracking"
MR = "/data01/software/miniconda3/py310_23.3.1-0/bin"
FSL = "/data01/software/fsl"
TRACK_COUNT = 6000
CORTEX_DISTANCE_MM = 4.0
MAX_PER_CLASS = 64
FRAMES = 18
CONDITIONS = ("math", "story")
ATLAS_LABELS = (2, 5)


def validate_direct_warp(sid, native, mapped, pull, mni):
    """Use the same independent FSL pull-map check as the CST pipeline."""
    os.environ.update(FSLDIR=FSL, FSLOUTPUTTYPE="NIFTI_GZ")
    back = transform_points_fsl(mapped, FSL + "/bin/std2imgcoord",
        str(RAW / sid / "T1w/Diffusion/nodif_brain_mask.nii.gz"),
        str(mni / "T1w_restore.2.nii.gz"), str(pull))
    error = np.linalg.norm(native - back, axis=1)
    assert np.isfinite(error).all() and error.max() <= .001, (sid, "FSL direct roundtrip", error.max())
    return float(error.max())

sys.path.insert(0, str(BASE / "code"))
from fast_mni_warp import BatchFslWarp
from resample_chcp_cst_to_mni import transform_points_fsl


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as src:
        h = hashlib.sha256()
        for chunk in iter(lambda: src.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def sig(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def paths(sid):
    return RAW / sid / "MNINonLinear/Results/tfMRI_Language_AP"


def language_input(sid):
    folder = paths(sid)
    fmri = folder / "tfMRI_Language_AP_Atlas.dtseries.nii"
    movement = folder / "Movement_Regressors.txt"
    events = [folder / "EVs" / (condition + ".txt") for condition in CONDITIONS]
    missing = [str(p) for p in (fmri, movement, *events) if not p.is_file() or p.stat().st_size == 0]
    return fmri, movement, events, missing


def condition_profiles(data, motion, event_files, tr):
    n = len(data)
    t = np.arange(n) * tr
    fine = np.arange(0, t[-1] + 40, .1)
    h = np.arange(0, 40, .1)
    hrf = gamma.pdf(h, 6) - gamma.pdf(h, 16) / 6
    hrf /= hrf.max()
    hrf_design, event_windows, counts = [], [], {}
    offsets = np.arange(4, 4 + FRAMES) * tr
    for name, path in zip(CONDITIONS, event_files):
        events = np.loadtxt(path, ndmin=2)
        assert len(events) and events.shape[1] == 3 and np.isfinite(events).all(), path
        assert (events[:, :2] >= 0).all() and (events[:, 0] < n * tr).all(), path
        regressor = np.zeros(len(fine))
        windows = []
        for onset, duration, amplitude in events:
            regressor[(fine >= onset) & (fine < min(onset + duration, n * tr))] += amplitude
            positions = (onset + offsets) / tr
            if positions[-1] <= n - 1:
                windows.append(positions)
        assert len(windows) >= 2, (path, "Need two full event-aligned windows")
        event_windows.append(windows)
        counts[name] = dict(events=len(events), complete_windows=len(windows))
        hrf_design.append(np.interp(t, fine, .1 * fftconvolve(regressor, hrf)[:len(fine)]))
    assert motion.shape[0] == n and np.isfinite(motion).all()
    assert data.ndim == 2 and np.isfinite(data).all()
    motion = (motion - motion.mean(0)) / np.maximum(motion.std(0), 1e-8)
    n_low_freq = int(np.floor(2 * n * tr / 128))
    dct = np.cos(np.pi * (np.arange(n)[:, None] + .5) * np.arange(1, n_low_freq + 1) / n)
    nuisance = np.c_[np.ones(n), np.linspace(-1, 1, n), motion, dct]
    design = np.c_[np.asarray(hrf_design).T, nuisance]
    data = (data - data.mean(0)) / np.maximum(data.std(0), 1e-8)
    coef = np.linalg.lstsq(design, data, rcond=None)[0]
    residual = data - design @ coef
    scale = residual.std(0)
    profiles = []
    for i, windows in enumerate(event_windows):
        # Remove nuisance and the other condition's fitted mean response.
        trace = (residual + design[:, i:i+1] * coef[i]) / np.maximum(scale, 1e-8)
        observations = []
        for positions in windows:
            lo = np.floor(positions).astype(int)
            hi = np.minimum(lo + 1, n - 1)
            fraction = (positions - lo)[:, None]
            observations.append(trace[lo] * (1 - fraction) + trace[hi] * fraction)
        profiles.append(np.asarray(np.mean(observations, axis=0).T, np.float32))
    valid = (scale > 1e-6) & np.isfinite(scale)
    return np.stack(profiles, axis=1), valid, counts


def resample(points):
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    assert d[-1] > 0 and np.isfinite(d).all()
    distance, keep = np.unique(d, return_index=True)
    t = np.linspace(0, distance[-1], 25)
    return np.column_stack([np.interp(t, distance, points[keep, i]) for i in range(3)])


def track_subject(folder, sid):
    source = BASE / "tracking_work" / sid
    peaks = source / "msmt_fod/peaks.nii.gz"
    for component in ("TOM", "endings_segmentations", "bundle_segmentations"):
        dest = folder / component
        if not dest.exists():
            dest.symlink_to(source / "tractseg" / component, target_is_directory=True)
    final = folder / "tracts/AF_left.tck"
    if final.is_file() and (folder / "tracking_complete.json").is_file():
        marker = json.loads((folder / "tracking_complete.json").read_text())
        assert marker["sha256"] == digest(final)
        return final
    if sid == "3001" and (folder.parents[1] / "preflight/AF_left.tck").is_file():
        final.parent.mkdir(exist_ok=True)
        if not final.exists():
            final.symlink_to(folder.parents[1] / "preflight/AF_left.tck")
    else:
        cmd = [TRACK, "-i", str(peaks), "-o", str(folder), "--tracking_dir", "tracts",
               "--bundles", "AF_left", "--nr_fibers", str(TRACK_COUNT),
               "--tracking_format", "tck", "--nr_cpus", "2"]
        with (folder / "tracking.log").open("ab", buffering=0) as log:
            env = dict(os.environ, PATH=MR + ":" + os.environ.get("PATH", ""),
                       MRTRIX_RNG_SEED=str(20261118 + int(sid)))
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                           cwd=folder, check=True, timeout=900)
    count = int(nib.streamlines.load(str(final), lazy_load=True).header["count"])
    assert 0 < count <= TRACK_COUNT
    inputs = [peaks, source / "tractseg/TOM/AF_left.nii.gz",
              source / "tractseg/bundle_segmentations/AF_left.nii.gz"]
    inputs.extend((source / "tractseg/endings_segmentations").glob("AF_left_?.nii.gz"))
    save(folder / "tracking_complete.json", dict(count=count, sha256=digest(final),
         inputs=[sig(p) for p in inputs], source="existing CHCP MSMT-CSD and TractSeg AF_left"))
    return final


def subject(run_string, sid, binding):
    run = Path(run_string)
    folder = run / "subjects" / sid
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "complete.json"
    if marker.exists():
        report = json.loads(marker.read_text())
        assert report["binding"] == binding
        assert digest(folder / "features.npz") == report["features_sha256"]
        return report
    fmri, motion, ev, missing = language_input(sid)
    if missing:
        return dict(subject=sid, usable=False, reason="missing_language_AP", missing=missing)
    mni = RAW / sid / "MNINonLinear"
    surf = mni / "fsaverage_LR32k" / (sid + ".L.midthickness.32k_fs_LR.surf.gii")
    xyz = nib.load(str(surf)).agg_data("pointset")
    ci = nib.load(str(fmri))
    axis = ci.header.get_axis(1)
    series = ci.header.get_axis(0)
    assert ci.shape[0] in (320, 321) and abs(series.step - .71) < .001 and series.start == 0
    left_cols = np.flatnonzero(axis.name == "CIFTI_STRUCTURE_CORTEX_LEFT")
    left_vertex = axis.vertex[left_cols]
    assert axis.nvertices["CIFTI_STRUCTURE_CORTEX_LEFT"] == len(xyz)
    atlas_path = run / "allParcels_language_SN220.nii"
    atlas_im = nib.load(str(atlas_path))
    atlas = np.asarray(atlas_im.dataobj)
    ijk = np.floor(nib.affines.apply_affine(np.linalg.inv(atlas_im.affine), xyz) + .5).astype(int)
    inside = ((ijk >= 0) & (ijk < np.asarray(atlas.shape))).all(1)
    labels = np.zeros(len(xyz), np.int16)
    labels[inside] = atlas[tuple(ijk[inside].T)]
    assert all(np.sum(labels[left_vertex] == code) >= 30 for code in ATLAS_LABELS)
    tck = track_subject(folder, sid)
    curves = np.asarray([resample(line) for line in nib.streamlines.load(str(tck), lazy_load=True).streamlines])
    pull = mni / "xfms/acpc_dc2standard.nii.gz"
    inverse = mni / "xfms/standard2acpc_dc.nii.gz"
    transformer = BatchFslWarp(pull, inverse)
    endpoints = curves[:, [0, -1]].reshape(-1, 3)
    mapped_endpoints = transformer.transform(endpoints)
    reference_indices = np.linspace(0, len(endpoints) - 1, 128, dtype=int)
    fsl_error = validate_direct_warp(sid, endpoints[reference_indices],
                                    mapped_endpoints[reference_indices], pull, mni)
    distances, local_idx = cKDTree(xyz[left_vertex]).query(mapped_endpoints)
    vertex = left_vertex[local_idx]
    candidate = np.isin(labels[vertex], ATLAS_LABELS) & (distances <= CORTEX_DISTANCE_MM)
    rows = np.flatnonzero(candidate)
    if not len(rows):
        return dict(subject=sid, usable=False, reason="no_AF_endpoints_in_atlas_parcels", fibers=len(curves))
    cols, signal_idx = np.unique(left_cols[local_idx[rows]], return_inverse=True)
    data = np.asanyarray(ci.dataobj)[:, cols].astype(np.float64)
    finite = np.isfinite(data).all(0) & (data.mean(0) > 0)
    data[:, ~finite] = 0
    profiles, valid, event_counts = condition_profiles(data, np.loadtxt(motion), ev, series.step)
    good = finite[signal_idx] & valid[signal_idx]
    rows, signal_idx = rows[good], signal_idx[good]
    label = (labels[vertex[rows]] == ATLAS_LABELS[1]).astype(np.int64)
    counts = np.bincount(label, minlength=2)
    # Deterministic random sample, with a class cap and 8 fibers per surface vertex.
    rng = np.random.default_rng(42 + int(sid))
    selected = []
    for category in range(2):
        vertex_counts = {}
        class_rows = []
        for i in rng.permutation(np.flatnonzero(label == category)):
            v = int(vertex[rows[i]])
            if vertex_counts.get(v, 0) < 8:
                vertex_counts[v] = vertex_counts.get(v, 0) + 1
                class_rows.append(i)
            if len(class_rows) == MAX_PER_CLASS:
                break
        selected.extend(class_rows)
    selected = np.array(selected, dtype=int)
    if not len(selected):
        return dict(subject=sid, usable=False, reason="no_valid_BOLD", tracked=len(curves))
    rows, label = rows[selected], label[selected]
    signal = profiles[signal_idx[selected]]
    source_ids = rows // 2
    side = rows % 2
    geometry = transformer.transform(curves.reshape(-1, 3)).reshape(-1, 25, 3).astype(np.float32)
    # Two views allow every classified endpoint, and its neighbors, to be first.
    view = np.concatenate((geometry, geometry[:, ::-1]))
    query_ids = source_ids + side * len(geometry)
    query = view[query_ids]
    neighbor_ids = []
    for target, i in zip(query, source_ids):
        d = ((view - target) ** 2).sum(axis=(1, 2))
        best = np.minimum(d[:len(geometry)], d[len(geometry):])
        best[i] = np.inf
        assert len(best) > 20
        idx = np.argsort(best, kind="stable")[:20]
        neighbor_ids.append(idx + (d[idx + len(geometry)] < d[idx]) * len(geometry))
    neighbor_ids = np.asarray(neighbor_ids)
    assert not np.any(neighbor_ids % len(geometry) == source_ids[:, None])
    assert np.isfinite(signal).all() and signal.shape == (len(label), 2, FRAMES)
    assert np.max(np.abs(query[:, 0] - mapped_endpoints[rows])) < 1e-4
    feature_path = folder / "features.npz"
    np.savez_compressed(feature_path, xyz=query, neighbors=view[neighbor_ids], label=label,
        condition_signal=signal, source_streamline=source_ids, endpoint_index=side,
        surface_vertex=vertex[rows], distance_mm=distances[rows])
    report = dict(subject=sid, binding=binding, usable=True, fibers=len(curves),
        eligible_endpoint_counts=counts.tolist(), selected_endpoint_counts=np.bincount(label, minlength=2).tolist(),
        selected_unique_vertices=[len(np.unique(vertex[rows[label == c]])) for c in range(2)],
        max_distance_mm=float(distances[rows].max()), fsl_direct_roundtrip_max_error_mm=fsl_error,
        warp_residual_max_mm=transformer.stats["max_pull_residual_mm"],
        events=event_counts, inputs=[sig(p) for p in (surf, pull, inverse, fmri, motion, *ev)],
        features_sha256=digest(feature_path))
    save(marker, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--subject")
    args = parser.parse_args()
    run = args.run
    lock = (run / "preparation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    atlas_hash = digest(run / "allParcels_language_SN220.nii")
    assert atlas_hash == "81541a717c47f38b44c79825ab9620be1569333692c9ec34b63d41855eecd055"
    binding = hashlib.sha256((digest(Path(__file__)) + atlas_hash).encode()).hexdigest()
    if args.subject:
        print(json.dumps(subject(str(run), args.subject, binding)), flush=True)
        return
    cohort = json.loads((SCREEN / "protocol.json").read_text())["cohort"]
    assert len(cohort) == len(set(cohort)) == 200
    files = [sig(SCREEN / "folds.json"), sig(SCREEN / "protocol.json")]
    protocol = dict(binding=binding, cohort=cohort, cohort_source=files, atlas_sha256=atlas_hash,
        labels={"LH_IFG": 0, "LH_PostTemp": 1}, run_name="tfMRI_Language_AP",
        conditions=CONDITIONS, frames=FRAMES, max_endpoint_distance_mm=CORTEX_DISTANCE_MM,
        max_endpoints_per_subject_per_class=MAX_PER_CLASS, tracking_fibers=TRACK_COUNT,
        geometry="MNI, 25 arc-length points, classified endpoint first and 20 oriented nearest distinct AF streamlines",
        signal="Average event-aligned 18-frame windows at onset+4..21 TR; nuisance and other condition canonical response removed; unit residual SD",
        cpu_workers=2, gpus=0)
    save(run / "preparation_protocol.json", protocol)
    reports = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(subject, str(run), sid, binding):sid for sid in cohort}
        for future in concurrent.futures.as_completed(futures):
            sid = futures[future]
            try:
                report = future.result()
            except Exception:
                report = dict(subject=sid, usable=False, reason="extraction_failure", error=traceback.format_exc())
            reports[sid] = report
            status = dict(phase="preparing_AF", attempted=len(reports),
                usable=sum(r["usable"] for r in reports.values()), total=len(cohort),
                last_subject=sid, last_reason=report.get("reason"), gpus=0)
            save(run / "preparation_status.json", status)
            print(datetime.now(), status, flush=True)
    save(run / "input_manifest.json", dict(complete=True, binding=binding, subjects=reports))
    save(run / "preparation_status.json", dict(phase="complete", attempted=len(reports),
         usable=sum(r["usable"] for r in reports.values()), total=len(cohort), gpus=0))


if __name__ == "__main__":
    main()
