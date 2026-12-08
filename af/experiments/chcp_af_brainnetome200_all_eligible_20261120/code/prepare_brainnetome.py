"""Prepare co-indexed native Brainnetome labels and task BOLD on locked CHCP200."""
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1")

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
import traceback

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

RESULT = Path("/data01/zixi/ISBI/result")
SHARED = RESULT / "chcp_joint200_20261119"
PILOT = RESULT / "chcp_af_brainnetome_pilot_20261119"
EXPANSION = PILOT / "expansion12_20261119"
PREVIOUS = RESULT / "chcp_af_brainnetome200_20261120"
sys.path[:0] = [str(SHARED / "code"), str(EXPANSION / "code")]

import prepare_af as af
import run_expansion_pilot as expansion
from expand_3001 import FRONTAL, TEMPORAL, names_from_lut
from publish_model_views import check_shared

read = expansion.native.read
save = af.save
digest = af.digest
MOTOR_FRAMES = 288
CORTEX = "CIFTI_STRUCTURE_CORTEX_LEFT"
MOTOR_RUN = "tfMRI_Motor_AP"
WORKERS = 2
VOLUME = "BN_Atlas_wmparc_3mm_in_diffusion.nii.gz"


def motor_input(sid):
    folder = af.RAW / sid / "MNINonLinear/Results" / MOTOR_RUN
    return folder / (MOTOR_RUN + "_Atlas.dtseries.nii"), folder / "Movement_Regressors.txt"


def plan(run):
    ids, _, joint = check_shared(SHARED)
    af_view = SHARED / "af/input_manifest.json"
    cst_view = SHARED / "cst/input_manifest200.json"
    views = read(SHARED / "MODEL_VIEWS_READY.json")
    assert views["complete"] and views["subjects"] == 200
    assert views["af_manifest_sha256"] == digest(af_view)
    assert views["cst_manifest_sha256"] == digest(cst_view)
    assert views["shared_folds_sha256"] == digest(SHARED / "folds.json")
    assert set(ids) == set(read(af_view)["subjects"])
    assert set(ids) == {r["subject"] for r in read(cst_view)["records"]}
    atlas = read(PILOT / "atlas/source_manifest.json")
    files = ("lh.BN_Atlas.gcs", "rh.BN_Atlas.gcs", "BN_Atlas_210_LUT.txt")
    atlas_hashes = {f: digest(PILOT / "atlas" / f) for f in files}
    assert atlas_hashes == {f: atlas["files"][f]["sha256"] for f in files}
    pilot_protocol = EXPANSION / "protocol.json"
    pilot_plan = read(pilot_protocol)
    pilot_hash = digest(pilot_protocol)
    assert pilot_plan["atlas_zip_sha256"] == atlas["zip_sha256"] and pilot_plan["WM_max_mm"] == 3
    for name, expected in pilot_plan["source_code_sha256"].items():
        assert digest(EXPANSION / "code" / name) == expected, name
    reusable = {r["subject"]: r for r in pilot_plan["subjects"]
                if (EXPANSION / "subjects" / r["subject"] / "complete.json").is_file()}
    prev_protocol = PREVIOUS / "preparation_protocol.json"
    previous_binding = digest(prev_protocol)
    previous_items = {x["subject"]: x for x in read(prev_protocol)["items"]}
    missing, items = [], []
    for sid in ids:
        folder = Path(joint[sid]["af"]).resolve().parent
        track = folder / "tracts/AF_left.tck"
        proof = read(folder / "tracking_complete.json")
        fmri, motion, ev, _ = af.language_input(sid)
        for path in (track, fmri, motion, *ev, *motor_input(sid)):
            if not path.is_file() or not path.stat().st_size:
                missing.append(str(path))
        item = dict(subject=sid, track=str(track), track_sha256=proof["sha256"], count=proof["count"])
        if sid == "3001":
            item.update(reuse=str(PILOT))
        elif sid in reusable:
            assert digest(Path(reusable[sid]["track"])) == item["track_sha256"]
            item.update(reuse=str(EXPANSION / "subjects" / sid), pilot_protocol_sha256=pilot_hash)
        else:
            previous = PREVIOUS / "native/subjects" / sid
            complete = previous / "complete.json"
            if complete.is_file():
                old = read(complete)
                assert old["passed"] and old["subject"] == sid
                assert old["protocol_sha256"] == previous_binding
                assert previous_items[sid]["track_sha256"] == item["track_sha256"]
                item.update(reuse=str(previous), pilot_protocol_sha256=previous_binding)
        items.append(item)
    assert not missing, missing
    code = [Path(__file__), Path(af.__file__), Path(expansion.__file__), Path(expansion.native.__file__),
            Path(expansion.__file__).with_name("expand_3001.py")]
    protocol = dict(items=items, labels={"0": list(FRONTAL), "1": list(TEMPORAL)},
        atlas_sha256=atlas_hashes, joint_manifest_sha256=digest(SHARED / "joint_manifest.json"),
        fold_sha256=digest(SHARED / "folds.json"), source_code_sha256={p.name: digest(p) for p in code},
        wm_mm=3, cortex_max_mm=af.CORTEX_DISTANCE_MM, cpu_workers=WORKERS, gpus=0,
        sample_policy="all eligible endpoints; no quotas or resampling", cache_layout="indexed geometry and BOLD",
        signal=dict(motor_frames=MOTOR_FRAMES, motor_design="AP; regress motion/intercept/trend/128s DCT",
                    language_conditions=list(af.CONDITIONS), language_frames=af.FRAMES),
        inputs="same native-labelled endpoint and nearest common left-cortex vertex for all conditions")
    path = run / "preparation_protocol.json"
    if path.exists():
        assert read(path) == protocol
    else:
        save(path, protocol)
    return items, digest(path)


def native_labels(run, item, binding):
    sid = item["subject"]
    track = Path(item["track"])
    assert digest(track) == item["track_sha256"], sid
    folder = Path(item["reuse"]) if "reuse" in item else run / "native/subjects" / sid
    if sid == "3001":
        record = read(folder / "PILOT_COMPLETE.json")
        assert record["complete"] and record["source_AF_tck_sha256"] == item["track_sha256"]
        qc = record
        cache = folder / "AF_endpoint_assignment.npz"
        raw_key = "brainnetome_native_volume_id"
    else:
        record = (read(folder / "complete.json") if "reuse" in item
                  else expansion.process(str(run / "native"), item, binding))
        assert record["passed"] and record["subject"] == sid
        assert record["protocol_sha256"] == item.get("pilot_protocol_sha256", binding)
        qc = record["volume_qc"]
        cache = folder / "endpoint_assignments.npz"
        assert digest(cache) == record["endpoint_sha256"]
        raw_key = "native_volume_label"
    assert qc["independent_mapping_differences"] == 0 and qc["cortical_voxels_unchanged"]
    assert 0 < qc["max_wm_surface_distance_mm"] <= 3.001
    with np.load(cache, allow_pickle=False) as z:
        ends, raw = z["xyz_native"], z[raw_key]
        assert np.array_equal(z["source_streamline"], np.arange(item["count"]))
    assert ends.shape == (item["count"], 2, 3) and raw.shape == ends.shape[:2]
    path = folder / VOLUME
    image = nib.load(str(path))
    voxels = np.rint(nib.affines.apply_affine(np.linalg.inv(image.affine), ends.reshape(-1, 3))).astype(int)
    assert ((voxels >= 0) & (voxels < np.array(image.shape))).all()
    assert np.array_equal(np.asanyarray(image.dataobj)[tuple(voxels.T)].reshape(raw.shape), raw)
    annotation = read(folder / "annotation_audit.json")
    coverage, parcels = expansion.exp_view(raw, names_from_lut(PILOT), annotation["lh"])
    if sid != "3001":
        assert coverage["profiles"] == record["profiles"]
    return ends, raw, parcels, coverage, path, qc["max_wm_surface_distance_mm"]


def cortex_columns(image, vertices, frame_options):
    brain = image.header.get_axis(1)
    series = image.header.get_axis(0)
    assert image.shape[0] in frame_options and abs(series.step - .71) < .001 and series.start == 0
    assert brain.nvertices[CORTEX] == vertices
    cols = np.flatnonzero(brain.name == CORTEX)
    left = brain.vertex[cols]
    assert len(left) == len(np.unique(left)) and ((left >= 0) & (left < vertices)).all()
    result = np.full(vertices, -1, dtype=int)
    result[left] = cols
    return result, series.step


def read_bold(image, cols):
    data = np.asanyarray(image.dataobj)[:, cols].astype(np.float64)
    valid = np.isfinite(data).all(0) & (data.mean(0) > 0)
    data[:, ~valid] = 0
    return data, valid


def motor_residual(data, motion, tr):
    frames = len(data)
    assert motion.ndim == 2 and motion.shape[0] == frames and np.isfinite(motion).all()
    motion = (motion - motion.mean(0)) / np.maximum(motion.std(0), 1e-8)
    frequencies = np.arange(1, int(np.floor(2 * frames * tr / 128)) + 1)
    dct = np.cos(np.pi * (np.arange(frames)[:, None] + .5) * frequencies / frames)
    design = np.c_[np.ones(frames), np.linspace(-1, 1, frames), motion, dct]
    data = (data - data.mean(0)) / np.maximum(data.std(0), 1e-8)
    residual = data - design @ np.linalg.lstsq(design, data, rcond=None)[0]
    scale = residual.std(0)
    return np.asarray((residual / np.maximum(scale, 1e-8)).T, np.float32), scale > 1e-6


def oriented_neighbor_indices(geometry, source, side):
    tracks = len(geometry)
    views = np.concatenate((geometry, geometry[:, ::-1])).reshape(2 * tracks, -1)
    query_ids = source + side * tracks
    near = np.empty((len(source), 20), dtype=np.int32)
    assert tracks > 20
    for start in range(0, len(source), 128):
        stop = min(start + 128, len(source))
        distance = cdist(views[query_ids[start:stop]], views, metric="sqeuclidean")
        forward, reverse = distance[:, :tracks], distance[:, tracks:]
        best = np.minimum(forward, reverse)
        best[np.arange(len(distance)), source[start:stop]] = np.inf
        # Stable sorting also fixes the tie-break when the tracking file contains duplicates.
        idx = np.argsort(best, axis=1, kind="stable")[:, :20]
        pref = np.take_along_axis(reverse, idx, axis=1) < np.take_along_axis(forward, idx, axis=1)
        near[start:stop] = idx + pref * tracks
    assert not (near % tracks == source[:, None]).any()
    return query_ids, near


def subject(run, item, binding):
    sid = item["subject"]
    folder = run / "subjects" / sid
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "features.npz"
    marker = folder / "complete.json"
    if marker.is_file():
        record = read(marker)
        assert record["subject"] == sid and record["binding"] == binding
        assert record["features_sha256"] == digest(path)
        return record
    ends, raw, parcels, coverage, native_path, wm_distance = native_labels(run, item, binding)
    mni = af.RAW / sid / "MNINonLinear"
    surf = mni / "fsaverage_LR32k" / (sid + ".L.midthickness.32k_fs_LR.surf.gii")
    vertices = nib.load(str(surf)).agg_data("pointset")
    lang, lang_motion, ev, missing = af.language_input(sid)
    assert not missing, missing
    motor, motor_motion = motor_input(sid)
    ci_lang, ci_motor = nib.load(str(lang)), nib.load(str(motor))
    lang_cols, lang_tr = cortex_columns(ci_lang, len(vertices), (320, 321))
    motor_cols, motor_tr = cortex_columns(ci_motor, len(vertices), (MOTOR_FRAMES,))
    common = np.flatnonzero((lang_cols >= 0) & (motor_cols >= 0))
    assert len(common) > 10000
    pull = mni / "xfms/acpc_dc2standard.nii.gz"
    inverse = mni / "xfms/standard2acpc_dc.nii.gz"
    warp = af.BatchFslWarp(pull, inverse)
    flat_ends = ends.reshape(-1, 3)
    mapped = warp.transform(flat_ends)
    ref = np.linspace(0, len(mapped)-1, 128, dtype=int)
    fsl_error = af.validate_direct_warp(sid, flat_ends[ref], mapped[ref], pull, mni)
    distances, idx = cKDTree(vertices[common]).query(mapped)
    nearest = common[idx]
    parcel = parcels.ravel()
    front = np.isin(parcel, FRONTAL)
    back = np.isin(parcel, TEMPORAL)
    rows = np.flatnonzero((front | back) & (distances <= af.CORTEX_DISTANCE_MM))
    assert len(rows) and front[rows].any() and back[rows].any(), (sid, "native labels within 4 mm")
    unique, signal_index = np.unique(nearest[rows], return_inverse=True)
    language_data, language_finite = read_bold(ci_lang, lang_cols[unique])
    motor_data, motor_finite = read_bold(ci_motor, motor_cols[unique])
    language_profiles, lang_valid, events = af.condition_profiles(
        language_data, np.loadtxt(lang_motion, ndmin=2), ev, lang_tr)
    motor_profiles, motor_valid = motor_residual(motor_data, np.loadtxt(motor_motion, ndmin=2), motor_tr)
    good = (language_finite & motor_finite & lang_valid & motor_valid)[signal_index]
    rows, signal_index = rows[good], signal_index[good]
    assert len(rows), (sid, "no finite common BOLD")
    label = back[rows].astype(np.int64)
    counts = np.bincount(label, minlength=2).tolist()
    assert min(counts) > 0, (sid, "missing valid BOLD for one class", counts)
    keep_vertex, signal_index = np.unique(signal_index, return_inverse=True)
    tck = nib.streamlines.load(item["track"], lazy_load=True)
    curves = np.asarray([af.resample(line) for line in tck.streamlines])
    assert curves.shape == (item["count"], 25, 3)
    np.testing.assert_allclose(curves[:, [0, -1]], ends, atol=1e-5, rtol=0)
    geom = warp.transform(curves.reshape(-1, 3)).reshape(-1, 25, 3).astype(np.float32)
    source, side = rows // 2, rows % 2
    _, neighbors = oriented_neighbor_indices(geom, source, side)
    np.testing.assert_allclose(geom[source, side * 24], mapped[rows], atol=1e-4, rtol=0)
    lang_out, motor_out = language_profiles[keep_vertex], motor_profiles[keep_vertex]
    assert lang_out.shape == (len(keep_vertex), 2, af.FRAMES)
    assert motor_out.shape == (len(keep_vertex), MOTOR_FRAMES)
    assert np.array_equal(unique[keep_vertex][signal_index], nearest[rows])
    assert all(np.isfinite(a).all() for a in (geom, lang_out, motor_out))
    temporary = folder / "features.tmp.npz"
    np.savez_compressed(temporary, geometry=geom, neighbor_index=neighbors, label=label,
        condition_signal=lang_out, motor_signal=motor_out, signal_index=signal_index.astype(np.int32),
        source_streamline=source.astype(np.int32), endpoint_index=side.astype(np.uint8),
        surface_vertex=nearest[rows], distance_mm=distances[rows],
        brainnetome_parcel_id=parcel[rows], native_volume_id=raw.ravel()[rows],
        xyz_native=flat_ends[rows])
    temporary.replace(path)
    record = dict(subject=sid, usable=True, binding=binding, features_sha256=digest(path), rows=len(rows),
        selected_endpoint_counts=np.bincount(label, minlength=2).tolist(), eligible_endpoint_counts=counts,
        unique_vertices_per_class=[len(np.unique(nearest[rows[label == c]])) for c in (0, 1)],
        native_volume=str(native_path), reused_native="reuse" in item, coverage=coverage, events=events,
        max_endpoint_distance_mm=float(distances[rows].max()), max_wm_surface_distance_mm=wm_distance,
        fsl_direct_roundtrip_max_error_mm=fsl_error,
        inputs=[af.sig(p) for p in (surf, pull, inverse, lang, lang_motion, *ev, motor, motor_motion)])
    save(marker, record)
    return record


def prepare(run, items, binding):
    passed, errors = {}, {}
    order = sorted(items, key=lambda x: (x["subject"] != "3001", "reuse" not in x))
    status = run / "preparation_status.json"
    save(status, dict(phase="preparing", attempted=0, usable=0, failed=0, total=200, gpus=0, pid=os.getpid()))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        jobs = {pool.submit(subject, run, item, binding): item["subject"] for item in order}
        for f in as_completed(jobs):
            sid = jobs[f]
            try:
                passed[sid] = f.result()
            except Exception:
                errors[sid] = traceback.format_exc()
                print(sid, errors[sid], flush=True)
            state = dict(phase="preparing", attempted=len(passed) + len(errors), usable=len(passed),
                         failed=len(errors), total=200, last_subject=sid, gpus=0, pid=os.getpid())
            print(state, flush=True)
            save(status, state)
    save(run / "preparation_errors.json", errors)
    manifest = dict(complete=len(passed) == 200 and not errors, binding=binding, subjects=passed, failed=errors)
    save(run / "input_manifest.json", manifest)
    if not manifest["complete"]:
        save(status, dict(phase="blocked", usable=len(passed), failed=len(errors), total=200, gpus=0))
        raise RuntimeError("Training requires 200 verified subjects with both classes and all three BOLD inputs")
    metrics = expansion.aggregate([r["coverage"] for r in passed.values()])
    save(run / "native_coverage_summary.json", metrics)
    save(run / "ALL_200_BRAINNETOME_VERIFIED.json", dict(complete=True, subjects=200,
        rows=sum(r["rows"] for r in passed.values()), manifest_sha256=digest(run / "input_manifest.json"),
        preparation_protocol_sha256=binding))
    save(status, dict(phase="complete", usable=200, failed=0, total=200, gpus=0))
