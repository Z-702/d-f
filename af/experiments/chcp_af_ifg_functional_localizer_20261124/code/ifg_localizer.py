"""Subject-disjoint test of PA-localized IFG endpoints using AP and AF features."""
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import hashlib
from pathlib import Path
import sys
import traceback

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path("/data01/zixi/ISBI/result")
AF_RUN = ROOT / "chcp_af_brainnetome200_all_eligible_20261120"
COUPLING = ROOT / "chcp_af_language_coupling_20261121"
sys.path[:0] = [str(AF_RUN / "code"), str(COUPLING / "code")]
from prepare_brainnetome import SHARED, af, check_shared, digest, read, read_bold, save
from language_coupling import MOTION_LIMIT, MIN_CLEAN, UPSAMPLE, condition_number, task_design

ATLAS = SHARED / "allParcels_language_SN220.nii"
ATLAS_SHA = "81541a717c47f38b44c79825ab9620be1569333692c9ec34b63d41855eecd055"
LABEL = 2
QUANTILE = 0.20
WORKERS = 4


def status(run, phase, **fields):
    record = dict(phase=phase, pid=os.getpid(), updated=str(datetime.now()), gpus=0, **fields)
    save(run / "workflow_status.json", record)
    print(record, flush=True)


def fmri_files(subject, direction):
    name = f"tfMRI_Language_{direction}"
    base = af.RAW / subject / "MNINonLinear/Results" / name
    return dict(bold=base / (name + "_Atlas.dtseries.nii"), motion=base / "Movement_Regressors.txt",
                rms=base / "Movement_RelativeRMS.txt", math=base / "EVs/math.txt",
                story=base / "EVs/story.txt")


def configure(run):
    ids, folds, _ = check_shared(SHARED)
    manifest = AF_RUN / "input_manifest.json"
    proof = read(AF_RUN / "ALL_200_BRAINNETOME_VERIFIED.json")
    assert proof["complete"] and proof["manifest_sha256"] == digest(manifest) and digest(ATLAS) == ATLAS_SHA
    records = read(manifest)["subjects"]
    missing = {sid: [str(p) for direction in ("AP", "PA") for p in fmri_files(sid, direction).values()
                     if not p.is_file() or p.stat().st_size == 0] for sid in ids}
    missing = {sid: files for sid, files in missing.items() if files}
    features = dict(atlas_sha256=ATLAS_SHA, atlas_label=LABEL, roi="left IFG",
                    pa_label="individual Story-Math standardized contrast: upper/lower 20% of valid ROI vertices",
                    min_positive_contrast=0, quantile=QUANTILE, max_endpoint_mm=af.CORTEX_DISTANCE_MM,
                    input_bold="independent AP, original condition-event profiles, 18 frames per end",
                    observations="one row per unique cortical target vertex, average all corresponding AF geometry",
                    analysis="within-subject class-balanced test metrics, fixed subject 5fold",
                    subjects=ids, folds=folds, missing=missing, gpus=0, workers=WORKERS,
                    source_hashes={str(p): digest(p) for p in (manifest, SHARED / "folds.json",
                        Path(__file__).resolve(), Path(af.__file__), COUPLING / "code/language_coupling.py",
                        AF_RUN / "code/prepare_brainnetome.py")})
    path = run / "protocol.json"
    if path.is_file():
        assert read(path) == features
    else:
        save(path, features)
    return features, digest(path), records


def cortical_axes(image, vertices):
    series, brain = image.header.get_axis(0), image.header.get_axis(1)
    assert image.shape[0] in (320, 321) and abs(series.step - .71) < .001 and series.start == 0
    lookups = []
    for name, xyz in zip(("LEFT", "RIGHT"), vertices):
        roi = "CIFTI_STRUCTURE_CORTEX_" + name
        columns = np.flatnonzero(brain.name == roi)
        vertex = brain.vertex[columns]
        assert brain.nvertices[roi] == len(xyz) and len(vertex) == len(np.unique(vertex))
        assert ((vertex >= 0) & (vertex < len(xyz))).all()
        lookup = np.full(len(xyz), -1, dtype=np.int32)
        lookup[vertex] = columns
        lookups.append(lookup)
    return lookups, series.step


def contrast(files, data, tr):
    """GLM contrast scaled by variance after fitting common AR(1) whitening."""
    n = len(data)
    motion = np.loadtxt(files["motion"], ndmin=2)
    rms = np.loadtxt(files["rms"], ndmin=1)
    assert motion.shape[0] == len(rms) == n and np.isfinite(motion).all() and np.isfinite(rms).all()
    clean = rms <= MOTION_LIMIT
    assert clean.mean() >= MIN_CLEAN
    frames = np.flatnonzero(clean)
    motion = motion - motion[clean].mean(0)
    scale = motion[clean].std(0)
    motion = motion[:, scale > 1e-8] / scale[scale > 1e-8]
    basis = np.arange(1, int(np.floor(2 * n * tr / 128)) + 1)
    dct = np.cos(np.pi * (np.arange(n)[:, None] + .5) * basis / n)
    box, _, design, deriv, _ = task_design(n, tr, files)
    assert (np.sum((box[::UPSAMPLE] > 0) & clean[:, None], axis=0) >= 20).all()
    design = np.column_stack((design, deriv, np.ones(n), np.linspace(-1, 1, n), motion, dct))
    condition_number(design, clean)
    x, y = design[clean], data[clean]
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    consecutive = np.diff(frames) == 1
    past = residual[:-1][consecutive]
    rho = np.clip((past * residual[1:][consecutive]).sum() / max((past ** 2).sum(), 1e-10), -.8, .8)
    decay = rho ** np.diff(frames)
    weight = np.sqrt(1 - decay ** 2)
    wx = np.vstack((x[0], (x[1:] - decay[:, None] * x[:-1]) / weight[:, None]))
    wy = np.vstack((y[0], (y[1:] - decay[:, None] * y[:-1]) / weight[:, None]))
    fit = np.linalg.pinv(wx)
    coeff = fit @ wy
    noise = np.sqrt(((wy - wx @ coeff) ** 2).sum(0) / (len(wy) - wx.shape[1]))
    contrast_sd = np.linalg.norm(fit[0] - fit[1]) * noise
    valid = np.isfinite(contrast_sd) & (contrast_sd > 1e-8)
    score = np.divide(coeff[0] - coeff[1], contrast_sd, out=np.zeros(len(noise)), where=valid)
    return score, valid, float(clean.mean())


def average_groups(values, row_group, size):
    totals = np.zeros((size, values.shape[1]), dtype=np.float64)
    np.add.at(totals, row_group, values)
    return (totals / np.bincount(row_group, minlength=size)[:, None]).astype(np.float32)


def subject(run, sid, binding, record):
    destination = run / "subjects" / sid
    destination.mkdir(parents=True, exist_ok=True)
    meta, cache = destination / "complete.json", destination / "features.npz"
    if meta.is_file():
        previous = read(meta)
        assert previous["binding"] == binding
        if previous["usable"]:
            assert digest(cache) == previous["sha256"]
        return previous
    ap, pa = (fmri_files(sid, d) for d in ("AP", "PA"))
    surface_root = af.RAW / sid / "MNINonLinear/fsaverage_LR32k"
    surface_paths = [surface_root / f"{sid}.{hemi}.midthickness.32k_fs_LR.surf.gii" for hemi in ("L", "R")]
    xyz = [nib.load(p).agg_data("pointset") for p in surface_paths]
    ap_img, pa_img = [nib.load(files["bold"]) for files in (ap, pa)]
    ap_columns, ap_tr = cortical_axes(ap_img, xyz)
    pa_columns, pa_tr = cortical_axes(pa_img, xyz)
    atlas = nib.load(ATLAS)
    mask = np.asanyarray(atlas.dataobj)
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(atlas.affine), xyz[0])).astype(int)
    inside = ((ijk >= 0) & (ijk < np.array(mask.shape))).all(1)
    parcel = np.zeros(len(ijk), dtype=bool)
    parcel[inside] = mask[tuple(ijk[inside].T)] == LABEL
    roi = np.flatnonzero(parcel & (pa_columns[0] >= 0) & (ap_columns[0] >= 0))
    assert len(roi) >= 30
    pa_bold, pa_good = read_bold(pa_img, pa_columns[0][roi])
    pa_score, pa_valid, pa_clean = contrast(pa, pa_bold, pa_tr)
    valid_roi = roi[pa_good & pa_valid]
    keep_scores = pa_score[pa_good & pa_valid]
    assert len(valid_roi) >= 30
    raw_pa_signature = hashlib.sha256(pa_bold.tobytes()).hexdigest()
    ranked = valid_roi[np.argsort(keep_scores, kind="stable")]
    q = int(len(ranked) * QUANTILE)
    labels = np.full(len(xyz[0]), -1, dtype=np.int8)
    labels[ranked[:q]] = 0
    labels[ranked[-q:]] = 1
    score = np.zeros(len(xyz[0]))
    score[valid_roi] = keep_scores
    labels[(labels == 1) & (score <= 0)] = -1
    geometry = AF_RUN / "subjects" / sid / "features.npz"
    assert digest(geometry) == record["features_sha256"]
    with np.load(geometry, allow_pickle=False) as z:
        curves = z["geometry"]
    left = np.flatnonzero(ap_columns[0] >= 0)
    left_dist, left_local = cKDTree(xyz[0][left]).query(curves[:, [0, -1]])
    left_vertex = left[left_local]
    hit = parcel[left_vertex] & (left_dist <= af.CORTEX_DISTANCE_MM)
    tracks, side = np.nonzero(hit & (hit.sum(1)[:, None] == 1) & (labels[left_vertex] >= 0))
    vertex = left_vertex[tracks, side]
    right = np.flatnonzero(ap_columns[1] >= 0)
    opposite_xyz = np.concatenate((xyz[0][left], xyz[1][right]))
    opposite_cols = np.concatenate((ap_columns[0][left], ap_columns[1][right]))
    distal_dist, distal_index = cKDTree(opposite_xyz).query(curves[tracks, 24 * (1 - side)])
    coords = np.column_stack((ap_columns[0][vertex], opposite_cols[distal_index]))
    ap_roi_columns = ap_columns[0][roi]
    used, indices = np.unique(np.r_[coords.ravel(), ap_roi_columns], return_inverse=True)
    endpoint_idx = indices[:coords.size].reshape(-1, 2)
    ap_roi_idx = indices[coords.size:]
    raw, raw_good = read_bold(ap_img, used)
    assert raw.shape[0] != pa_bold.shape[0] or not np.array_equal(raw[:, ap_roi_idx], pa_bold), sid
    ap_score, ap_valid, ap_clean = contrast(ap, raw[:, ap_roi_idx], ap_tr)
    ap_local = np.zeros(len(xyz[0]))
    ap_local[roi] = ap_score
    ap_rank_valid = np.zeros(len(xyz[0]), dtype=bool)
    ap_rank_valid[roi] = ap_valid
    profiles, profile_good, _ = af.condition_profiles(raw, np.loadtxt(ap["motion"], ndmin=2),
                                                       [ap[k] for k in af.CONDITIONS], ap_tr)
    keep = (raw_good & profile_good)[endpoint_idx].all(1)
    keep &= (distal_dist <= af.CORTEX_DISTANCE_MM) & ap_rank_valid[vertex]
    tracks, side, vertex, endpoint_idx = (a[keep] for a in (tracks, side, vertex, endpoint_idx))
    unique, inverse = np.unique(vertex, return_inverse=True)
    counts = np.bincount(labels[unique], minlength=2).tolist()
    report = dict(subject=sid, binding=binding, counts=counts,
                  fibers=len(tracks), usable=min(counts) > 0, pa_signature=raw_pa_signature,
                  roi_vertices=len(valid_roi), pa_clean=pa_clean, ap_clean=ap_clean)
    if report["usable"]:
        selected = curves[tracks]
        selected[side == 1] = selected[side == 1, ::-1]
        full = average_groups(selected.reshape(-1, 75), inverse, len(unique))
        rel = average_groups((selected - selected[:, :1]).reshape(-1, 75), inverse, len(unique))
        signal = profiles[endpoint_idx].transpose(0, 2, 1, 3).reshape(-1, 72)
        tmp = destination / "features.tmp.npz"
        np.savez_compressed(tmp, label=labels[unique], vertex=unique, xyz=xyz[0][unique],
                            shape=full, relative=rel, bold=average_groups(signal, inverse, len(unique)),
                            ap_score=ap_local[unique], pa_score=score[unique], tracks=tracks, side=side,
                            fiber_vertex=inverse)
        tmp.replace(cache)
        report["sha256"] = digest(cache)
    save(meta, report)
    return report


def subject_weights(labels, subject_id):
    result = np.empty(len(labels))
    for i in np.unique(subject_id):
        group = subject_id == i
        for cls in (0, 1):
            subset = group & (labels == cls)
            result[subset] = 1. / subset.sum()
    return result


def score(y, scores, subject_id):
    weight = subject_weights(y, subject_id)
    return dict(balanced_accuracy=float(balanced_accuracy_score(y, scores > 0, sample_weight=weight)),
                auc=float(roc_auc_score(y, scores, sample_weight=weight)))


def validate(run, plan, accepted):
    keys = ("label", "xyz", "shape", "relative", "bold", "ap_score", "pa_score")
    chunks = {k: [] for k in (*keys, "subject", "fold")}
    fold_of = {s: f["fold"] for f in plan["folds"] for s in f["test_subjects"]}
    for i, sid in enumerate(plan["subjects"]):
        if sid not in accepted:
            continue
        path = run / "subjects" / sid / "features.npz"
        assert digest(path) == accepted[sid]["sha256"]
        with np.load(path, allow_pickle=False) as z:
            for key in keys:
                chunks[key].append(z[key])
            chunks["subject"].append(np.full(len(z["label"]), i))
            chunks["fold"].append(np.full(len(z["label"]), fold_of[sid]))
    data = {k: np.concatenate(v) for k, v in chunks.items()}
    a, s = (data["bold"][:, j*36:(j+1)*36] for j in range(2))
    d = data["relative"]
    models = dict(xyz=data["xyz"], geometry=data["shape"], relative=d, math=a, story=s,
                  joint_bold=data["bold"], relative_story=np.c_[d, s],
                  relative_math=np.c_[d, a], relative_both=np.c_[d, data["bold"]],
                  absolute_both=np.c_[data["shape"], data["bold"]],
                  group_location_and_bold=np.c_[data["xyz"], data["bold"]])
    metrics, oof = [], {k: np.zeros(len(data["label"])) for k in (*models, "xyz_nonlinear", "ap_contrast")}
    oof["ap_contrast"] = data["ap_score"]
    for f in range(1, 6):
        test = data["fold"] == f
        y, sid = data["label"], data["subject"]
        train_weight = subject_weights(y[~test], sid[~test])
        train_weight /= train_weight.mean()
        assert set(sid[test]).isdisjoint(sid[~test])
        for name, x in models.items():
            scaler = StandardScaler().fit(x[~test], sample_weight=train_weight)
            model = RidgeClassifier(alpha=1.0, solver="cholesky")
            model.fit(scaler.transform(x[~test]), y[~test], sample_weight=train_weight)
            oof[name][test] = model.decision_function(scaler.transform(x[test]))
        model = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=23, min_samples_leaf=50,
                                               early_stopping=False, random_state=42)
        model.fit(data["xyz"][~test], y[~test], sample_weight=train_weight)
        oof["xyz_nonlinear"][test] = model.decision_function(data["xyz"][test])
        values = {name: score(y[test], pred[test], sid[test]) for name, pred in oof.items()}
        metrics.append(dict(fold=f, train_subjects=len(np.unique(sid[~test])),
                            test_subjects=len(np.unique(sid[test])), models=values))
    names = ("balanced_accuracy", "auc")
    means = {model: {metric: float(np.mean([m["models"][model][metric] for m in metrics]))
                     for metric in names} for model in oof}
    np.savez_compressed(run / "out_of_fold.npz", label=data["label"], subject=data["subject"],
                        fold=data["fold"], **oof)
    return metrics, means


def run_pilot(run, plan, binding, records):
    done, errors = {}, {}
    ids = [s for s in plan["subjects"] if s not in plan["missing"]]
    status(run, "preparing", total=len(ids), processed=0)
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        tasks = {executor.submit(subject, run, s, binding, records[s]): s for s in ids}
        for future in as_completed(tasks):
            sid = tasks[future]
            try:
                done[sid] = future.result()
            except Exception:
                errors[sid] = traceback.format_exc()
                save(run / "preparation_errors.json", errors)
            status(run, "preparing", processed=len(done)+len(errors), total=len(ids), errors=len(errors))
    signatures = {}
    for sid, report in done.items():
        signatures.setdefault(report["pa_signature"], []).append(sid)
    duplicates = sorted(sid for group in signatures.values() if len(group) > 1 for sid in group)
    accepted = {s: v for s, v in done.items() if v["usable"] and s not in duplicates}
    missing_classes = sorted(s for s, d in done.items() if not d["usable"])
    status(run, "evaluating", subjects=len(accepted), errors=len(errors))
    folds, means = validate(run, plan, accepted)
    summary = dict(complete=True, attempted=len(ids), subjects=len(accepted), input_missing=plan["missing"],
                   duplicates=duplicates, excluded_without_both_classes=missing_classes,
                   excluded_qc=sorted(errors), vertices=np.sum([v["counts"] for v in accepted.values()], axis=0).tolist(),
                   fibers=sum(v["fibers"] for v in accepted.values()), folds=folds, means=means)
    save(run / "summary.json", summary)
    save(run / "ALL_PILOT_COMPLETE.json", dict(complete=True, summary_sha256=digest(run / "summary.json")))
    status(run, "complete", subjects=len(accepted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, binding, records = configure(run)
        if args.preflight:
            case = subject(run, "3001", binding, records["3001"])
            assert case["usable"]
            save(run / "preflight.json", case)
            return
        assert read(run / "preflight.json")["binding"] == binding
        if (run / "ALL_PILOT_COMPLETE.json").exists():
            return
        save(run / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()), gpus=0, binding=binding))
        run_pilot(run, plan, binding, records)


if __name__ == "__main__":
    main()
