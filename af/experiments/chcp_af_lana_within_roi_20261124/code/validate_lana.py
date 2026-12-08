"""Compare fixed LanA probability with independent CHCP Story–Math responses."""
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

ROOT = Path("/data01/zixi/ISBI/result")
DEPENDENCY = ROOT / "chcp_af_ifg_functional_localizer_20261124" / "code"
sys.path.insert(0, str(DEPENDENCY))
from ifg_localizer import (ATLAS, ATLAS_SHA, MIN_CLEAN, MOTION_LIMIT, UPSAMPLE, af, check_shared,
                           condition_number, digest, fmri_files, read, read_bold, save, task_design, SHARED)

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.stats import spearmanr, ttest_1samp

LANA_SHA = "a4263240836dbd92bd930c5c34c7e082b64c0faaa441cb42906ccbe944565e68"
REGIONS = {"LIFG": 2, "LPostTemp": 5}
Q = (.2, .4, .6, .8)
WORKERS = 4


def status(run, phase, **fields):
    record = dict(phase=phase, pid=os.getpid(), updated=str(datetime.now()), gpus=0, **fields)
    save(run / "workflow_status.json", record)
    print(record, flush=True)


def load_atlases(path):
    parcels = nib.load(ATLAS)
    lana = nib.load(path)
    assert parcels.shape == lana.shape and np.allclose(parcels.affine, lana.affine, atol=1e-7, rtol=0)
    labels = np.asanyarray(parcels.dataobj)
    prob = lana.get_fdata(dtype=np.float32)
    assert np.isfinite(prob).all() and (prob >= 0).all() and .1 < prob.max() <= 1
    return parcels, labels, prob


def configure(run, lana):
    ids, _, _ = check_shared(SHARED)
    assert digest(ATLAS) == ATLAS_SHA and digest(lana) == LANA_SHA
    parcel, labels, prob = load_atlases(lana)
    cutpoints = {key:np.quantile(prob[labels == value], Q).tolist() for key, value in REGIONS.items()}
    assert all(v[0] < v[-1] for v in cutpoints.values())
    config = dict(subjects=ids, regions=REGIONS, cutpoints=cutpoints,
                  lana_source="author OSF 7qj9b, 806-person voxelwise overlap with individual p<0.01 maps",
                  lana_sha256=LANA_SHA, evlab_sha256=ATLAS_SHA,
                  template=dict(dimensions=list(labels.shape), affine=parcel.affine.tolist()),
                  mapping="subject MNI-registered fs_LR32k midthickness; nearest discrete parcels, linear LanA",
                  primary="Language AP, within-person Spearman and upper-minus-lower atlas quintile in PSC",
                  replication="Language PA, exactly the same cutpoints",
                  boundary_sensitivity="discard vertices with atlas distance to exterior <=2mm",
                  code_sha256={str(p): digest(p) for p in (Path(__file__).resolve(), DEPENDENCY / "ifg_localizer.py")},
                  gpus=0, workers=WORKERS)
    path = run / "protocol.json"
    if path.exists():
        assert read(path) == config
    else:
        save(path, config)
    return config, digest(path)


def mapping(sid, lana):
    atlas, labels, prob = load_atlases(lana)
    mni = af.RAW / sid / "MNINonLinear"
    mesh = mni / "fsaverage_LR32k" / f"{sid}.L.midthickness.32k_fs_LR.surf.gii"
    xyz = nib.load(mesh).agg_data("pointset")
    ijk = nib.affines.apply_affine(np.linalg.inv(atlas.affine), xyz)
    nearest = np.rint(ijk).astype(int)
    inside = ((nearest >= 0) & (nearest < np.array(atlas.shape))).all(1)
    names = np.zeros(len(xyz), dtype=np.int8)
    names[inside] = labels[tuple(nearest[inside].T)]
    selected = np.flatnonzero(np.isin(names, list(REGIONS.values())))
    values = map_coordinates(prob, ijk[selected].T, order=1, mode="constant", cval=np.nan)
    assert np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
    border = np.zeros(len(selected))
    for code in REGIONS.values():
        use = names[selected] == code
        assert int(use.sum()) >= 30
        distances = distance_transform_edt(labels == code, sampling=atlas.header.get_zooms()[:3])
        edge = np.maximum(distances - min(atlas.header.get_zooms()[:3]) / 2, 0)
        border[use] = map_coordinates(edge, ijk[selected[use]].T, order=1)
    return len(xyz), selected, names[selected], values, border


def response(files, raw, tr):
    """Story minus Math in percent signal change with the existing task design."""
    n = len(raw)
    motion = np.loadtxt(files["motion"], ndmin=2)
    rms = np.loadtxt(files["rms"], ndmin=1)
    assert motion.shape[0] == len(rms) == n and np.isfinite(motion).all() and np.isfinite(rms).all()
    clean = rms <= MOTION_LIMIT
    assert clean.mean() >= MIN_CLEAN
    frames = np.flatnonzero(clean)
    motion = motion - motion[clean].mean(0)
    scale = motion[clean].std(0)
    motion = motion[:, scale > 1e-8] / scale[scale > 1e-8]
    basis = np.arange(1, int(np.floor(2*n*tr/128)) + 1)
    dct = np.cos(np.pi * (np.arange(n)[:, None] + .5) * basis / n)
    boxes, _, task, derivative, _ = task_design(n, tr, files)
    assert (np.sum((boxes[::UPSAMPLE] > 0) & clean[:, None], axis=0) >= 20).all()
    design = np.column_stack((task, derivative, np.ones(n), np.linspace(-1, 1, n), motion, dct))
    condition_number(design, clean)
    x = design[clean]
    y = 100 * (raw[clean] / raw[clean].mean(0) - 1)
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    adjacent = np.diff(frames) == 1
    before = residual[:-1][adjacent]
    rho = np.clip((before * residual[1:][adjacent]).sum() / max((before ** 2).sum(), 1e-10), -.8, .8)
    ar = rho ** np.diff(frames)
    sd = np.sqrt(1 - ar ** 2)
    wx = np.vstack((x[0], (x[1:] - ar[:, None] * x[:-1]) / sd[:, None]))
    wy = np.vstack((y[0], (y[1:] - ar[:, None] * y[:-1]) / sd[:, None]))
    beta = np.linalg.lstsq(wx, wy, rcond=None)[0]
    return beta[0] - beta[1], float(clean.mean())


def within_region(prob, y, cutpoints):
    loc = np.searchsorted(cutpoints, prob, side="left")
    means = [float(y[loc == i].mean()) if np.any(loc == i) else None for i in range(5)]
    counts = np.bincount(loc, minlength=5).tolist()
    rho = float(spearmanr(prob, y).statistic) if len(y) >= 20 and np.ptp(prob) and np.ptp(y) else None
    diff = means[-1] - means[0] if min(counts[0], counts[-1]) >= 5 else None
    return dict(vertices=len(y), spearman=rho, high_minus_low_psc=diff, quintile_means_psc=means,
                quintile_vertices=counts, atlas_range=[float(prob.min()), float(prob.max())] if len(y) else None)


def one_run(sid, direction, nvertices, vertices, region, lana_prob, dist, thresholds):
    files = fmri_files(sid, direction)
    missing = [str(p) for p in files.values() if not p.is_file() or not p.stat().st_size]
    if missing:
        return dict(missing=missing), np.full(len(vertices), np.nan)
    img = nib.load(files["bold"])
    time, cortex = img.header.get_axis(0), img.header.get_axis(1)
    assert img.shape[0] in (320, 321) and abs(time.step - .71) < .001 and time.start == 0
    name = "CIFTI_STRUCTURE_CORTEX_LEFT"
    columns = np.flatnonzero(cortex.name == name)
    assert cortex.nvertices[name] == nvertices and len(np.unique(cortex.vertex[columns])) == len(columns)
    lookup = np.full(nvertices, -1)
    lookup[cortex.vertex[columns]] = columns
    represented = np.flatnonzero(lookup[vertices] >= 0)
    data, valid = read_bold(img, lookup[vertices[represented]])
    valid &= data.std(0) > 1e-8
    data, represented = data[:, valid], represented[valid]
    y, clean = response(files, data, time.step)
    assert np.isfinite(y).all()
    full = np.full(len(vertices), np.nan)
    full[represented] = y
    report = dict(retained_motion_fraction=clean, signature=hashlib.sha256(data.tobytes()).hexdigest(), regions={})
    for k, code in REGIONS.items():
        in_region = (region == code) & np.isfinite(full)
        interior = in_region & (dist > 2.)
        report["regions"][k] = {
            "all": within_region(lana_prob[in_region], full[in_region], thresholds[k]),
            "interior": within_region(lana_prob[interior], full[interior], thresholds[k]),
        }
    return report, full


def process(run, sid, lana, config, binding):
    out = run / "subjects" / sid
    out.mkdir(parents=True, exist_ok=True)
    info, cache = out / "complete.json", out / "mapping.npz"
    if info.exists():
        report = read(info)
        assert report["binding"] == binding and digest(cache) == report["cache_sha256"]
        return report
    n, vertices, label, value, border = mapping(sid, lana)
    runs = {}
    effects = {}
    for direction in ("AP", "PA"):
        try:
            runs[direction], effects[direction] = one_run(sid, direction, n, vertices, label, value, border,
                                                         config["cutpoints"])
        except Exception:
            runs[direction] = dict(error=traceback.format_exc())
            effects[direction] = np.full(len(vertices), np.nan)
    tmp = out / "mapping.tmp.npz"
    np.savez_compressed(tmp, vertex=vertices, evlab=label, lana=value, boundary_mm=border, **effects)
    tmp.replace(cache)
    report = dict(subject=sid, binding=binding, cache_sha256=digest(cache), runs=runs)
    save(info, report)
    return report


def aggregate(rows):
    x = np.array([v for v in rows if v is not None])
    if len(x) < 2:
        return dict(n=len(x), estimate=None, ci95=None, p=None)
    rng = np.random.default_rng(42)
    sampling = rng.choice(x, size=(5000, len(x)), replace=True).mean(1)
    p_value = ttest_1samp(x, 0).pvalue
    return dict(n=len(x), estimate=float(x.mean()), ci95=np.quantile(sampling, [.025, .975]).tolist(),
                positive=int((x > 0).sum()), p=float(p_value))


def summarize(result):
    output = {}
    for direction in ("AP", "PA"):
        scanned = {sid: d["runs"][direction] for sid, d in result.items()}
        unique = {}
        for sid, r in scanned.items():
            if "signature" in r:
                unique.setdefault(r["signature"], []).append(sid)
        duplicates = sorted(s for group in unique.values() if len(group) > 1 for s in group)
        good = {sid:r for sid, r in scanned.items() if "regions" in r and sid not in duplicates}
        groups = {}
        for name in REGIONS:
            groups[name] = {}
            for kind in ("all", "interior"):
                records = [r["regions"][name][kind] for r in good.values()]
                effects = {key:aggregate([v[key] for v in records]) for key in ("spearman", "high_minus_low_psc")}
                effects["quintile_psc"] = [aggregate([v["quintile_means_psc"][i] for v in records]) for i in range(5)]
                effects["median_vertices"] = float(np.median([v["vertices"] for v in records]))
                groups[name][kind] = effects
        primary = [(groups[k]["all"][m]["p"], groups[k]["all"][m]) for k in REGIONS
                   for m in ("spearman", "high_minus_low_psc")]
        ceiling = 0
        for i, (p, row) in enumerate(sorted(primary, key=lambda x: x[0])):
            ceiling = max(ceiling, min(1., (len(primary)-i)*p))
            row["holm_p"] = ceiling
        output[direction] = dict(subjects=len(good), duplicates=duplicates, regions=groups,
                                 missing=sorted(s for s, d in scanned.items() if "missing" in d),
                                 rejected=sorted(s for s, d in scanned.items() if "error" in d))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--lana", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run, lana = args.run.resolve(), args.lana.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config, binding = configure(run, lana)
        if args.preflight:
            proof = process(run, "3001", lana, config, binding)
            assert all("regions" in p for p in proof["runs"].values()), proof
            save(run / "preflight.json", proof)
            return
        assert read(run / "preflight.json")["binding"] == binding
        if (run / "ALL_COMPLETE.json").exists():
            return
        save(run / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()), binding=binding, gpus=0))
        ready = {}
        status(run, "mapping", attempted=0, target=len(config["subjects"]))
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            tasks = {pool.submit(process, run, sid, lana, config, binding):sid for sid in config["subjects"]}
            for future in as_completed(tasks):
                sid = tasks[future]
                ready[sid] = future.result()
                status(run, "mapping", attempted=len(ready), target=len(config["subjects"]))
        result = summarize(ready)
        save(run / "summary.json", dict(complete=True, binding=binding, cutpoints=config["cutpoints"], **result))
        save(run / "ALL_COMPLETE.json", dict(complete=True, summary_sha256=digest(run / "summary.json")))
        status(run, "complete", AP=result["AP"]["subjects"], PA=result["PA"]["subjects"])


if __name__ == "__main__":
    main()
