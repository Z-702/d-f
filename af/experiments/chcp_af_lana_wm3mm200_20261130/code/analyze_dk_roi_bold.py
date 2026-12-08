"""Summarize Language AP activity in left DK parcels and at AF posterior ends."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata, t

ROOT = Path("/data01/zixi/ISBI/result")
RAW = Path("/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip")
UPSTREAM = ROOT / "chcp_af_dk200_bold4_20261129"
LANARUN = ROOT / "chcp_af_lana_wm3mm200_20261130"
sys.path.insert(0, str(UPSTREAM / "code"))
import dk_bold

ROIS = ("superiortemporal", "middletemporal", "inferiorparietal", "bankssts",
        "supramarginal", "pSTG", "pMTG")
CLASSES = ("neither", "frontal_only", "posterior_only", "both")
SIGNALS = ("story", "math", "story_minus_math")


def read(path):
    return json.loads(path.read_text())


def signals(waveforms):
    story = waveforms[:, :18].mean(axis=1, dtype=np.float64)
    math = waveforms[:, 18:].mean(axis=1, dtype=np.float64)
    return np.column_stack((story, math, story - math))


def stats(x):
    a = np.asarray(x, dtype=np.float64)
    n = len(a)
    if not n:
        return {"n_subjects": 0, "mean": None, "ci95": None}
    mean = a.mean()
    half = t.ppf(.975, n - 1)*a.std(ddof=1)/np.sqrt(n) if n > 1 else None
    return {"n_subjects": n, "mean": float(mean),
            "ci95": [float(mean-half), float(mean+half)] if half is not None else None}


def metrics(values, indices):
    return dict(zip(SIGNALS, map(float, values[indices].mean(0)))) if len(indices) else None


def coverage(masks, values):
    return {roi: {"vertices": int(mask.sum()), "values": metrics(values, np.flatnonzero(mask))}
            for roi, mask in masks.items()}


def native_rois(sid):
    root = RAW / sid
    fs = root / "T1w" / sid
    labels, _, names = nib.freesurfer.read_annot(str(fs / "label/lh.aparc.annot"))
    cortex = np.zeros(len(labels), dtype=bool)
    cortex[nib.freesurfer.read_label(str(fs / "label/lh.cortex.label"))] = True
    coords = nib.load(root / "T1w/Native" / f"{sid}.L.white.native.surf.gii").agg_data("pointset")
    assert len(coords) == len(labels)
    cutoff = read(LANARUN / "subjects" / sid / "complete.json")["temporal_y"]
    region = {name: cortex & (labels == names.index(name.encode())) for name in ROIS[:-2]}
    region["pSTG"] = region["superiortemporal"] & (coords[:, 1] <= cutoff)
    region["pMTG"] = region["middletemporal"] & (coords[:, 1] <= cutoff)
    return region, labels, names


def endpoint(sid, regions, native_labels, names):
    with np.load(UPSTREAM / "bold" / sid / "L.npz", allow_pickle=False) as b, \
         np.load(UPSTREAM / "anatomy" / sid / "L/labels.npz", allow_pickle=False) as a, \
         np.load(LANARUN / "subjects" / sid / "labels.npz", allow_pickle=False) as lana:
        rows = b["rows"]
        assert np.array_equal(rows, lana["rows"]) and np.array_equal(rows, a["source_streamline"][rows])
        assert np.array_equal(b["labels"], a["label"][rows])
        orientation = a["frontal_side"][rows]
        assert np.isin(orientation, (0, 1)).all()
        vertex = a["vertex"][rows, 1-orientation]
        signal_ids = b["wave_index"][:, 1]
        feature = signals(b["waveforms"])
        y = lana["labels"]
    n_region = np.bincount(native_labels[vertex][native_labels[vertex]>=0], minlength=len(names))
    output = {}
    for roi, mask in regions.items():
        take = mask[vertex]
        seen = np.unique(signal_ids[take])
        unambiguous = np.setdiff1d(seen, np.unique(signal_ids[~take]))
        positive = np.unique(signal_ids[take & ((y & 2) != 0)])
        negative = np.unique(signal_ids[take & ((y & 2) == 0)])
        yes = np.intersect1d(np.setdiff1d(positive, negative), unambiguous)
        no = np.intersect1d(np.setdiff1d(negative, positive), unambiguous)
        c = {}
        for code, k in enumerate(CLASSES):
            own = np.unique(signal_ids[take & (y == code)])
            conflicting = np.unique(signal_ids[take & (y != code)])
            v = np.intersect1d(np.setdiff1d(own, conflicting), unambiguous)
            c[k] = {"vertices": len(v), "values": metrics(feature, v)}
        a = {"fibers": int(take.sum()), "vertices": len(unambiguous), "roi_boundary_excluded": len(seen)-len(unambiguous),
             "values": metrics(feature, unambiguous), "classes": c, "posterior_hit_auc": None,
             "posterior_hit_minus_nonhit": None}
        if min(len(yes), len(no)) >= 5:
            y0, y1 = feature[no, 2], feature[yes, 2]
            a["posterior_hit_auc"] = float((rankdata(np.r_[y0, y1])[len(no):].sum()
                                           - len(yes)*(len(yes)+1)/2)/(len(yes)*len(no)))
            a["posterior_hit_minus_nonhit"] = float(y1.mean()-y0.mean())
        output[roi] = a
    return {"rois": output, "all_dk_fiber_counts": dict(zip((x.decode() for x in names), n_region.tolist()))}


def whole_roi(sid, regions):
    af, lang = dk_bold.AF, dk_bold.LANG
    fmri, motion, events, missing = af.language_input(sid)
    assert not missing, missing
    mni = RAW / sid / "MNINonLinear"
    native = nib.load(mni / "Native" / f"{sid}.L.midthickness.native.surf.gii").agg_data("pointset")
    coarse = nib.load(mni / "fsaverage_LR32k" / f"{sid}.L.midthickness.32k_fs_LR.surf.gii").agg_data("pointset")
    image = nib.load(fmri)
    time, brain = [image.header.get_axis(i) for i in (0, 1)]
    name = "CIFTI_STRUCTURE_CORTEX_LEFT"
    cols = np.flatnonzero(brain.name == name)
    assert len(coarse) == brain.nvertices[name] and all(len(a)==len(native) for a in regions.values())
    dist, nearest = cKDTree(native).query(coarse[brain.vertex[cols]])
    masks = {r: mask[nearest] & (dist <= 2) for r, mask in regions.items()}
    use = np.any(list(masks.values()), axis=0)
    times, valid = lang.read_bold(image, cols[use])
    wave, good, _ = af.condition_profiles(times, np.loadtxt(motion, ndmin=2), events, time.step)
    valid &= good & np.isfinite(wave).all((1, 2)) & (wave.std(2)>1e-8).all(1)
    order = [af.CONDITIONS.index(k) for k in ("story", "math")]
    values = signals(wave[:, order, :].reshape(-1, 36))
    return coverage({r: mask[use] & valid for r, mask in masks.items()}, values)


def analyze(sid, full):
    masks, labels, names = native_rois(sid)
    result = {"endpoint": endpoint(sid, masks, labels, names)}
    if full:
        result["whole"] = whole_roi(sid, masks)
    return sid, result


def summarize(roi, entries):
    values = [a["values"] for a in entries if a["values"] is not None]
    result = {"total_vertices": sum(v["vertices"] for v in entries),
              **{s: stats([v[s] for v in values]) for s in SIGNALS}}
    if "fibers" in entries[0]:
        result["fibers"] = sum(a["fibers"] for a in entries)
        result["roi_boundary_excluded"] = sum(a["roi_boundary_excluded"] for a in entries)
        result["classes"] = {k: summarize(roi, [a["classes"][k] for a in entries]) for k in CLASSES}
        for k in ("posterior_hit_auc", "posterior_hit_minus_nonhit"):
            result[k] = stats([a[k] for a in entries if a[k] is not None])
    return result


def main(args):
    m = read(UPSTREAM / "BOLD_200_COMPLETE.json")
    l = read(LANARUN / "INPUTS_200_VERIFIED.json")
    assert m["complete"] and l["complete"] and len(m["records"]) == 200 and set(m["records"]) == set(l["records"])
    ids = sorted(m["records"])
    example = ids[0]
    with np.load(UPSTREAM / "bold" / example / "L.npz", allow_pickle=False) as z:
        schema = {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        by_subject = dict(ex.map(lambda sid: analyze(sid, args.whole), ids))
    results = {"endpoint": {r: summarize(r, [a["endpoint"]["rois"][r] for a in by_subject.values()])
                            for r in ROIS}}
    if args.whole:
        results["whole"] = {r: summarize(r, [a["whole"][r] for a in by_subject.values()]) for r in ROIS}
    provenance = {"example": example, "record_keys": sorted(m["records"][example]),
                  "side_keys": sorted(m["records"][example]["sides"]["L"]), "npz_schema": schema}
    rows = [rec["endpoint"]["all_dk_fiber_counts"] for rec in by_subject.values()]
    counts = {k: sum(a.get(k, 0) for a in rows) for k in set().union(*rows)}
    assert sum(counts.values()) == sum(l["counts"])
    print(json.dumps({"provenance": provenance, "n_subjects": len(ids), "n_fibers": sum(l["counts"]),
                      "signal": "condition-locked residual-SD units; no GLM beta or percent-signal-change",
                      "endpoint_dk_counts": counts, "results": results, "by_subject": by_subject},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    main(parser.parse_args())
