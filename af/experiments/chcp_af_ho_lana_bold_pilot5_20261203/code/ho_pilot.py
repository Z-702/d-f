"""Compare Harvard–Oxford and DK coverage of LanA, Language AP, and left AF endpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

ROOT = Path("/data01/zixi/ISBI/result")
DK = ROOT / "chcp_af_dk200_bold4_20261129"
LANA = ROOT / "chcp_af_lana_wm3mm200_20261130"
PILOT = ROOT / "chcp_af_anatomical_roi_pilot5_20261129"
sys.path[:0] = [str(DK / "code"), str(PILOT / "code")]
from dk_bold import AF, LANG, RAW, digest, read, save
from map_rois import BROCA_DK, FRONTAL, TEMPORAL, annot, surf

FSL = Path("/data01/software/fsl/data")
HO_XML = FSL / "atlases/HarvardOxford-Cortical.xml"
HO_NII = FSL / "atlases/HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz"
THRESHOLDS = (25, 50, 75)
ATLAS_REGIONS = {
    "IFGtri": "Inferior Frontal Gyrus, pars triangularis",
    "IFGop": "Inferior Frontal Gyrus, pars opercularis",
    "pSTG": "Superior Temporal Gyrus, posterior division",
    "pMTG": "Middle Temporal Gyrus, posterior division",
    "pSMG": "Supramarginal Gyrus, posterior division",
}
TARGETS = ("Broca", "pSTG", "pMTG", "extended")


def atlas():
    img = nib.load(HO_NII)
    template = nib.load(FSL / "standard/MNI152_T1_2mm.nii.gz")
    assert img.shape[:3] == template.shape and np.allclose(img.affine, template.affine)
    indices = {n.text.strip(): int(n.attrib["index"]) for n in ET.parse(HO_XML).findall(".//label")}
    channels = {name: indices[x] for name, x in ATLAS_REGIONS.items()}
    volumes = {name: np.asarray(img.dataobj[..., c], dtype=np.float32) for name, c in channels.items()}
    assert all(0 <= x.min() < x.max() <= 100 for x in volumes.values())
    return img.affine, volumes, channels


def tissue_area(xyz, faces):
    tri = xyz[faces].astype(np.float64)
    weight = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)/6
    return np.bincount(faces.ravel(), weights=np.repeat(weight, 3), minlength=len(xyz))


def divide(numerator, denominator):
    return float(numerator/denominator) if denominator else None


def profile_summary(story_math):
    return dict(vertices=len(story_math),
                story_minus_math=float(story_math.mean()) if len(story_math) else None,
                positive_fraction=float((story_math > 0).mean()) if len(story_math) else None)


def bold_on_surface(sid, native, cortex, masks):
    fmri, motion, events, missing = AF.language_input(sid)
    assert not missing
    root = RAW / sid / "MNINonLinear/fsaverage_LR32k"
    coarse, _ = surf(root / f"{sid}.L.midthickness.32k_fs_LR.surf.gii")
    img = nib.load(fmri)
    time, brain = [img.header.get_axis(i) for i in (0, 1)]
    name = "CIFTI_STRUCTURE_CORTEX_LEFT"
    assert len(coarse) == brain.nvertices[name]
    columns = np.flatnonzero(brain.name == name)
    surface_ids = np.flatnonzero(cortex)
    distance, index = cKDTree(native[surface_ids]).query(coarse[brain.vertex[columns]])
    near = surface_ids[index]
    has_roi = np.logical_or.reduce([a[near] for a in masks])
    use = (distance <= 2.) & has_roi
    traces, valid = LANG.read_bold(img, columns[use])
    wave, good, _ = AF.condition_profiles(traces, np.loadtxt(motion, ndmin=2), events, time.step)
    valid &= good & np.isfinite(wave).all((1, 2)) & (wave.std(2)>1e-8).all(1)
    i, j = (AF.CONDITIONS.index(k) for k in ("story", "math"))
    delta = wave[:, i].mean(1) - wave[:, j].mean(1)
    return near[use][valid], delta[valid], float(np.mean(distance[has_roi] <= 2.))


def endpoint_contrast(wave_ids, hit, delta):
    y1, y0 = [np.unique(wave_ids[mask]) for mask in (hit, ~hit)]
    yes, no = np.setdiff1d(y1, y0), np.setdiff1d(y0, y1)
    result = dict(hit=profile_summary(delta[yes]), miss=profile_summary(delta[no]),
                  ambiguous_vertices=int(np.intersect1d(y1, y0).size), auc=None)
    if len(yes) >= 5 and len(no) >= 5:
        result["auc"] = float(roc_auc_score(np.r_[np.ones(len(yes)), np.zeros(len(no))], delta[np.r_[yes, no]]))
    return result


def subject(run, sid, atlas_affine, volumes):
    t1 = RAW / sid / "T1w"
    fs = t1 / sid
    w, faces = surf(t1 / "Native" / f"{sid}.L.white.native.surf.gii")
    native, tri = surf(RAW / sid / "MNINonLinear/Native" / f"{sid}.L.midthickness.native.surf.gii")
    assert len(w) == len(native) and np.array_equal(np.sort(faces, axis=1), np.sort(tri, axis=1))
    orig = nib.load(fs / "mri/orig.mgz")
    p, _ = nib.freesurfer.read_geometry(str(fs / "surf/lh.white"))
    transformed = nib.affines.apply_affine(orig.affine @ np.linalg.inv(orig.header.get_vox2ras_tkr()), p)
    scanner_error = float(np.linalg.norm(w-transformed, axis=1).max())
    assert scanner_error < .01
    cortex = np.zeros(len(w), dtype=bool)
    cortex[nib.freesurfer.read_label(str(fs / "label/lh.cortex.label"))] = True
    dk, names = annot(fs / "label/lh.aparc.annot")
    assert len(dk) == len(w)

    def mask(parts):
        return cortex & np.isin(dk, [names.index(n) for n in parts])

    cutoff = float(np.quantile(w[mask(("transversetemporal",)), 1], .05))
    post = w[:, 1] <= cutoff
    psmg = mask(("supramarginal",)) & post
    original = {"Broca": mask(BROCA_DK), "pSTG": post & mask(("superiortemporal",)),
                "pMTG": post & mask(("middletemporal",))}
    original["extended"] = original["pSTG"] | original["pMTG"] | psmg
    coordinates = nib.affines.apply_affine(np.linalg.inv(atlas_affine), native).T
    prob = {key: map_coordinates(value, coordinates, order=1, mode="constant")
            for key, value in volumes.items()}
    ho = {"Broca": np.maximum(prob["IFGop"], prob["IFGtri"]),
          "pSTG": prob["pSTG"], "pMTG": prob["pMTG"],
          "extended": np.maximum.reduce([prob[k] for k in ("pSTG", "pMTG", "pSMG")])}
    left_cortex = cortex & (native[:, 0] < 0)
    versions = {"DK": original, **{f"HO{t}": {k:(a >= t) & left_cortex for k,a in ho.items()}
                                  for t in THRESHOLDS}}
    lp = LANA / "subjects" / sid / "lh.LanA_probability.mgh"
    lana = np.asarray(nib.load(lp).dataobj).reshape(-1)
    assert lana.shape == cortex.shape and np.isfinite(lana).all() and np.max(lana) <= 1 and np.min(lana) >= 0
    lanahit = cortex & (lana >= .10)
    area = tissue_area(w, faces)
    search = {"Broca": mask(FRONTAL), **{n: post & mask((*TEMPORAL, "supramarginal", "inferiorparietal"))
                                          for n in TARGETS[1:]}}
    v, bold, map_rate = bold_on_surface(sid, native, cortex,
                                        [x for sel in versions.values() for x in sel.values()])
    with np.load(DK / "anatomy" / sid / "L/labels.npz", allow_pickle=False) as a, \
         np.load(DK / "bold" / sid / "L.npz", allow_pickle=False) as b:
        rows = b["rows"]
        truth = b["labels"]
        roles = a["frontal_side"][rows]
        assert np.isin(roles, (0,1)).all() and (a["endpoint_distance_mm"][rows] <= 3).all()
        assert np.array_equal(rows, a["source_streamline"][rows]) and np.array_equal(truth, a["label"][rows])
        vertices = a["vertex"][rows]
        ordered = np.take_along_axis(vertices, np.column_stack((roles, 1-roles)), axis=1)
        pair = b["wave_index"]
        wave = b["waveforms"].reshape(-1, 2, 18).mean(axis=2, dtype=np.float64)
    endpoint_delta = wave[:, 0] - wave[:, 1]
    out = run / sid
    out.mkdir(exist_ok=True)
    report, artifact = {}, {}
    for key, regions in versions.items():
        stats = {}
        for name, roi in regions.items():
            role = int(name != "Broca")
            ep = ordered[:, role]
            hits = roi[ep]
            unique = np.unique(ep[hits])
            overlap = roi & lanahit
            local_lana = lanahit & search[name]
            stats[name] = dict(
                roi_area_mm2=float(area[roi].sum()), roi_vertices=int(roi.sum()),
                lana_area_in_roi=divide(area[overlap].sum(), area[roi].sum()),
                candidate_lana_covered=divide(area[roi & local_lana].sum(), area[local_lana].sum()),
                dk_dice=divide(2*area[roi & original[name]].sum(), area[roi].sum()+area[original[name]].sum()),
                af_hits=int(hits.sum()),
                af_unique_native_vertices=len(unique), af_lana_fraction=divide(lanahit[unique].sum(), len(unique)),
                whole_bold=profile_summary(bold[roi[v]]),
                af_bold=endpoint_contrast(pair[:, role], hits, endpoint_delta))
            artifact[f"{key}_{name}"] = roi
        label = regions["Broca"][ordered[:, 0]].astype(np.int8) + 2*regions["pSTG"][ordered[:, 1]]
        if key == "DK":
            assert np.array_equal(label, truth)
        artifact[f"{key}_classes"] = label
        report[key] = dict(roi=stats, counts=np.bincount(label, minlength=4).tolist())
    np.savez_compressed(out / "masks_and_labels.npz", rows=rows, endpoints=ordered,
                        mni=native, lana_probability=lana, **artifact)
    record = dict(subject=sid, rows=len(rows), fs_scanner_error_mm=scanner_error,
                  ci32k_nearest_eligible_rate=map_rate, versions=report,
                  artifact_sha256=digest(out / "masks_and_labels.npz"))
    save(out / "summary.json", record)
    return record


def main(run):
    ids = read(PILOT / "protocol.json")["subjects"]
    assert len(ids) == len(set(ids)) == 5
    aff, maps, channels = atlas()
    save(run / "protocol.json", dict(subjects=ids, ho_channel_indices=channels, gpus=0,
         ho_file_sha256=digest(HO_NII), thresholds=list(THRESHOLDS),
         main_probability_threshold=25, lana_probability_threshold=.10,
         matching="same native topology and DK 3-mm eligible fibers; HO bilaterally packaged probabilities sampled in left cortex",
         bold="Language AP residual SD, Story−Math event profile, independent of anatomical labels"))
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(subject, run, s, aff, maps) for s in ids]
        records = []
        for job in jobs:
            rec = job.result()
            records.append(rec)
            print("verified", rec["subject"], "rows", rec["rows"], flush=True)
    path = run / "comparison_summary.json"
    save(path, dict(complete=True, subjects=records))
    save(run / "ALL_5_SUBJECTS_COMPLETE.json", dict(complete=True, summary_sha256=digest(path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    run.mkdir(parents=True, exist_ok=True)
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(run)
