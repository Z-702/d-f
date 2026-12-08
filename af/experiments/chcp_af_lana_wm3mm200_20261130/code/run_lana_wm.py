"""Prepare left AF LanA labels with CST-style FreeSurfer white matter extension."""

import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree


ROOT = Path("/data01/zixi/ISBI/result")
SOURCE = ROOT / "chcp_af_dk200_tractcloud_evidence20plus30_20261129"
ATLAS_RUN = ROOT / "chcp_af_lana_fsaverage5_20261130"
ATLAS = ATLAS_RUN / "atlas/LH_LanA_n804.nii.gz"
ATLAS_SHA = "bf06250e881aff71249fb10d5c0b07928956d18264d7a5de9d849ef1b2f2563b"
sys.path[:0] = [str(SOURCE / "code"), str(ATLAS_RUN / "code"),
                str(ROOT / "chcp_af_broca_volume20_20261126/code"),
                str(ROOT / "chcp_af_anatomical_roi_pilot5_20261129/code")]
import run_dk_fusion as fusion
import compare_lana
import compare_volume as cst_volume
from map_rois import FRONTAL

RAW, FS = compare_lana.RAW, compare_lana.FREESURFER
PILOT = compare_lana.SUBJECTS
read, save, digest, status = fusion.read, fusion.save, fusion.digest, fusion.status
WM_WORKERS, TRAIN_WORKERS = 3, 2
TRAIN_EPOCHS = {"dmri": 20, "evidence": 30}
LABELS = ("neither", "frontal_only", "posterior_only", "both")
ANNOT = "LanA_AF"
EXTRA_NAMES = (b"LanA_frontal", b"LanA_posterior")
THRESHOLD = .10


@lru_cache(maxsize=1)
def cpu_trainer():
    return fusion.source.language.bilateral.torch_modules()


def configure(run):
    dk = fusion.UPSTREAM
    originals = {name: path for name, path in (
        ("protocol", SOURCE / "protocol.json"),
        ("anatomy", dk / "ANATOMY_200_COMPLETE.json"),
        ("bold", dk / "BOLD_200_COMPLETE.json"),
        ("geometry", SOURCE / "GEOMETRY_L_200_COMPLETE.json"))}
    s = {k: read(v) for k, v in originals.items()}
    plan = s["protocol"]
    ids = plan["subjects"]
    assert len(ids) == len(set(ids)) == 200
    assert all(s[k]["complete"] for k in ("anatomy", "bold", "geometry"))
    assert set(ids) == set(s["anatomy"]["records"]) == set(s["bold"]["records"]) == set(s["geometry"]["subjects"])
    assert sorted(sid for f in plan["folds"] for sid in f["test_subjects"]) == sorted(ids)
    for fold in plan["folds"]:
        assert len(fold["train_subjects"]) == 160 and len(fold["test_subjects"]) == 40
        assert set(fold["train_subjects"]).isdisjoint(fold["test_subjects"])
    assert digest(ATLAS) == ATLAS_SHA == read(ATLAS_RUN / "summary.json")["surface_sha256"]
    hashes = [Path(__file__), Path(fusion.__file__), Path(cst_volume.__file__),
              Path(compare_lana.__file__), *originals.values(), ATLAS]
    settings = dict(subjects=ids, folds=plan["folds"], classes=list(LABELS), side="L", gpus=0,
        atlas_threshold=THRESHOLD, secondary_pilot_threshold=.20, wm_max_mm=3,
        prep_workers=WM_WORKERS, train_workers=TRAIN_WORKERS, epochs=TRAIN_EPOCHS,
        frontal_compartment=list(FRONTAL),
        posterior_compartment="DK superior/middle temporal posterior to the fifth percentile "
                              "of the ipsilateral transverse temporal scanner-RAS Y coordinate",
        structural_labels="Existing verified AF streamlines; individual LanA probabilities "
                          "remapped from fsaverage via sphere.reg; no participant BOLD used for labels",
        training_rows="Same left AF source rows/order/oriented neighbors and QC-passed Language AP "
                      "signals as the existing DK control; query cortical or WM label in dMRI space",
        atlas_source="Lipkin et al. 804-person left fsaverage surface distribution, SHA checked",
        hashes={str(p): digest(p) for p in hashes})
    path = run / "protocol.json"
    if path.is_file():
        assert read(path) == settings
    else:
        save(path, settings)
    return settings, s["anatomy"]["records"], s["bold"]["records"], s["geometry"]["subjects"], digest(path)


def sample_volume(image, values, xyz):
    ik = np.floor(nib.affines.apply_affine(np.linalg.inv(image.affine), xyz) + .5).astype(int)
    inside = ((ik >= 0) & (ik < image.shape[:3])).all(-1)
    result = np.zeros(inside.shape, dtype=np.int32)
    result[inside] = values[tuple(ik[inside].T)]
    return result, inside


def annotation(subject, raw, probability, front, post, threshold):
    name = f"{ANNOT}{round(100*threshold)}"
    lh = rh = None
    for h in ("lh", "rh"):
        labels, colors, names = nib.freesurfer.read_annot(str(raw / "label" / f"{h}.aparc.annot"))
        new = np.array([[1, 2, 3, 0, 0], [4, 5, 6, 0, 0]])
        assert not any((colors[:, :3] == a).all(1).any() for a in new[:, :3])
        names += list(EXTRA_NAMES)
        ids = np.arange(len(names)-2, len(names))
        colors = np.vstack((colors, new))
        if h == "lh":
            assert len(labels) == len(probability)
            for i, mask in zip(ids, (front, post)):
                labels[mask & (probability >= threshold)] = i
        target = subject / "label" / f"{h}.{name}.annot"
        nib.freesurfer.write_annot(str(target), labels, colors, names)
        check, table, names_saved = nib.freesurfer.read_annot(str(target))
        assert np.array_equal(check, labels) and names_saved == names
        if h == "lh":
            lh = (labels, table, names)
        else:
            rh = (table, names)
    labels, colors, names = lh
    assert np.array_equal(colors, rh[0]) and names == rh[1]
    lut = subject / f"aparc.{name}.ctab"
    lut.write_text("".join(f"{i} {n.decode()} {' '.join(str(v) for v in colors[i,:4])}\n"
                           for i, n in enumerate(names)))
    return name, lut, ids, labels


def target_codes(image, cortex_ids, wm_ids):
    data = np.asanyarray(image.dataobj)
    compact = np.zeros(data.shape, dtype=np.uint8)
    for i, (cx, wm) in enumerate(zip(cortex_ids, wm_ids), 1):
        compact[data == cx] = i
        compact[data == wm] = i + 2
    return compact


def make_volumes(out, scratch, sid, subject, name, lut, ids, surface_distance):
    execute = cst_volume.execute
    log = out / "freesurfer.log"
    cortex, wm, mapped = [scratch / s for s in ("cortex.mgz", "wm.mgz", "dwi.nii.gz")]
    ref = RAW / sid / "T1w/Diffusion/nodif_brain_mask.nii.gz"
    execute(["mri_aparc2aseg", "--s", sid, "--annot", name, "--annot-table", lut, "--o", cortex],
            log, subject.parent)
    cmd = ["mri_surf2volseg", "--i", cortex, "--o", wm, "--label-wm", "--wmparc-dmax", 3, "--threads", 4]
    for h, offset in (("lh", 3000), ("rh", 4000)):
        cmd += [f"--{h}-annot", subject / "label" / f"{h}.{name}.annot", offset,
                f"--{h}-cortex-mask", subject / "label" / f"{h}.cortex.label",
                f"--{h}-white", subject / "surf" / f"{h}.white",
                f"--{h}-pial", subject / "surf" / f"{h}.pial"]
    execute(cmd, log, subject.parent)
    execute(["mri_vol2vol", "--mov", wm, "--targ", ref, "--regheader", "--nearest", "--precision",
             "int", "--reg-final", out / f"{name}.register.dat", "--o", mapped], log, subject.parent)
    c, w, m, r = [nib.load(p) for p in (cortex, wm, mapped, ref)]
    original, after, final = [np.asanyarray(img.dataobj) for img in (c, w, m)]
    assert c.shape == w.shape and np.allclose(c.affine, w.affine)
    assert r.shape == m.shape and np.allclose(r.affine, m.affine)
    modified = after != original
    assert not (modified & ~np.isin(original, [2, 41, 77])).any()
    coords = np.moveaxis(np.indices(m.shape), 0, -1)
    expected, _ = sample_volume(w, after, nib.affines.apply_affine(m.affine, coords))
    assert np.array_equal(expected, final), sid
    cx_ids, wm_ids = 1000 + ids, 3000 + ids
    native = target_codes(w, cx_ids, wm_ids)
    diffusion = target_codes(m, cx_ids, wm_ids)
    assert np.isin(original[np.isin(after, wm_ids)], [2, 77]).all(), sid
    wm_ijk = np.argwhere(native >= 3)
    distance = surface_distance.query(nib.affines.apply_affine(w.header.get_vox2ras_tkr(), wm_ijk))[0]
    assert len(distance) and float(distance.max()) <= 3.001
    files = {"native": out / f"{name}_wm3mm_native.nii.gz",
             "dmri": out / f"{name}_wm3mm_dwi.nii.gz"}
    nib.save(nib.Nifti1Image(native, w.affine), files["native"])
    output = nib.Nifti1Image(diffusion, m.affine)
    nib.save(output, files["dmri"])
    return output, diffusion, dict(native_voxel_counts=np.bincount(native.ravel(), minlength=5)[1:].tolist(),
        dmri_voxel_counts=np.bincount(diffusion.ravel(), minlength=5)[1:].tolist(),
        max_wm_surface_mm=float(distance.max()), voxel_verification_mismatches=0,
        hashes={str(p): digest(p) for p in files.values()})


def save_vtk(path, record, chosen, classes):
    track = Path(record["track"])
    assert digest(track) == record["track_sha256"]
    wanted = dict(zip(chosen, classes))
    fibers = [(i, line, wanted[i]) for i, line in enumerate(
        nib.streamlines.load(str(track), lazy_load=True).streamlines) if i in wanted]
    assert len(fibers) == len(wanted)
    with path.open("w") as f:
        f.write("# vtk DataFile Version 3.0\nLanA left AF native scanner RAS mm\nASCII\nDATASET POLYDATA\n")
        total = sum(len(x[1]) for x in fibers)
        f.write(f"POINTS {total} float\n")
        for _, line, _ in fibers:
            np.savetxt(f, line, fmt="%.5f")
        f.write(f"LINES {len(fibers)} {total + len(fibers)}\n")
        start = 0
        for _, line, _ in fibers:
            end = start + len(line)
            f.write(f"{len(line)} " + " ".join(map(str, range(start, end))) + "\n")
            start = end
        f.write(f"CELL_DATA {len(fibers)}\nSCALARS LanA_AF_class int 1\nLOOKUP_TABLE default\n")
        f.writelines(f"{label}\n" for _, _, label in fibers)
        f.write("SCALARS source_streamline int 1\nLOOKUP_TABLE default\n")
        f.writelines(f"{idx}\n" for idx, _, _ in fibers)


def prepare(run, sid, anatomy, bold, binding):
    folder = run / "subjects" / sid
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "complete.json"
    if marker.exists():
        record = read(marker)
        assert record["binding"] == binding and record["labels_sha256"] == digest(folder / "labels.npz")
        return record
    raw = RAW / sid / "T1w" / sid
    a = fusion.UPSTREAM / "anatomy" / sid / "L/labels.npz"
    b = fusion.UPSTREAM / "bold" / sid / "L.npz"
    assert digest(a) == anatomy["sha256"] == bold["anatomy_sha256"]["L"]
    assert digest(b) == bold["sides"]["L"]["sha256"]
    with np.load(a, allow_pickle=False) as z:
        src, xyz, vertices, orientation, old, distances = [z[k] for k in
            ("source_streamline", "endpoint_xyz", "vertex", "frontal_side", "label", "endpoint_distance_mm")]
    with np.load(b, allow_pickle=False) as z:
        model_rows = z["rows"]
        assert np.array_equal(old[model_rows], z["labels"])
    assert np.array_equal(src, np.arange(len(old))) and np.all(np.diff(model_rows) > 0)
    candidates = np.flatnonzero(old >= 0)
    assert np.isin(model_rows, candidates).all() and (distances[candidates] <= 3).all()
    o = orientation[candidates]
    assert np.isin(o, (0, 1)).all()
    oriented = np.column_stack((o, 1-o))
    ep = xyz[candidates[:, None], oriented]
    vert = vertices[candidates[:, None], oriented]
    tkr, faces = nib.freesurfer.read_geometry(str(raw / "surf/lh.white"))
    white = nib.load(RAW / sid / "T1w/Native" / f"{sid}.L.white.native.surf.gii")
    scanner = white.agg_data("pointset")
    orig = nib.load(raw / "mri/orig.mgz")
    world = nib.affines.apply_affine(orig.affine @ np.linalg.inv(orig.header.get_vox2ras_tkr()), tkr)
    maxerr = np.linalg.norm(world-scanner, axis=1).max()
    assert maxerr < .001 and np.array_equal(faces, white.agg_data("triangle"))
    _, sphere_faces = nib.freesurfer.read_geometry(str(raw / "surf/lh.sphere.reg"))
    assert np.array_equal(np.sort(faces, axis=1), np.sort(sphere_faces, axis=1))
    assert np.allclose(np.linalg.norm(scanner[vert] - ep, axis=2),
                       distances[candidates[:, None], oriented], atol=1e-4)
    dk, _, names = nib.freesurfer.read_annot(str(raw / "label/lh.aparc.annot"))
    cortex = np.zeros(len(dk), dtype=bool)
    cortex[nib.freesurfer.read_label(str(raw / "label/lh.cortex.label"))] = True
    front = cortex & np.isin(dk, [names.index(n.encode()) for n in FRONTAL])
    trans = cortex & (dk == names.index(b"transversetemporal"))
    temporal_y = float(np.quantile(scanner[trans, 1], .05))
    post = (cortex & (scanner[:, 1] <= temporal_y)
            & np.isin(dk, [names.index(n) for n in (b"superiortemporal", b"middletemporal")]))
    assert front.any() and post.any() and not (front & post).any()
    pial, _ = nib.freesurfer.read_geometry(str(raw / "surf/lh.pial"))
    surface_distance = cKDTree(np.concatenate((tkr, pial)))
    summaries, artifacts = {}, {}
    with TemporaryDirectory(dir=folder, prefix="work_") as td:
        scratch = Path(td)
        subject = scratch / sid
        (subject / "label").mkdir(parents=True)
        (scratch / "fsaverage").symlink_to(FS / "subjects/fsaverage")
        for x in ("mri", "surf"):
            (subject / x).symlink_to(raw / x)
        for h in ("lh", "rh"):
            p = Path("label") / f"{h}.cortex.label"
            (subject / p).symlink_to(raw / p)
        source = scratch / "lh.fsaverage.mgh"
        data = nib.load(ATLAS).get_fdata(dtype=np.float32).reshape(-1, 1, 1)
        assert data.shape[0] == 163842
        nib.save(nib.MGHImage(data, np.eye(4)), source)
        probability = compare_lana.align(source, scratch, sid, scratch)
        assert probability.shape == dk.shape and np.isfinite(probability).all()
        assert 0 <= probability.min() < probability.max() <= 1
        nib.save(nib.MGHImage(probability.reshape(-1, 1, 1), np.eye(4)),
                 folder / "lh.LanA_probability.mgh")
        for t in ((THRESHOLD, .20) if sid in PILOT else (THRESHOLD,)):
            name, lut, ids, labels = annotation(subject, raw, probability, front, post, t)
            for p in (subject / "label" / f"lh.{name}.annot", lut):
                (folder / p.name).write_bytes(p.read_bytes())
            image, volume, qc = make_volumes(folder, scratch, sid, subject, name, lut, ids, surface_distance)
            hits, inside = sample_volume(image, volume, ep)
            assert inside.all(), sid
            pair_masks = {
                "surface": (labels[vert[:, 0]] == ids[0], labels[vert[:, 1]] == ids[1]),
                "cortex_only": (hits[:, 0] == 1, hits[:, 1] == 2),
                "wm3mm": (np.isin(hits[:, 0], (1, 3)), np.isin(hits[:, 1], (2, 4)))}
            key = str(t)
            summaries[key] = {"qc": qc, "vertex_counts": [int((labels == i).sum()) for i in ids]}
            artifacts[key] = {}
            for kind, (fr, po) in pair_masks.items():
                y = fr.astype(np.int8) + 2 * po.astype(np.int8)
                summaries[key][kind] = np.bincount(y, minlength=4).tolist()
                artifacts[key][kind] = y
            assert np.all((artifacts[key]["cortex_only"] & artifacts[key]["wm3mm"])
                          == artifacts[key]["cortex_only"])
    primary = artifacts[str(THRESHOLD)]["wm3mm"]
    labels = primary[np.searchsorted(candidates, model_rows)]
    tmp = folder / "labels.tmp.npz"
    extra = {f"{kind}_{round(float(t)*100)}": values for t, arms in artifacts.items()
             for kind, values in arms.items()}
    np.savez_compressed(tmp, rows=model_rows, labels=labels, anatomical_rows=candidates,
                        lanA_endpoint_prob=probability[vert], **extra)
    tmp.replace(folder / "labels.npz")
    if sid in PILOT:
        save_vtk(folder / "AF_left_LanA10_wm3mm.vtk", anatomy, candidates, primary)
    record = dict(subject=sid, binding=binding, counts=np.bincount(labels, minlength=4).tolist(),
                  anatomy_dk=np.bincount(old[candidates], minlength=4).tolist(),
                  area_counts=summaries, scanner_error_mm=float(maxerr), temporal_y=temporal_y,
                  labels_sha256=digest(folder / "labels.npz"))
    save(marker, record)
    return record


def train_fold(run, plan, records, geo, fold, binding):
    n = fold["fold"]
    d = run / "models/L" / f"fold_{n}"
    d.mkdir(parents=True, exist_ok=True)
    marker = d / "metrics.json"
    pred = d / "held_out.npz"
    if marker.is_file():
        record = read(marker)
        assert record["prediction_sha256"] == digest(pred) and record["binding"] == binding + f"/L/{n}"
        return record
    trainer, torch = cpu_trainer()
    p = fusion.Pool(torch, SOURCE, plan["subjects"], "L", geo)
    offset = 0
    for i, sid in enumerate(plan["subjects"]):
        f = run / "subjects" / sid / "labels.npz"
        assert digest(f) == records[sid]["labels_sha256"]
        with np.load(f, allow_pickle=False) as a:
            j = offset + len(a["rows"])
            assert np.array_equal(p.rows[offset:j].numpy(), a["rows"])
            assert np.all(p.subject[offset:j].numpy() == i)
            p.y[offset:j] = torch.from_numpy(a["labels"].astype(np.int64))
        offset = j
    assert offset == len(p.y)
    return fusion.compare(run, trainer, p, plan, fold, "L", binding)


def main(run):
    run.mkdir(exist_ok=True, parents=True)
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status(run, "auditing")
            plan, an, bold, geo, binding = configure(run)
            assert fusion.EPOCHS == TRAIN_EPOCHS
            ids = plan["subjects"]
            records = {}
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=WM_WORKERS, mp_context=ctx) as pool:
                status(run, "mapping_five_subject_preflight", processed=0, total=5)
                jobs = [pool.submit(prepare, run, s, an[s]["L"], bold[s], binding) for s in PILOT]
                for job in as_completed(jobs):
                    rec = job.result()
                    records[rec["subject"]] = rec
                    status(run, "mapping_five_subject_preflight", processed=len(records), total=5)
                save(run / "PILOT_5_COMPLETE.json", dict(complete=True, records=records))
                rest = [s for s in ids if s not in records]
                status(run, "mapping_200", processed=len(records), total=200)
                jobs = [pool.submit(prepare, run, s, an[s]["L"], bold[s], binding) for s in rest]
                for job in as_completed(jobs):
                    rec = job.result()
                    records[rec["subject"]] = rec
                    status(run, "mapping_200", processed=len(records), total=200)
            assert set(records) == set(ids)
            for fold in plan["folds"]:
                for role in ("train_subjects", "test_subjects"):
                    assert min(np.sum([records[s]["counts"] for s in fold[role]], axis=0)) > 0
            total = np.sum([r["counts"] for r in records.values()], axis=0).tolist()
            save(run / "INPUTS_200_VERIFIED.json", dict(complete=True, binding=binding,
                counts=total, subject_count=200, records=records))
            status(run, "training", complete_folds=0, input_counts=total)
            results = []
            with ProcessPoolExecutor(max_workers=TRAIN_WORKERS, mp_context=ctx) as pool:
                jobs = [pool.submit(train_fold, run, plan, records, geo, f, binding) for f in plan["folds"]]
                for job in as_completed(jobs):
                    results.append(job.result())
                    results.sort(key=lambda r: r["fold"])
                    fusion.summarize(run, {"L": results}, plan)
            held_subjects = []
            for f in results:
                pred = run / "models/L" / f"fold_{f['fold']}" / "held_out.npz"
                assert digest(pred) == f["prediction_sha256"]
                with np.load(pred, allow_pickle=False) as v:
                    held_subjects.extend(np.unique(v["subject"]).tolist())
            assert sorted(held_subjects) == list(range(200))
            fusion.summarize(run, {"L": results}, plan, complete=True)
            status(run, "complete", complete_folds=5)
        except Exception:
            status(run, "failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
