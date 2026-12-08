"""Retest frontal AF labels with the original CST geometry and Motor AP inputs."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

import h5py
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np

ROOT = Path("/data01/zixi/ISBI/result")
FRONTAL = ROOT / "chcp_af_frontal200_20261123"
FULL_AF = ROOT / "chcp_af_brainnetome200_all_eligible_20261120"
CST = ROOT / "chcp144_msmt_wm3mm_20261103"
BILATERAL = ROOT / "chcp_cc5_evidence200_20261121"
ARCHIVE = ROOT / "chcp200_evidence_regularization_5fold_20261112" / "code"
TRACT_PY = "/data01/zixi/ISBI/code/tractseg_env/bin/python"
GROUP = "frontal_af_cst_inputs"
WORKERS = 4
BOLD_FRAMES = 288
BOLD_FILE = "motor_ap_gm_smoothed6_hp001.nii.gz"
MASK_FILE = "gm_brainstem_mask.nii.gz"
for folder in (CST, FULL_AF, FRONTAL, BILATERAL):
    sys.path.insert(0, str(folder / "code"))

import adaptive_motor_sampling as adaptive
import process_chcp_motor_fmri as legacy
import cc5_evidence200 as bilateral
from prepare_brainnetome import af, digest, read, save


def configure(run):
    prior_protocol = FRONTAL / "protocol.json"
    prior_proof = FRONTAL / "inputs_verified.json"
    source = FULL_AF / "input_manifest.json"
    prior = read(prior_protocol)
    proof = read(prior_proof)
    native_proof = read(FULL_AF / "ALL_200_BRAINNETOME_VERIFIED.json")
    subjects = prior["subjects"]
    records = read(source)["subjects"]
    assert proof["complete"] and proof["binding"] == digest(prior_protocol)
    assert native_proof["complete"] and native_proof["manifest_sha256"] == digest(source)
    assert len(subjects) == len(set(subjects)) == 200
    assert set(subjects) == set(proof["subjects"]) == set(records)
    assert sorted(s for f in prior["folds"] for s in f["test_subjects"]) == sorted(subjects)
    pinned = [Path(__file__).resolve(), Path(adaptive.__file__), Path(legacy.__file__),
              Path(adaptive.geometry.__file__), CST / "code/add_faiss_neighbors.py",
              FULL_AF / "code/prepare_brainnetome.py", FULL_AF / "code/train_brainnetome.py",
              Path(bilateral.__file__), ARCHIVE / "utils/model.py",
              ARCHIVE / "novel_fusion_batch2_models.py", ARCHIVE / "novel_fusion_models.py"]
    config = dict(subjects=subjects, folds=prior["folds"], labels=prior["labels"],
                  source_hashes={str(p): digest(p) for p in (prior_protocol, prior_proof, source)},
                  code_sha256={str(p): digest(p) for p in pinned}, gpus=0, cpu_workers=WORKERS,
                  geometry="25-point full MNI-RAS curve, frontal-first orientation, absolute xyz divided by 100",
                  endpoints="two absolute positions from first and last geometry point",
                  neighbors="same-subject FAISS HNSW K=20 on retained full AF curves using CST script",
                  sample="previous frontal AF row IDs intersected with dual-endpoint valid Motor AP rows",
                  rest_connectivity_filter=False, batch_size=64, epochs=bilateral.EPOCHS,
                  bold=dict(run="Motor AP", frames=BOLD_FRAMES, spatial_fwhm_mm=6, high_pass_hz=0.01,
                            frontal=adaptive.METHOD, opposite="legacy masked 3x3x3 mean",
                            storage_dtype="float16"))
    path = run / "protocol.json"
    if path.exists():
        assert read(path) == config
    else:
        save(path, config)
    return config, digest(path), proof["subjects"], records


def motor_paths(sid):
    folder = CST / "motor_ap_adaptive" / sid
    return folder / BOLD_FILE, folder / MASK_FILE, af.RAW / sid / "MNINonLinear/aparc+aseg.nii.gz"


def input_signatures(paths):
    result = {}
    for path in paths:
        stat = path.stat()
        result[str(path)] = [stat.st_size, stat.st_mtime_ns]
    return result


def sample_motor(sid, paths, endpoints):
    image, ref = (nib.load(str(path)) for path in paths[:2])
    mask = np.asanyarray(ref.dataobj) > 0
    assert image.shape == (*mask.shape, BOLD_FRAMES) and np.allclose(image.affine, ref.affine)
    data = image.get_fdata(dtype=np.float32)
    voxels, inside = legacy.points_to_voxels(endpoints.reshape(-1, 3), ref)
    inside = inside.reshape(-1, 2)
    signals, valid, _ = legacy.regional_average_at_endpoints(data, mask, voxels.reshape(-1, 2, 3))
    valid &= inside & np.isfinite(signals).all(2) & (signals.std(2) > 1e-8)
    seg_image = resample_from_to(nib.load(str(paths[2])), (mask.shape, ref.affine), order=0)
    seg = np.rint(seg_image.get_fdata()).astype(np.int32)
    gm = (((seg >= 1000) & (seg < 3000)) | np.isin(seg, [3, 42])) & mask
    vox = np.argwhere(gm)
    gm_signals = data[tuple(vox.T)]
    del data
    usable = np.isfinite(gm_signals).all(1) & (gm_signals.std(1) > 1e-8)
    vox, gm_signals = vox[usable], gm_signals[usable]
    world = nib.affines.apply_affine(ref.affine, vox)
    gm_labels = seg[tuple(vox.T)]
    gm_hemi = ((gm_labels >= 2000) | (gm_labels == 42)).astype(np.int8)
    cortical, ok, radii, _, _ = adaptive.sample(
        sid, endpoints[:, 0], np.zeros(len(endpoints), dtype=np.int8), gm_signals, world, gm_hemi)
    signals[:, 0] = cortical
    valid[:, 0] = ok & inside[:, 0]
    keep = valid.all(1)
    bold = signals[keep].astype(np.float16)
    assert np.isfinite(bold).all() and (bold.astype(np.float32).std(2) > 1e-8).all()
    return keep, bold, valid, radii


def neighbors(folder, curves):
    with TemporaryDirectory(dir=folder, prefix="neighbors_") as directory:
        path = Path(directory) / "geometry.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("features", data=curves)
        result = subprocess.run([TRACT_PY, str(CST / "code/add_faiss_neighbors.py"), str(path),
                                 "--k", "20", "--threads", "1"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout)
        audit = read(path.with_name("neighbor_qc.json"))
        with h5py.File(path, "r") as handle:
            index = handle["neighbor_indices"][:]
    assert index.shape == (len(curves), 20)
    return index, audit["mean_recall_at_k"]


def prepare_one(run, sid, binding, prior, source):
    folder = run / "inputs" / sid
    folder.mkdir(parents=True, exist_ok=True)
    target, marker = folder / "features.npz", folder / "complete.json"
    paths = motor_paths(sid)
    signature = input_signatures(paths)
    if marker.exists():
        record = read(marker)
        assert record["binding"] == binding and record["motor_sources"] == signature
        assert record["sha256"] == digest(target)
        return record
    frontal = FRONTAL / "inputs" / sid / "features.npz"
    full = FULL_AF / "subjects" / sid / "features.npz"
    assert prior["sha256"] == digest(frontal) and source["features_sha256"] == digest(full)
    with np.load(frontal, allow_pickle=False) as z:
        track, side, labels, parcel = (z[k] for k in ("tract_index", "endpoint_index", "labels", "parcel"))
        start = z["crop"][z["query"], 0]
    with np.load(full, allow_pickle=False) as z:
        curves = z["geometry"][track]
    flip = side == 1
    assert np.isin(side, [0, 1]).all() and len(np.unique(track)) == len(track)
    curves[flip] = curves[flip, ::-1]
    np.testing.assert_allclose(curves[:, 0], start, atol=1e-5, rtol=0)
    assert np.isfinite(curves).all() and curves.shape == (len(labels), 25, 3)
    assert np.bincount(labels, minlength=2).tolist() == prior["counts"]
    keep, bold, valid, radii = sample_motor(sid, paths, curves[:, [0, -1]])
    assert keep.sum() >= 21, (sid, "fewer than 21 Motor-valid AF curves", int(keep.sum()))
    index, recall = neighbors(folder, curves[keep])
    assert input_signatures(paths) == signature
    temporary = folder / "features.tmp.npz"
    np.savez_compressed(temporary, geometry=curves[keep], neighbors=index, labels=labels[keep],
                        bold=bold, tract_index=track[keep], endpoint_index=side[keep], parcel=parcel[keep])
    temporary.replace(target)
    record = dict(subject=sid, binding=binding, sha256=digest(target), motor_sources=signature,
                  before=prior["counts"], counts=np.bincount(labels[keep], minlength=2).tolist(),
                  endpoint_valid=valid.sum(0).tolist(),
                  frontal_radius_counts={str(r): int((radii[keep] == r).sum()) for r in (4, 5, 6)},
                  neighbor_recall_at_20=recall)
    save(marker, record)
    return record


def prepare(run, config, binding, prior, records):
    ids = config["subjects"]
    for sid in ids:
        input_signatures(motor_paths(sid))
    passed, failures = {}, {}
    bilateral.status(run, "preparing", verified=0, failed=0, total=len(ids))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        queued = {pool.submit(prepare_one, run, s, binding, prior[s], records[s]): s for s in ids}
        for future in as_completed(queued):
            sid = queued[future]
            try:
                passed[sid] = future.result()
            except Exception:
                failures[sid] = traceback.format_exc()
                save(run / "preparation_errors.json", failures)
            bilateral.status(run, "preparing", verified=len(passed), failed=len(failures),
                             total=len(ids), last_subject=sid)
    if failures:
        raise RuntimeError(f"Motor AP input preparation failed for {sorted(failures)}")
    counts = np.array([passed[s]["counts"] for s in ids])
    for fold in config["folds"]:
        for key in ("train_subjects", "test_subjects"):
            assert (counts[np.isin(ids, fold[key])].sum(0) > 0).all()
    proof = dict(complete=True, binding=binding, records=passed, counts=counts.sum(0).tolist(),
                 source_counts=np.sum([p["before"] for p in passed.values()], axis=0).tolist(),
                 subjects_by_class=(counts > 0).sum(0).tolist())
    save(run / "inputs_verified.json", proof)
    return proof


class Pool:
    def __init__(self, torch, paths):
        pieces = {k: [] for k in ("geometry", "neighbors", "labels", "bold", "subject")}
        offset = 0
        for subject, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as z:
                length = len(z["labels"])
                xyz = np.ascontiguousarray(z["geometry"].transpose(0, 2, 1) / 100, dtype=np.float32)
                pieces["geometry"].append(xyz)
                pieces["neighbors"].append(z["neighbors"] + offset)
                for key in ("labels", "bold"):
                    pieces[key].append(z[key])
                pieces["subject"].append(np.full(length, subject, dtype=np.int32))
                offset += length
        self.torch = torch
        for key, values in pieces.items():
            setattr(self, key, torch.from_numpy(np.concatenate(values)))
        self.coords = self.geometry[:, :, [0, -1]].transpose(1, 2).reshape(-1, 6)

    def dMRI(self, rows, relative):
        assert not relative
        return self.geometry[rows], self.geometry[self.neighbors[rows].long()]

    def fmri(self, rows, logits, relative, enabled):
        assert not relative
        bold = (self.bold[rows].float() if enabled else
                self.torch.zeros((len(rows), 2, BOLD_FRAMES), dtype=self.torch.float32))
        return logits[rows], self.coords[rows], bold


def preflight(run, binding, prior, records):
    sid = "3001"
    with TemporaryDirectory(dir=run, prefix="preflight_") as directory:
        work = Path(directory)
        report = prepare_one(work, sid, binding, prior[sid], records[sid])
        assert min(report["counts"]) > 0
        trainer, torch = bilateral.torch_modules()
        pool = Pool(torch, [work / "inputs" / sid / "features.npz"])
        rows = np.concatenate([np.flatnonzero(pool.labels.numpy() == c)[:32] for c in (0, 1)])
        assert len(rows) == 64
        torch.manual_seed(42)
        base = trainer.fit(work, work / "dmri", trainer.original.Neighbor3DLogits(2, k=20),
                           lambda batch: pool.dMRI(batch, False), pool.labels, rows,
                           "dmri", 1, 42, binding)
        logits = trainer.inference(base, lambda batch: pool.dMRI(batch, False), torch.arange(len(pool.labels)))
        for arm in ("zero_bold", "motor_evidence"):
            enabled = arm == "motor_evidence"
            get_batch = lambda batch: pool.fmri(batch, logits, False, enabled)
            model = trainer.fit(work, work / arm, bilateral.evidence(trainer, base),
                                get_batch, pool.labels, rows, arm, 1, 42, binding)
            idx = torch.from_numpy(rows)
            curves, nearby = pool.dMRI(idx, False)
            args = get_batch(idx)
            with torch.no_grad():
                torch.testing.assert_close(model.forward_cached(*args).log_softmax(1),
                                           model(curves, nearby, args[1], args[2]), rtol=1e-4, atol=1e-5)
    save(run / "preflight.json", dict(passed=True, counts=report["counts"], before=report["before"],
                                      endpoint_valid=report["endpoint_valid"],
                                      frontal_radius_counts=report["frontal_radius_counts"],
                                      neighbor_recall_at_20=report["neighbor_recall_at_20"], binding=binding,
                                      arm_checks=list(bilateral.EPOCHS), gpu_count=0, bold_shape=[2, BOLD_FRAMES]))


def train(run, config, binding, proof):
    trainer, torch = bilateral.torch_modules()
    ids = config["subjects"]
    paths = [run / "inputs" / sid / "features.npz" for sid in ids]
    for sid, path in zip(ids, paths):
        assert digest(path) == proof["records"][sid]["sha256"]
    pool = Pool(torch, paths)
    assert torch.bincount(pool.labels, minlength=2).tolist() == proof["counts"]
    sid_fold = {sid: fold["fold"] for fold in config["folds"] for sid in fold["test_subjects"]}
    pool.row_fold = np.asarray([sid_fold[sid] for sid in ids])[pool.subject.numpy()]
    pooled = torch.ones(len(pool.labels), dtype=torch.bool)
    binding += "/" + digest(run / "inputs_verified.json")
    folds = []
    for f in config["folds"]:
        folds.append(bilateral.compute_group(run, trainer, pool, GROUP, f["fold"], pooled, False, binding))
        save(run / "comparison_summary.json", dict(complete=False, subjects=len(ids),
                                                   counts=proof["counts"], folds=folds))
    summary = dict(complete=True, subjects=len(ids), counts=proof["counts"], folds=folds,
                   means={arm: trainer.moments([fold["models"][arm] for fold in folds])
                          for arm in bilateral.ARMS},
                   motor_minus_zero=trainer.moments([fold["motor_minus_zero"] for fold in folds]))
    save(run / "comparison_summary.json", summary)
    save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, subjects=len(ids), completed_folds=5,
                                                summary_sha256=digest(run / "comparison_summary.json")))
    bilateral.status(run, "complete", completed_folds=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config, binding, prior, records = configure(run)
        if args.preflight:
            preflight(run, binding, prior, records)
            return
        test = read(run / "preflight.json")
        assert test["passed"] and test["binding"] == binding
        if (run / "ALL_5_FOLDS_COMPLETE.json").exists():
            return
        save(run / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()),
                                      gpus=0, protocol_sha256=binding))
        try:
            proof = prepare(run, config, binding, prior, records)
            train(run, config, binding, proof)
        except Exception:
            bilateral.status(run, "failed", traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
