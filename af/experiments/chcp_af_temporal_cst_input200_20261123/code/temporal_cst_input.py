"""Classify left AF by its single Brainnetome temporal candidate endpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

RESULT = Path("/data01/zixi/ISBI/result")
BROCA_RUN = RESULT / "chcp_af_frontal_cst_input200_20261123"
sys.path.insert(0, str(BROCA_RUN / "code"))
import frontal_cst_input as cst
from frontal_cst_input import bilateral, digest, read, save

import nibabel as nib
import numpy as np

CLASSES = (
    ("A22c_L", "A21c_L", "A37dl_L"),
    ("A22r_L", "A21r_L", "aSTS_L"),
)
GROUP = "temporal_af_cst_inputs"
WORKERS = 4


def configure(run):
    frontal_path = BROCA_RUN / "protocol.json"
    frontal = read(frontal_path)
    source_path = cst.FULL_AF / "input_manifest.json"
    source_protocol = cst.FULL_AF / "preparation_protocol.json"
    native = read(cst.FULL_AF / "ALL_200_BRAINNETOME_VERIFIED.json")
    records = read(source_path)["subjects"]
    tracks = {item["subject"]: item for item in read(source_protocol)["items"]}
    ids = frontal["subjects"]
    assert native["complete"] and native["subjects"] == 200
    assert native["manifest_sha256"] == digest(source_path)
    assert native["preparation_protocol_sha256"] == digest(source_protocol)
    assert len(ids) == len(set(ids)) == 200 and set(ids) == set(records) == set(tracks)
    for filename, expected in frontal["code_sha256"].items():
        assert digest(Path(filename)) == expected, filename
    folds = frontal["folds"]
    assert sorted(sid for fold in folds for sid in fold["test_subjects"]) == sorted(ids)
    for fold in folds:
        assert len(fold["train_subjects"]) == 160 and len(fold["test_subjects"]) == 40
        assert set(fold["train_subjects"]) == set(ids) - set(fold["test_subjects"])
    plan = dict(subjects=ids, folds=folds, labels={str(i): list(names) for i, names in enumerate(CLASSES)},
                sample="exactly one endpoint hits a selected native left temporal parcel; both Motor traces valid",
                opposite_endpoint="anatomically unrestricted outside the selected parcel set",
                geometry="25-point full absolute MNI-RAS curve, labelled temporal endpoint first",
                endpoints=frontal["endpoints"], neighbors=frontal["neighbors"],
                bold={**{k: v for k, v in frontal["bold"].items() if k != "frontal"},
                      "labelled_temporal": cst.adaptive.METHOD},
                source_sha256={str(p): digest(p) for p in (frontal_path, source_path, source_protocol)},
                code_sha256={str(Path(__file__).resolve()): digest(Path(__file__))},
                epochs=frontal["epochs"], batch_size=frontal["batch_size"], workers=WORKERS, gpus=0)
    path = run / "protocol.json"
    if path.exists():
        assert read(path) == plan
    else:
        save(path, plan)
    return plan, digest(path), records, tracks


def temporal_labels(sid, record, track):
    folder = Path(record["native_volume"]).parent
    annot = read(folder / "annotation_audit.json")["lh"]
    if sid == "3001":
        artifact, key = folder / "AF_endpoint_assignment.npz", "brainnetome_native_volume_id"
        assert read(folder / "PILOT_COMPLETE.json")["source_AF_tck_sha256"] == track["track_sha256"]
    else:
        artifact, key = folder / "endpoint_assignments.npz", "native_volume_label"
        assert digest(artifact) == read(folder / "complete.json")["endpoint_sha256"]
    with np.load(artifact, allow_pickle=False) as z:
        raw = z[key]
        native = z["xyz_native"]
        assert np.array_equal(z["source_streamline"], np.arange(track["count"]))
    assert raw.shape == (track["count"], 2) and native.shape == (track["count"], 2, 3)
    volume = nib.load(record["native_volume"])
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(volume.affine), native)).astype(int)
    assert ((ijk >= 0) & (ijk < np.array(volume.shape))).all()
    assert np.array_equal(np.asanyarray(volume.dataobj)[tuple(np.moveaxis(ijk, -1, 0))], raw)
    labels = np.full(raw.shape, -1, dtype=np.int64)
    parcels = np.zeros(raw.shape, dtype=np.int16)
    for label, names in enumerate(CLASSES):
        for name in names:
            info = annot[name]
            hit = np.isin(raw, [1000 + info["lut_id"], 3000 + info["embedded_index"]])
            assert (labels[hit] == -1).all()
            labels[hit] = label
            parcels[hit] = info["lut_id"]
    n_hits = (labels >= 0).sum(1)
    tracks, side = np.nonzero((labels >= 0) & (n_hits[:, None] == 1))
    assert len(tracks) == len(np.unique(tracks))
    return tracks, side, labels[tracks, side], parcels[tracks, side], native[tracks, side], int((n_hits == 2).sum())


def prepare_subject(run, sid, binding, record, track):
    folder = run / "inputs" / sid
    folder.mkdir(parents=True, exist_ok=True)
    target, marker = folder / "features.npz", folder / "complete.json"
    paths = cst.motor_paths(sid)
    signature = cst.input_signatures(paths)
    if marker.exists():
        prior = read(marker)
        assert prior["binding"] == binding and prior["motor_sources"] == signature
        assert prior["sha256"] == digest(target)
        return prior
    index, side, labels, parcels, native, ambiguous = temporal_labels(sid, record, track)
    feature = cst.FULL_AF / "subjects" / sid / "features.npz"
    assert digest(feature) == record["features_sha256"]
    with np.load(feature, allow_pickle=False) as z:
        data = z["geometry"]
    assert data.shape == (track["count"], 25, 3)
    curves = data[index]
    curves[side == 1] = curves[side == 1, ::-1]
    assert np.isfinite(curves).all()
    reference_rows = np.linspace(0, len(labels)-1, min(128, len(labels)), dtype=int)
    mni = cst.af.RAW / sid / "MNINonLinear"
    ref_error = cst.af.validate_direct_warp(sid, native[reference_rows], curves[reference_rows, 0],
                                             mni / "xfms/acpc_dc2standard.nii.gz", mni)
    keep, bold, valid, radii = cst.sample_motor(sid, paths, curves[:, [0, -1]])
    assert keep.sum() >= 21, (sid, "fewer than 21 dual Motor-valid temporal AF curves", int(keep.sum()))
    near, recall = cst.neighbors(folder, curves[keep])
    assert cst.input_signatures(paths) == signature
    tmp = folder / "features.tmp.npz"
    np.savez_compressed(tmp, geometry=curves[keep], neighbors=near, labels=labels[keep], bold=bold,
                        tract_index=index[keep], endpoint_index=side[keep], parcel=parcels[keep])
    tmp.replace(target)
    result = dict(subject=sid, binding=binding, sha256=digest(target), motor_sources=signature,
                  before=np.bincount(labels, minlength=2).tolist(), ambiguous_two_temporal=ambiguous,
                  counts=np.bincount(labels[keep], minlength=2).tolist(), endpoint_valid=valid.sum(0).tolist(),
                  retained_parcels={str(p): int((parcels[keep] == p).sum()) for p in sorted(set(parcels))},
                  temporal_radius_counts={str(r): int((radii[keep] == r).sum()) for r in (4, 5, 6)},
                  neighbor_recall_at_20=recall, fsl_reference_mm=ref_error)
    save(marker, result)
    return result


def preflight(run, binding, records, tracks):
    sid = "3001"
    with TemporaryDirectory(dir=run, prefix="preflight_") as directory:
        scratch = Path(directory)
        report = prepare_subject(scratch, sid, binding, records[sid], tracks[sid])
        trainer, torch = bilateral.torch_modules()
        pool = cst.Pool(torch, [scratch / "inputs" / sid / "features.npz"])
        rows = np.concatenate([np.flatnonzero(pool.labels.numpy() == label)[:32] for label in (0, 1)])
        assert len(rows) == 64 and tuple(pool.bold.shape[1:]) == (2, 288)
        torch.manual_seed(42)
        model = trainer.fit(scratch, scratch / "dmri", trainer.original.Neighbor3DLogits(2, k=20),
                            lambda batch: pool.dMRI(batch, False), pool.labels, rows,
                            "dmri", 1, 42, binding)
        logits = trainer.inference(model, lambda batch: pool.dMRI(batch, False), torch.arange(len(pool.labels)))
        for arm in ("zero_bold", "motor_evidence"):
            get_batch = lambda batch: pool.fmri(batch, logits, False, arm == "motor_evidence")
            fusion = trainer.fit(scratch, scratch / arm, bilateral.evidence(trainer, model),
                                 get_batch, pool.labels, rows, arm, 1, 42, binding)
            check = torch.from_numpy(rows)
            x, n = pool.dMRI(check, False)
            args = get_batch(check)
            with torch.no_grad():
                torch.testing.assert_close(fusion.forward_cached(*args).log_softmax(1),
                                           fusion(x, n, args[1], args[2]), atol=1e-5, rtol=1e-4)
    save(run / "preflight.json", dict(passed=True, binding=binding, subject=sid,
                                     before=report["before"], counts=report["counts"],
                                     neighbor_recall_at_20=report["neighbor_recall_at_20"],
                                     fsl_reference_mm=report["fsl_reference_mm"], arms=list(bilateral.ARMS),
                                     bold_shape=[2, 288], gpus=0))


def prepare(run, plan, binding, records, tracks):
    ids = plan["subjects"]
    ready, errors = {}, {}
    bilateral.status(run, "preparing", total=len(ids), verified=0, failed=0)
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(prepare_subject, run, sid, binding, records[sid], tracks[sid]): sid for sid in ids}
        for future in as_completed(futures):
            sid = futures[future]
            try:
                ready[sid] = future.result()
            except Exception:
                errors[sid] = traceback.format_exc()
                save(run / "preparation_errors.json", errors)
            bilateral.status(run, "preparing", total=len(ids), verified=len(ready), failed=len(errors), last_subject=sid)
    if errors:
        raise RuntimeError(f"Failed temporal AF preparation for {sorted(errors)}")
    counts = np.asarray([ready[sid]["counts"] for sid in ids])
    for fold in plan["folds"]:
        for partition in ("train_subjects", "test_subjects"):
            assert (counts[np.isin(ids, fold[partition])].sum(0) > 0).all()
    proof = dict(complete=True, binding=binding, records=ready, counts=counts.sum(0).tolist(),
                 before=np.sum([p["before"] for p in ready.values()], axis=0).tolist(),
                 subjects_by_class=(counts > 0).sum(0).tolist(),
                 ambiguous_two_temporal=sum(p["ambiguous_two_temporal"] for p in ready.values()))
    save(run / "inputs_verified.json", proof)
    return proof


def train(run, plan, binding, proof):
    trainer, torch = bilateral.torch_modules()
    ids = plan["subjects"]
    paths = [run / "inputs" / sid / "features.npz" for sid in ids]
    for sid, path in zip(ids, paths):
        assert digest(path) == proof["records"][sid]["sha256"]
    pool = cst.Pool(torch, paths)
    assert torch.bincount(pool.labels, minlength=2).tolist() == proof["counts"]
    subject_fold = {sid: fold["fold"] for fold in plan["folds"] for sid in fold["test_subjects"]}
    pool.row_fold = np.asarray([subject_fold[sid] for sid in ids])[pool.subject.numpy()]
    rows = torch.ones(len(pool.labels), dtype=torch.bool)
    binding += "/" + digest(run / "inputs_verified.json")
    summary = dict(complete=False, subjects=len(ids), counts=proof["counts"], labels=plan["labels"], folds=[])
    path = run / "comparison_summary.json"
    for fold in plan["folds"]:
        result = bilateral.compute_group(run, trainer, pool, GROUP, fold["fold"], rows, False, binding)
        summary["folds"].append(result)
        save(path, summary)
    summary.update(complete=True,
                   means={arm: trainer.moments([f["models"][arm] for f in summary["folds"]]) for arm in bilateral.ARMS},
                   motor_minus_zero=trainer.moments([f["motor_minus_zero"] for f in summary["folds"]]))
    save(path, summary)
    save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, subjects=len(ids), completed_folds=5,
                                                summary_sha256=digest(path)))
    bilateral.status(run, "complete", completed_folds=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, binding, records, tracks = configure(run)
        if args.preflight:
            preflight(run, binding, records, tracks)
            return
        test = read(run / "preflight.json")
        assert test["passed"] and test["binding"] == binding
        if (run / "ALL_5_FOLDS_COMPLETE.json").exists():
            return
        save(run / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()), gpus=0, protocol_sha256=binding))
        try:
            proof = prepare(run, plan, binding, records, tracks)
            train(run, plan, binding, proof)
        except Exception:
            bilateral.status(run, "failed", traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
