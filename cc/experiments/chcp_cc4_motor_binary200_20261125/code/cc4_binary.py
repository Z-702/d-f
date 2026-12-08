"""Train matched dMRI and Motor Evidence models on strictly labelled CC4 fibers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import nibabel as nib
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path("/data01/zixi/ISBI/result")
SOURCE = ROOT / "chcp_cc_fourclass200_20261122"
NATIVE = ROOT / "chcp_af_brainnetome200_all_eligible_20261120"
sys.path.insert(0, str(SOURCE / "code"))

import fourclass as cc

previous = cc.previous
read, save, digest = cc.read, cc.save, cc.digest
EPOCHS = {"dmri": 30, "motor_evidence": 20}
COUNTS = [24564, 13489]
LABELS = ["A4ul_L__A4ul_R", "A4ll_L__A4ll_R"]
PREP_WORKERS = 4


def protocol(run):
    source_protocol = SOURCE / "protocol.json"
    source_manifest = SOURCE / "inputs_verified.json"
    source_summary = SOURCE / "comparison_summary.json"
    native_manifest = NATIVE / "input_manifest.json"
    source = read(source_protocol)
    marker = read(SOURCE / "ALL_FOURCLASS_COMPLETE.json")
    proof = read(source_manifest)
    native_proof = read(NATIVE / "ALL_200_BRAINNETOME_VERIFIED.json")
    assert marker["complete"] and marker["summary_sha256"] == digest(source_summary)
    assert proof["complete"] and proof["binding"] == digest(source_protocol)
    assert native_proof["complete"] and native_proof["manifest_sha256"] == digest(native_manifest)
    ids, folds = source["subjects"], source["folds"]
    assert len(ids) == len(set(ids)) == 200 and set(ids) == set(proof["subjects"])
    assert sorted(s for f in folds for s in f["test"]) == sorted(ids)
    assert len(folds) == 5
    for f in folds:
        assert len(f["train"]) == 160 and len(f["test"]) == 40
        assert set(f["train"]) == set(ids) - set(f["test"])
    archive = ROOT / "chcp200_evidence_regularization_5fold_20261112" / "code"
    files = [Path(__file__), Path(cc.__file__), Path(previous.__file__),
             NATIVE / "code/prepare_brainnetome.py", NATIVE / "code/train_brainnetome.py",
             archive / "utils/model.py", archive / "novel_fusion_models.py",
             archive / "novel_fusion_batch2_models.py", source_protocol, source_manifest,
             source_summary, native_manifest]
    plan = dict(subjects=ids, folds=folds, classes=LABELS, expected_counts=COUNTS,
                expected_subjects_with_both=185,
                selection="CC4 only; bilateral same A4 parcel in native volume and at actual BOLD vertices",
                geometry="absolute MNI-RAS, left-to-right, 25 points, divided by 100",
                neighbors="20 distinct nearest geometries from the same subject's CC4 tracking pool",
                bold=dict(source="original Motor AP profiles", conditions=list(cc.ACTS),
                          shape_per_fiber=[2, 72]),
                epochs=EPOCHS, batch_size=64, cpu_threads=4, gpus=0,
                fixed_final=True, primary_metric="balanced_accuracy",
                signatures={str(f.resolve()): digest(f) for f in files})
    path = run / "protocol.json"
    if path.exists():
        assert read(path) == plan
    else:
        save(path, plan)
    return plan, digest(path), proof["subjects"], read(native_manifest)["subjects"]


def prepare_one(run, sid, binding, record, native):
    folder = run / "inputs" / sid
    folder.mkdir(parents=True, exist_ok=True)
    cache, marker = folder / "features.npz", folder / "complete.json"
    if marker.exists():
        result = read(marker)
        assert result["binding"] == binding and result["sha256"] == digest(cache)
        return result

    parent = previous.PILOT if record["reused_CC4"] else SOURCE / "tracking"
    tracking = parent / "subjects" / sid
    cc4_path, track = cc.verify_tracks(tracking, "CC_4")
    assert track["sha256"] == record["track_sha256"]["CC_4"]
    cc4, raw_proof = cc.source_bundle(tracking, "CC_4")
    assert raw_proof["subject"] == sid
    broad = cc4["label"] < 2
    assert np.bincount(cc4["label"], minlength=4).tolist() == record["per_bundle"]["CC_4"]
    assert len(np.unique(cc4["track"])) == len(cc4["track"])
    strict = broad.copy()
    annotations = Path(native["native_volume"]).parent / "freesurfer_subjects" / sid / "label"
    annotation_hashes = {}
    for hemi in ("L", "R"):
        path = annotations / (hemi.lower() + "h.BN_Atlas.annot")
        atlas, _, names = nib.freesurfer.read_annot(str(path))
        classes = np.array([names.index((area + "_" + hemi).encode()) for area in ("A4ul", "A4ll")])
        strict[broad] &= atlas[cc4[hemi + "_vertex"][broad]] == classes[cc4["label"][broad]]
        annotation_hashes[hemi] = digest(path)

    old = SOURCE / "inputs" / sid / "features.npz"
    assert digest(old) == record["sha256"]
    with np.load(old, allow_pickle=False) as z:
        source = z["bundle_source"] == 0
        assert np.array_equal(z["tracked_index"][source], cc4["track"])
        assert np.array_equal(z["labels"][source], cc4["label"])
        rows = np.flatnonzero(source)[strict]
        geometry = z["geometry"][:track["count"]].copy()
        arrays = {}
        for side in ("left", "right"):
            used, remap = np.unique(z[side + "_index"][rows], return_inverse=True)
            profiles = z[side + "_bold"][used]
            assert profiles.shape == (len(used), 72) and np.isfinite(profiles).all()
            arrays[side + "_index"] = remap.astype(np.int32)
            arrays[side + "_bold"] = profiles
    assert geometry.shape == (track["count"], 25, 3) and np.isfinite(geometry).all()
    seeds, sides = cc4["track"][strict], cc4["side"][strict].astype(np.int32)
    y = cc4["label"][strict]
    query, neighbors = cc.oriented_neighbor_indices(geometry, seeds, sides)
    assert query.shape == (len(y),) and neighbors.shape == (len(y), 20)
    side_points = np.stack((geometry[seeds, sides * 24], geometry[seeds, (1 - sides) * 24]), axis=1)
    np.testing.assert_allclose(side_points, cc4["ends"][strict], atol=1e-4, rtol=0)

    tmp = folder / "features.tmp.npz"
    np.savez_compressed(tmp, geometry=geometry, query=query.astype(np.int32),
                        neighbors=neighbors, labels=y, lower_limb=y == 1,
                        tracked_index=seeds, **arrays)
    tmp.replace(cache)
    result = dict(subject=sid, binding=binding, counts=np.bincount(y, minlength=2).tolist(),
                  broad_counts=np.bincount(cc4["label"][broad], minlength=2).tolist(),
                  track_path=str(cc4_path), track_sha256=track["sha256"],
                  source_features_sha256=record["sha256"], annotation_sha256=annotation_hashes,
                  sha256=digest(cache))
    save(marker, result)
    return result


def train_fold(run, data, trainer, train, test, folder, binding, fold, epochs):
    torch = trainer.torch
    seed = 42 + fold
    relative = False
    def geometry(rows):
        return data.dMRI(rows, relative)

    torch.manual_seed(seed)
    net = trainer.fit(run, folder / "dmri", trainer.original.Neighbor3DLogits(2, k=20),
                      geometry, data.labels, train, "dmri", epochs["dmri"], seed, binding + "/dmri")
    all_rows = torch.cat((train, test))
    logits = torch.zeros((len(data.labels), 2))
    logits[all_rows] = trainer.inference(net, geometry, all_rows)

    def auxiliary(rows):
        return data.fmri(rows, logits, relative, True)

    torch.manual_seed(seed)
    evidence = previous.evidence(trainer, net).eval()
    with torch.inference_mode():
        batch = test[:min(8, len(test))]
        inputs = auxiliary(batch)
        assert inputs[-1].shape == (len(batch), 2, 72)
        torch.testing.assert_close(evidence.forward_cached(*inputs), logits[batch], atol=0, rtol=0)
        # Check the cached path against the original bilateral forward with a nonzero correction.
        last_bias = evidence.evidence_head[-1].bias
        last_bias.copy_(torch.tensor([.3, -.15]))
        adjusted = evidence.forward_cached(*inputs)
        torch.testing.assert_close(adjusted.log_softmax(1), evidence(*geometry(batch), *inputs[1:]),
                                   atol=1e-6, rtol=1e-6)
        assert (adjusted - logits[batch]).abs().max() > 0 and not evidence.frozen.training
        last_bias.zero_()
    evidence = trainer.fit(run, folder / "motor_evidence", evidence, auxiliary, data.labels,
                           train, "motor_evidence", epochs["motor_evidence"], seed,
                           binding + "/motor_evidence")
    return dict(dmri=logits[test].softmax(1)[:, 1].numpy(),
                motor_evidence=trainer.inference(evidence.forward_cached, auxiliary, test).softmax(1)[:, 1].numpy())


def report_fold(run, trainer, data, fold, binding, ids):
    torch = trainer.torch
    folder = run / f"fold_{fold['fold']}"
    train, test = (torch.from_numpy(np.flatnonzero(np.isin(data.subject.numpy(),
                       [ids.index(s) for s in fold[k]]))) for k in ("train", "test"))
    assert len(train) + len(test) == len(data.labels)
    assert set(data.subject[train].tolist()).isdisjoint(data.subject[test].tolist())
    assert len(torch.unique(data.labels[train])) == len(torch.unique(data.labels[test])) == 2
    binding = binding + f"/fold_{fold['fold']}"
    cc.status(run, "training_fold", fold=fold["fold"], train_rows=len(train), test_rows=len(test))
    probabilities = train_fold(run, data, trainer, train, test, folder, binding, fold["fold"], EPOCHS)
    y, groups = data.labels[test].numpy(), data.subject[test].numpy()
    metrics = {}
    for arm, prob in probabilities.items():
        score = trainer.original.metric_record(y, prob, groups)
        confusion = confusion_matrix(y, prob >= .5, labels=(0, 1))
        metrics[arm] = dict(**score, confusion=confusion.tolist(),
                            class_recall=(confusion.diagonal() / confusion.sum(1)).tolist())
    temp = folder / "held_out_predictions.tmp.npz"
    np.savez_compressed(temp, rows=test.numpy(), label=y, subject=groups, **probabilities)
    temp.replace(folder / "held_out_predictions.npz")
    result = dict(fold=fold["fold"], models=metrics,
                  delta={m: metrics["motor_evidence"][m] - metrics["dmri"][m] for m in trainer.METRICS})
    save(folder / "metrics.json", result)
    return result


def subject_bootstrap(run):
    differences = []
    for fold in range(1, 6):
        with np.load(run / f"fold_{fold}" / "held_out_predictions.npz", allow_pickle=False) as z:
            y, ids, base, evidence = (z[k] for k in ("label", "subject", "dmri", "motor_evidence"))
        for sid in np.unique(ids):
            rows = ids == sid
            if np.unique(y[rows]).size == 2:
                change = (evidence[rows] >= .5).astype(int) - (base[rows] >= .5).astype(int)
                change[y[rows] == 0] *= -1
                differences.append(np.mean([change[y[rows] == c].mean() for c in (0, 1)]))
    values = np.asarray(differences)
    assert len(values) == 185
    indices = np.random.default_rng(42).integers(0, len(values), size=(5000, len(values)))
    return dict(subjects=len(values), mean_delta_ba=float(values.mean()),
                ci95=np.quantile(values[indices].mean(1), [.025, .975]).tolist())


def execute(run, plan, binding, source, native):
    ids = plan["subjects"]
    prepare_one(run, "3001", binding, source["3001"], native["3001"])
    trainer, torch = previous.torch_modules()
    assert trainer.BATCH == plan["batch_size"]
    example = cc.Pool(torch, [run / "inputs/3001/features.npz"])
    rows = [torch.where(example.labels == c)[0][:24] for c in (0, 1)]
    assert all(len(x) == 24 for x in rows)
    with TemporaryDirectory(prefix="cc4_preflight_", dir=run) as scratch:
        temp = Path(scratch)
        predictions = train_fold(temp, example, trainer, torch.cat([x[:16] for x in rows]),
                                 torch.cat([x[16:] for x in rows]), temp / "fold_test",
                                 binding, 1, dict.fromkeys(EPOCHS, 1))
        assert all(v.shape == (16,) and np.isfinite(v).all() for v in predictions.values())
    save(run / "preflight.json", dict(passed=True, binding=binding, subject="3001",
                                      real_input=True, separate_test_rows=True, training_claim=False))

    def prepare_subject(sid):
        return prepare_one(run, sid, binding, source[sid], native[sid])

    with ThreadPoolExecutor(max_workers=PREP_WORKERS) as pool:
        records = {}
        for i, (sid, result) in enumerate(zip(ids, pool.map(prepare_subject, ids)), start=1):
            records[sid] = result
            if i % 20 == 0:
                cc.status(run, "preparing", verified=i, total=len(ids))
    counts = np.asarray([records[s]["counts"] for s in ids])
    assert counts.sum(0).tolist() == COUNTS and (counts > 0).all(1).sum() == 185
    proof = run / "inputs_verified.json"
    save(proof, dict(complete=True, binding=binding, counts=COUNTS, subjects=records,
                     subjects_with_both=185, subjects_with_any=int((counts > 0).any(1).sum())))
    data = cc.Pool(torch, [run / "inputs" / s / "features.npz" for s in ids])
    assert torch.bincount(data.labels, minlength=2).tolist() == COUNTS

    train_binding = binding + "/" + digest(proof)
    summary_path = run / "comparison_summary.json"
    result = dict(complete=False, cohort_subjects=len(ids), subjects_with_both=185,
                  classes=LABELS, counts=COUNTS, epochs=EPOCHS, folds=[])
    for fold in plan["folds"]:
        comparison = report_fold(run, trainer, data, fold, train_binding, ids)
        result["folds"].append(comparison)
        save(summary_path, result)
        print(comparison, flush=True)
    result.update(complete=True,
                  models={a: trainer.moments([f["models"][a] for f in result["folds"]]) for a in EPOCHS},
                  paired_delta=trainer.moments([f["delta"] for f in result["folds"]]),
                  subject_ba=subject_bootstrap(run))
    save(summary_path, result)
    save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, completed_folds=5,
         summary_sha256=digest(summary_path), finished=str(datetime.now())))
    cc.status(run, "complete", completed_folds=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run = parser.parse_args().run.resolve()
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / "ALL_5_FOLDS_COMPLETE.json").exists():
            return
        try:
            save(run / "launch.json", dict(pid=cc.os.getpid(), started=str(datetime.now()), gpus=0))
            cc.status(run, "preflight")
            execute(run, *protocol(run))
        except Exception:
            cc.status(run, "failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
