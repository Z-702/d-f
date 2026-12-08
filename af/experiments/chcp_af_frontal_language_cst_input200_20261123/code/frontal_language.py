"""Test Language AP Story and Math on the frozen full-geometry Broca model."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import traceback

SOURCE = Path("/data01/zixi/ISBI/result/chcp_af_frontal_cst_input200_20261123")
sys.path.insert(0, str(SOURCE / "code"))
import frontal_cst_input as cst
from frontal_cst_input import bilateral, digest, read, save
from prepare_brainnetome import read_bold

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

AF = cst.af
ARMS = ("zero_bold", "story", "math")
WORKERS = 3
EPOCHS = 20


def configure(run):
    protocol = SOURCE / "protocol.json"
    manifest = SOURCE / "inputs_verified.json"
    original = read(protocol)
    inputs = read(manifest)
    records = inputs["records"]
    ids = original["subjects"]
    assert inputs["complete"] and inputs["binding"] == digest(protocol)
    assert len(ids) == len(set(ids)) == 200 and set(ids) == set(records)
    assert sorted(sid for fold in original["folds"] for sid in fold["test_subjects"]) == sorted(ids)
    for f, checksum in original["code_sha256"].items():
        assert digest(Path(f)) == checksum, f
    code = [Path(__file__).resolve(), Path(AF.__file__).resolve()]
    plan = dict(subjects=ids, folds=original["folds"], labels=original["labels"],
                geometry=original["geometry"], endpoints=original["endpoints"], neighbors=original["neighbors"],
                frozen_geometry="verified dMRI epoch 30 from the same fold of the full-geometry Broca run",
                rows="all original full-geometry rows with valid Story and Math at both endpoints",
                bold=dict(task="Language AP", condition=list(AF.CONDITIONS), frames=AF.FRAMES,
                          max_surface_distance_mm=AF.CORTEX_DISTANCE_MM,
                          extraction="original event-aligned nuisance/other-condition adjustment, both endpoints",
                          reference_surface="left for labelled endpoint, nearest represented cortex for opposite"),
                models={name: EPOCHS for name in ARMS}, batch_size=original["batch_size"],
                workers=WORKERS, gpus=0,
                source_sha256={str(p): digest(p) for p in (protocol, manifest)},
                code_sha256={str(p): digest(p) for p in code})
    p = run / "protocol.json"
    if p.exists():
        assert read(p) == plan
    else:
        save(p, plan)
    binding = digest(p)
    backbone_binding = digest(protocol) + "/" + digest(manifest) + "/" + cst.GROUP + "/dmri"
    return plan, binding, backbone_binding, records


def event_signals(sid, points):
    path, motion, events, missing = AF.language_input(sid)
    assert not missing, missing
    surf = AF.RAW / sid / "MNINonLinear/fsaverage_LR32k"
    surfaces = [surf / f"{sid}.{h}.midthickness.32k_fs_LR.surf.gii" for h in ("L", "R")]
    paths = (path, motion, *events, *surfaces)
    signature = cst.input_signatures(paths)
    image = nib.load(path)
    series, brain = image.header.get_axis(0), image.header.get_axis(1)
    assert image.shape[0] in (320, 321) and abs(series.step - .71) < .001 and series.start == 0
    xyz, columns = [], []
    for name, file in zip(("LEFT", "RIGHT"), surfaces):
        roi = "CIFTI_STRUCTURE_CORTEX_" + name
        vertices = nib.load(file).agg_data("pointset")
        selected = np.flatnonzero(brain.name == roi)
        index = brain.vertex[selected]
        assert brain.nvertices[roi] == len(vertices)
        assert len(selected) == len(np.unique(index)) and ((index >= 0) & (index < len(vertices))).all()
        xyz.append(vertices[index])
        columns.append(selected)
    frontal_dist, frontal_index = cKDTree(xyz[0]).query(points[:, 0])
    opposite_dist, opposite_index = cKDTree(np.concatenate(xyz)).query(points[:, 1])
    columns = np.concatenate(columns)
    used, inverse = np.unique(columns[np.column_stack((frontal_index, opposite_index))], return_inverse=True)
    inverse = inverse.reshape(len(points), 2)
    raw, valid = read_bold(image, used)
    profiles, scale_ok, windows = AF.condition_profiles(raw, np.loadtxt(motion, ndmin=2), events, series.step)
    valid &= scale_ok & np.isfinite(profiles).all((1, 2)) & (profiles.std(2) > 1e-8).all(1)
    distances = np.column_stack((frontal_dist, opposite_dist))
    endpoint = valid[inverse] & (distances <= AF.CORTEX_DISTANCE_MM)
    keep = endpoint.all(1)
    assert cst.input_signatures(paths) == signature
    return keep, profiles[inverse[keep]], endpoint.sum(0).tolist(), signature, windows


def prepare_one(run, sid, binding, record):
    folder = run / "language" / sid
    folder.mkdir(parents=True, exist_ok=True)
    marker, cache = folder / "complete.json", folder / "signals.npz"
    geometry = SOURCE / "inputs" / sid / "features.npz"
    assert digest(geometry) == record["sha256"]
    if marker.exists():
        prior = read(marker)
        assert prior["binding"] == binding and prior["sha256"] == digest(cache)
        assert prior["sources"] == cst.input_signatures(map(Path, prior["sources"]))
        return prior
    with np.load(geometry, allow_pickle=False) as z:
        points, labels = z["geometry"][:, [0, -1]], z["labels"]
    keep, signals, end_counts, sources, windows = event_signals(sid, points)
    assert keep.any() and signals.shape == (int(keep.sum()), 2, 2, AF.FRAMES)
    tmp = folder / "signals.tmp.npz"
    np.savez_compressed(tmp, rows=np.flatnonzero(keep), bold=signals)
    tmp.replace(cache)
    result = dict(subject=sid, binding=binding, sha256=digest(cache), sources=sources, windows=windows,
                  before=record["counts"], counts=np.bincount(labels[keep], minlength=2).tolist(),
                  endpoint_valid=end_counts)
    save(marker, result)
    return result


def prepare(run, plan, binding, records):
    ready, errors = {}, {}
    ids = plan["subjects"]
    bilateral.status(run, "preparing", verified=0, failed=0, total=len(ids))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(prepare_one, run, sid, binding, records[sid]): sid for sid in ids}
        for future in as_completed(futures):
            sid = futures[future]
            try:
                ready[sid] = future.result()
            except Exception:
                errors[sid] = traceback.format_exc()
                save(run / "preparation_errors.json", errors)
            bilateral.status(run, "preparing", verified=len(ready), failed=len(errors), total=len(ids), last_subject=sid)
    if errors:
        raise RuntimeError(f"Language AP preparation failed for {sorted(errors)}")
    counts = np.array([ready[sid]["counts"] for sid in ids])
    for fold in plan["folds"]:
        for split in ("train_subjects", "test_subjects"):
            assert (counts[np.isin(ids, fold[split])].sum(0) > 0).all()
    proof = dict(complete=True, binding=binding, records={sid: ready[sid] for sid in ids},
                 counts=counts.sum(0).tolist(), subjects_by_class=(counts > 0).sum(0).tolist())
    save(run / "inputs_verified.json", proof)
    return proof


class Pool(cst.Pool):
    def __init__(self, torch, run, ids):
        items = {k: [] for k in ("geometry", "neighbors", "labels", "subject", "eligible", "signal")}
        offset = 0
        for subject, sid in enumerate(ids):
            source = SOURCE / "inputs" / sid / "features.npz"
            with np.load(source, allow_pickle=False) as z:
                xyz = z["geometry"].transpose(0, 2, 1)
                labels = z["labels"]
                items["geometry"].append(np.ascontiguousarray(xyz / 100, dtype=np.float32))
                items["neighbors"].append(z["neighbors"] + offset)
                items["labels"].append(labels)
                items["subject"].append(np.full(len(labels), subject, dtype=np.int32))
            with np.load(run / "language" / sid / "signals.npz", allow_pickle=False) as z:
                items["eligible"].append(z["rows"] + offset)
                items["signal"].append(z["bold"])
            offset += len(labels)
        self.torch = torch
        for k, arrays in items.items():
            setattr(self, k, torch.from_numpy(np.concatenate(arrays)))
        self.coords = self.geometry[:, :, [0, -1]].transpose(1, 2).reshape(-1, 6)
        self.signal_index = torch.full((len(self.labels),), -1, dtype=torch.long)
        self.signal_index[self.eligible] = torch.arange(len(self.eligible))

    def auxiliary(self, rows, logits, arm):
        ids = self.signal_index[rows]
        assert (ids >= 0).all()
        if arm == "zero_bold":
            signal = self.torch.zeros((len(rows), 2, AF.FRAMES), dtype=self.torch.float32)
        else:
            signal = self.signal[ids, :, AF.CONDITIONS.index(arm), :]
        return logits[rows], self.coords[rows], signal


def fit_arm(trainer, run, folder, pool, model, logits, rows, arm, seed, binding, epochs=EPOCHS):
    trainer.torch.manual_seed(seed)
    aux = bilateral.evidence(trainer, model)
    return trainer.fit(run, folder / arm, aux, lambda b: pool.auxiliary(b, logits, arm),
                       pool.labels, rows, arm, epochs, seed, binding + "/" + arm)


def preflight(run, binding, records):
    sid = "3001"
    report = prepare_one(run, sid, binding, records[sid])
    trainer, torch = bilateral.torch_modules()
    pool = Pool(torch, run, [sid])
    y = pool.labels[pool.eligible]
    indexes = torch.cat([pool.eligible[y == cls][:32] for cls in (0, 1)])
    assert len(indexes) == 64
    torch.manual_seed(43)
    model = trainer.original.Neighbor3DLogits(2, k=20).eval()
    logits = torch.zeros((len(pool.labels), 2))
    logits[indexes] = trainer.inference(model, lambda b: pool.dMRI(b, False), indexes)
    with TemporaryDirectory(dir=run, prefix="preflight_") as folder:
        stage = Path(folder)
        for arm in ARMS:
            aux = fit_arm(trainer, stage, stage, pool, model, logits, indexes.numpy(), arm, 43, binding, epochs=1)
            geometry, neighbors = pool.dMRI(indexes, False)
            batch = pool.auxiliary(indexes, logits, arm)
            with torch.no_grad():
                torch.testing.assert_close(aux.forward_cached(*batch).log_softmax(1),
                                           aux(geometry, neighbors, batch[1], batch[2]), atol=1e-5, rtol=1e-4)
    save(run / "preflight.json", dict(passed=True, subject=sid, binding=binding, counts=report["counts"],
                                     before=report["before"], endpoint_valid=report["endpoint_valid"],
                                     windows=report["windows"], arms=list(ARMS), gpus=0))


def backbone(run, trainer, fold, expected_binding):
    folder = SOURCE / cst.GROUP / f"fold_{fold}" / "dmri"
    marker = folder / "complete.json"
    if not marker.exists():
        bilateral.status(run, "waiting_for_geometry", fold=fold)
    while not marker.exists():
        live = read(SOURCE / "workflow_status.json")
        if live["phase"] == "failed":
            raise RuntimeError("Source Broca controller failed before geometry was saved")
        try:
            os.kill(live["pid"], 0)
        except ProcessLookupError:
            if not marker.exists():
                raise RuntimeError("Source Broca controller exited before geometry was saved")
        time.sleep(30)
    report = read(marker)
    weights = folder / "weights.pt"
    assert report["binding"] == expected_binding and report["weights_sha256"] == digest(weights)
    assert len(report["history"]) == 30
    model = trainer.original.Neighbor3DLogits(2, k=20)
    model.load_state_dict(trainer.torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval(), report["weights_sha256"]


def train(run, plan, binding, geometry_binding, proof):
    trainer, torch = bilateral.torch_modules()
    ids = plan["subjects"]
    for sid in ids:
        assert proof["records"][sid]["sha256"] == digest(run / "language" / sid / "signals.npz")
    pool = Pool(torch, run, ids)
    eligible = pool.eligible
    assert torch.bincount(pool.labels[eligible], minlength=2).tolist() == proof["counts"]
    result = dict(complete=False, subjects=len(ids), counts=proof["counts"], folds=[])
    path = run / "comparison_summary.json"
    for fold in plan["folds"]:
        f = fold["fold"]
        model, sha = backbone(run, trainer, f, geometry_binding)
        test_mask = np.isin(pool.subject[eligible].numpy(), [ids.index(s) for s in fold["test_subjects"]])
        train_rows, test_rows = eligible[~test_mask].numpy(), eligible[test_mask]
        assert len(pool.subject[train_rows].unique()) == 160 and len(pool.subject[test_rows].unique()) == 40
        logits = torch.zeros((len(pool.labels), 2))
        bilateral.status(run, "geometry_inference", fold=f, eligible_rows=len(eligible))
        logits[eligible] = trainer.inference(model, lambda b: pool.dMRI(b, False), eligible)
        probs = {"dmri": logits[test_rows].softmax(1)[:, 1].numpy()}
        folder = run / f"fold_{f}"
        stage_binding = binding + "/" + digest(run / "inputs_verified.json") + "/" + sha
        for arm in ARMS:
            bilateral.status(run, "training", fold=f, stage=arm, train_rows=len(train_rows), test_rows=len(test_rows))
            aux = fit_arm(trainer, run, folder, pool, model, logits, train_rows, arm, 42 + f, stage_binding)
            pred = trainer.inference(aux.forward_cached, lambda b: pool.auxiliary(b, logits, arm), test_rows)
            probs[arm] = pred.softmax(1)[:, 1].numpy()
        y, subject = pool.labels[test_rows].numpy(), pool.subject[test_rows].numpy()
        metrics = {arm: trainer.original.metric_record(y, pred, subject) for arm, pred in probs.items()}
        deltas = {arm: {key: metrics[arm][key] - metrics["zero_bold"][key] for key in trainer.METRICS}
                  for arm in ("story", "math")}
        tmp = folder / "held_out.tmp.npz"
        np.savez_compressed(tmp, rows=test_rows.numpy(), label=y, subject=subject, **probs)
        tmp.replace(folder / "held_out.npz")
        result["folds"].append(dict(fold=f, backbone_sha256=sha, models=metrics, over_zero_bold=deltas))
        save(path, result)
    result.update(complete=True,
                  means={arm: trainer.moments([fold["models"][arm] for fold in result["folds"]])
                         for arm in ("dmri", *ARMS)},
                  over_zero_bold={arm: trainer.moments([fold["over_zero_bold"][arm] for fold in result["folds"]])
                                  for arm in ("story", "math")})
    save(path, result)
    save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, completed_folds=5, summary_sha256=digest(path)))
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
        plan, binding, geometry_binding, records = configure(run)
        if args.preflight:
            preflight(run, binding, records)
            return
        control = read(run / "preflight.json")
        assert control["passed"] and control["binding"] == binding
        if (run / "ALL_5_FOLDS_COMPLETE.json").exists():
            return
        save(run / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()), gpus=0, protocol_sha256=binding))
        try:
            proof = prepare(run, plan, binding, records)
            train(run, plan, binding, geometry_binding, proof)
        except Exception:
            bilateral.status(run, "failed", traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
