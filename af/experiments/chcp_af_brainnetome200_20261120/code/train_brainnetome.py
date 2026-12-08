"""Run matched subject-level 30+20 Evidence comparisons after all inputs pass."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime

from prepare_brainnetome import SHARED, MOTOR_FRAMES, read, save, digest, check_shared

import train_af_joint as original
import numpy as np
import torch


PRIMARY = {
    "endpoint_only_short": 20,
    "endpoint_only_motor_length": 20,
    "math": 20,
    "story": 20,
    "motor": 20,
}
RELATIVE = {"relative_endpoint_only": 20, "relative_motor": 20}
SCHEDULE = {"dmri": 30, **PRIMARY, "relative_dmri": 30, **RELATIVE}
PAIRS = {
    "math": "endpoint_only_short",
    "story": "endpoint_only_short",
    "motor": "endpoint_only_motor_length",
    "relative_motor": "relative_endpoint_only",
}
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "auc", "subject_mean_accuracy")


def read_features(path):
    with np.load(path, allow_pickle=False) as z:
        y = z["label"]
        xyz = np.ascontiguousarray(z["xyz"].transpose(0, 2, 1) / 100., dtype=np.float32)
        neighbors = np.ascontiguousarray(z["neighbors"].transpose(0, 1, 3, 2) / 100., dtype=np.float32)
        language = z["condition_signal"]
        motor = z["motor_signal"]
    n = len(y)
    assert xyz.shape == (n, 3, 25) and neighbors.shape == (n, 20, 3, 25)
    assert language.shape == (n, 2, 18) and motor.shape == (n, MOTOR_FRAMES)
    assert y.dtype == np.int64 and np.isin(y, [0, 1]).all() and n >= 2
    assert all(np.isfinite(a).all() for a in (xyz, neighbors, language, motor))
    assert np.count_nonzero(y == 0) == np.count_nonzero(y == 1) <= 64
    return xyz, neighbors, language, motor, y


def setup_cpu():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    original.EPOCHS = {"dmri": 30, **PRIMARY, **RELATIVE}
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def endpoints(xyz):
    return xyz[:, :, [0, 24]].transpose(1, 2).reshape(-1, 6)


def preflight(run):
    path = run / "subjects/3001/features.npz"
    record = read(path.with_name("complete.json"))
    assert record["usable"] and record["features_sha256"] == digest(path)
    a = read_features(path)
    choice = np.r_[np.flatnonzero(a[-1] == 0)[:8], np.flatnonzero(a[-1] == 1)[:8]]
    assert len(choice) == 16
    xyz, neighbors, lang, motor, y = (torch.from_numpy(v[choice]) for v in a)
    original.EPOCHS = {k: 1 for k in original.EPOCHS}
    torch.manual_seed(42)
    with TemporaryDirectory(prefix="bna_evidence_test_", dir=run) as tmp:
        folder = Path(tmp)
        base = original.fit_stage(folder, folder/"dmri", "dmri",
            original.Neighbor3DLogits(2, k=20), (xyz, neighbors), y, np.arange(16), 42, "test")
        z = original.evaluate_logits(base, (xyz, neighbors))
        coord = endpoints(xyz)
        for mode, signal in [("motor",motor), ("math",lang[:, 0]), ("story",lang[:, 1])]:
            net = original.EndpointEvidence(base).eval()
            before = original.evaluate_logits(net.forward_cached, (z, coord, signal))
            torch.testing.assert_close(before, z, rtol=0, atol=0)
            net = original.fit_stage(folder, folder/mode, mode, net, (z, coord, signal), y,
                                     np.arange(16), 42, "test")
            after = original.evaluate_logits(net.forward_cached, (z, coord, signal))
            assert torch.isfinite(after).all() and not torch.equal(after, z)
    save(run/"training_preflight.json", dict(passed=True, subject="3001", gpus=0,
        optimizer_step=["dmri", "motor", "math", "story"], zero_initial_correction=True,
        frozen_backbone_verified=True, feature_sha256=record["features_sha256"],
        train_module_sha256=digest(Path(__file__))))


def load(run, ids):
    manifest_path = run / "input_manifest.json"
    manifest = read(manifest_path)
    marker = read(run/"ALL_200_BRAINNETOME_VERIFIED.json")
    assert marker["complete"] and marker["subjects"] == 200
    assert marker["manifest_sha256"] == digest(manifest_path)
    assert marker["preparation_protocol_sha256"] == digest(run/"preparation_protocol.json")
    assert manifest["complete"] and manifest["binding"] == marker["preparation_protocol_sha256"]
    assert set(manifest["subjects"]) == set(ids) and not manifest["failed"]
    parts, groups = [], []
    for i, sid in enumerate(ids):
        rec = manifest["subjects"][sid]
        folder = run / "subjects" / sid
        path = folder / "features.npz"
        assert rec == read(folder/"complete.json") and rec["subject"] == sid and rec["usable"]
        assert rec["binding"] == manifest["binding"] and digest(path) == rec["features_sha256"]
        values = read_features(path)
        assert np.bincount(values[-1], minlength=2).tolist() == rec["selected_endpoint_counts"]
        parts.append(values)
        groups.extend([i] * rec["rows"])
    groups = np.asarray(groups)
    assert len(groups) == marker["rows"] == sum(len(v[-1]) for v in parts)
    return tuple(torch.from_numpy(np.concatenate(v)) for v in zip(*parts)), groups


def stage(run, fold_dir, name, geometry, signals, labels, train, test, seed, binding):
    torch.manual_seed(seed)
    print(datetime.now(), fold_dir.name, "start", name, flush=True)
    base = original.fit_stage(run, fold_dir/name, "dmri",
        original.Neighbor3DLogits(2, k=20), geometry, labels, train, seed, binding + "/" + name)
    logits = original.evaluate_logits(base, geometry)
    result = {name: logits[test].softmax(1)[:, 1].numpy()}
    coord = endpoints(geometry[0])
    for arm, signal in signals.items():
        torch.manual_seed(seed)
        print(datetime.now(), fold_dir.name, "start", arm, flush=True)
        model = original.fit_stage(run, fold_dir/arm, arm, original.EndpointEvidence(base),
             (logits, coord, signal), labels, train, seed, binding + "/" + arm)
        final = original.evaluate_logits(model.forward_cached, (logits[test], coord[test], signal[test]))
        result[arm] = final.softmax(1)[:, 1].numpy()
    return result


def moments(rows):
    return dict(mean={m: float(np.mean([r[m] for r in rows])) for m in METRICS},
                sd={m: float(np.std([r[m] for r in rows], ddof=1)) for m in METRICS})


def paired_deltas(scores):
    result = {}
    for bold, control in PAIRS.items():
        rows = [{m: a[m] - b[m] for m in METRICS} for a, b in zip(scores[bold], scores[control])]
        result[bold] = dict(reference=control, fold_differences=rows,
            accuracy_wins=sum(row["accuracy"] > 0 for row in rows))
        if len(rows) >= 2:
            result[bold].update(moments(rows))
    return result


def train(run):
    ids, folds, _ = check_shared(SHARED)
    assert len(ids) == 200
    (xyz, neighbors, language, motor, y), groups = load(run, ids)
    fold_map = {s:f["fold"] for f in folds for s in f["test_subjects"]}
    fold_ids = np.array([fold_map[ids[i]] for i in groups])
    delta = xyz[:, :, :1]
    relative = (xyz-delta, neighbors-delta[:, None])
    zero_short = torch.zeros_like(language[:, 0])
    zero_motor = torch.zeros_like(motor)
    primary_signals = dict(endpoint_only_short=zero_short, endpoint_only_motor_length=zero_motor,
                           math=language[:, 0], story=language[:, 1], motor=motor)
    relative_signals = dict(relative_endpoint_only=zero_motor, relative_motor=motor)
    protocol = dict(subjects=ids, rows=len(y), schedule=SCHEDULE, paired_BOLD_comparisons=PAIRS,
        absolute_geometry="MNI sampled points and both endpoints",
        relative_geometry="subtract each classified endpoint from its curve and all its neighbors",
        fold_sha256=digest(SHARED/"folds.json"), manifest_sha256=digest(run/"input_manifest.json"),
        prep_protocol_sha256=digest(run/"preparation_protocol.json"),
        train_sha256=digest(Path(__file__)), previous_runner_sha256=digest(Path(original.__file__)),
        previous_model_sha256=digest(original.ARCHIVE/"utils/model.py"),
        previous_evidence_sha256=digest(original.ARCHIVE/"novel_fusion_batch2_models.py"),
        policy="fixed final epochs, same train/test subjects and endpoint rows, no test metric tuning",
        gpu_count=0, cpu_threads=4, batch_size=original.BATCH)
    protocol_path = run/"training_protocol.json"
    if protocol_path.exists():
        assert read(protocol_path) == protocol
    else:
        save(protocol_path, protocol)
    binding = digest(protocol_path)
    if (run/"ALL_5_FOLDS_COMPLETE.json").exists():
        assert read(run/"ALL_5_FOLDS_COMPLETE.json")["binding"] == binding
        return
    scores = {mode: [] for mode in SCHEDULE}
    probabilities = {mode: np.full(len(y), np.nan) for mode in SCHEDULE}
    for f in folds:
        fold = f["fold"]
        test, training = np.flatnonzero(fold_ids == fold), np.flatnonzero(fold_ids != fold)
        assert {ids[i] for i in groups[test]} == set(f["test_subjects"])
        assert {ids[i] for i in groups[training]} == set(f["train_subjects"])
        directory = run / ("fold_" + str(fold))
        fixed = stage(run, directory, "dmri", (xyz, neighbors), primary_signals, y, training, test,
                      42 + fold, binding)
        rel = stage(run, directory, "relative_dmri", relative, relative_signals, y, training, test,
                    42 + fold, binding)
        truth = y[test].numpy()
        for mode, pred in {**fixed, **rel}.items():
            assert len(pred) == len(test) and np.isfinite(pred).all()
            probabilities[mode][test] = pred
            scores[mode].append(original.metric_record(truth, pred, groups[test]))
        save(directory/"held_out_metrics.json", {arm: rows[-1] for arm, rows in scores.items()})
        save(run/"comparison_summary.json", dict(complete=False, completed_folds=fold,
            fold_metrics=scores, paired_deltas=paired_deltas(scores)))
    assert all(len(v) == 5 for v in scores.values())
    assert all(np.isfinite(p).all() for p in probabilities.values())
    temp = run/"out_of_fold_predictions.tmp.npz"
    np.savez_compressed(temp, label=y.numpy(), subject_index=groups, fold=fold_ids, **probabilities)
    temp.replace(run/"out_of_fold_predictions.npz")
    result = {mode: dict(**moments(rows), folds=rows,
        pooled=original.metric_record(y.numpy(), probabilities[mode], groups)) for mode, rows in scores.items()}
    save(run/"comparison_summary.json", dict(complete=True, completed_folds=5, subjects=len(ids),
        rows=len(y), results=result, paired_deltas=paired_deltas(scores)))
    save(run/"ALL_5_FOLDS_COMPLETE.json", dict(complete=True, binding=binding, subjects=len(ids),
        rows=len(y), completed_folds=5, completed_stages=len(SCHEDULE)*5,
        summary_sha256=digest(run/"comparison_summary.json"), finished=str(datetime.now())))
    save(run/"training_status.json", dict(phase="complete", completed_folds=5, gpus=0))
