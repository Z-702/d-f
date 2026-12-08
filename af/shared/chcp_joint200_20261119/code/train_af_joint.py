"""Repeat the 30+20 AF experiment on the 200-subject AF/CST intersection."""
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="4")

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from prepare_af import digest, save
from publish_model_views import check_shared


ARCHIVE = Path("/data01/zixi/ISBI/result/chcp200_evidence_regularization_5fold_20261112/code")
sys.path.insert(0, str(ARCHIVE))
from novel_fusion_batch2_models import FrozenNeiDirichletEvidence
from utils.model import FMRISeriesEncoder, Neighbor3DLogits

BATCH = 64
EPOCHS = {"dmri": 30, "endpoint_only": 20, "math": 20, "story": 20}
SIGNAL_INDEX = {"math": 0, "story": 1}


class EndpointEvidence(FrozenNeiDirichletEvidence):
    """Original fusion rule applied to an oriented AF endpoint and its BOLD trace."""

    def __init__(self, backbone):
        super().__init__(2, backbone, max_correction=2.)
        self.fmri = FMRISeriesEncoder(in_ch=1, feat_dim=256)

    def forward_cached(self, base_logits, endpoint, bold):
        features = torch.cat((self.endpoint(endpoint), self.fmri(bold[:, None, :])), dim=1)
        evidence = F.softplus(self.evidence_head(features))
        alpha = evidence + 1.
        self._alpha = alpha
        log_alpha = alpha.log()
        centered = log_alpha - log_alpha.mean(1, keepdim=True)
        strength = evidence.sum(1, keepdim=True)
        prior = self.log_prior_strength.exp().clamp(.1, 100.)
        gate = strength / (strength + 2 * prior)
        return base_logits + 2 * gate * torch.tanh(centered / 2)


def read_features(path):
    with np.load(path) as z:
        labels = z["label"].astype(np.int64)
        xyz = np.ascontiguousarray(z["xyz"].transpose(0, 2, 1) / 100., dtype=np.float32)
        neighbors = np.ascontiguousarray(z["neighbors"].transpose(0, 1, 3, 2) / 100., dtype=np.float32)
        signals = z["condition_signal"].astype(np.float32)
    n = len(labels)
    assert xyz.shape == (n, 3, 25) and neighbors.shape == (n, 20, 3, 25)
    assert signals.shape == (n, 2, 18)
    assert np.isin(labels, [0, 1]).all()
    assert all(np.isfinite(a).all() for a in (xyz, neighbors, signals))
    return xyz, neighbors, signals, labels


def metric_record(y, p, subject):
    prediction = (p >= .5).astype(np.int64)
    return dict(rows=len(y), subjects=len(set(subject)), accuracy=float(accuracy_score(y, prediction)),
                balanced_accuracy=float(balanced_accuracy_score(y, prediction)),
                macro_f1=float(f1_score(y, prediction, average="macro")), auc=float(roc_auc_score(y, p)),
                subject_mean_accuracy=float(np.mean([np.mean(prediction[subject == s] == y[subject == s])
                                                    for s in np.unique(subject)])),
                class_counts=np.bincount(y, minlength=2).tolist())


def batches(tensors, labels, rows, seed):
    return DataLoader(TensorDataset(*(v[rows] for v in tensors), labels[rows]),
                      batch_size=BATCH, shuffle=True, num_workers=0,
                      drop_last=len(rows) % BATCH == 1, generator=torch.Generator().manual_seed(seed))


def evaluate_logits(fn, tensors):
    with torch.inference_mode():
        return torch.cat([fn(*(t[start:start + BATCH] for t in tensors))
                          for start in range(0, len(tensors[0]), BATCH)], dim=0)


def fit_stage(run, folder, name, model, tensors, y, train, seed, binding):
    folder.mkdir(parents=True, exist_ok=True)
    weights_path = folder / "weights.pt"
    marker = folder / "complete.json"
    if marker.exists():
        record = json.loads(marker.read_text())
        assert record["binding"] == binding and digest(weights_path) == record["weights_sha256"]
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        return model.eval()
    n = torch.bincount(y[train], minlength=2)
    assert torch.all(n > 0)
    weights = len(train) / (2 * n.float())
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [dict(params=[p for p in params if p.ndim >= 2], weight_decay=.001),
              dict(params=[p for p in params if p.ndim < 2], weight_decay=0.)]
    optimizer = torch.optim.AdamW(groups, lr=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS[name])
    loader = batches(tensors, y, train, seed)
    history = []
    frozen_before = {k: v.detach().clone() for k,v in model.frozen.state_dict().items()} if name != "dmri" else None
    forward = model if name == "dmri" else model.forward_cached
    for epoch in range(1, EPOCHS[name] + 1):
        model.train()
        loss_sum, correct, count = 0., 0, 0
        for *batch, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = forward(*batch)
            loss = F.cross_entropy(logits, labels, weight=weights)
            if name != "dmri":
                loss = loss + .1 * model.auxiliary_loss(labels)
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.)
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            correct += int((logits.argmax(1) == labels).sum())
            count += len(labels)
        scheduler.step()
        entry = dict(epoch=epoch, loss=loss_sum/count, accuracy=correct/count, rows=count)
        history.append(entry)
        state = dict(phase="training", fold=folder.parent.name, stage=name, epoch=epoch,
                     epochs=EPOCHS[name], gpus=0, pid=os.getpid(), updated=str(datetime.now()))
        save(run / "training_status.json", state)
        print(datetime.now(), state, entry, flush=True)
    if frozen_before is not None:
        assert all(torch.equal(value, model.frozen.state_dict()[key]) for key,value in frozen_before.items())
    torch.save(model.state_dict(), weights_path)
    save(marker, dict(binding=binding, history=history, weights_sha256=digest(weights_path)))
    return model.eval()


def preflight(run, shared):
    audit = json.loads((shared / "audit/3001.json").read_text())
    assert audit["usable"] and audit["af"]["fsl_direct_roundtrip_max_error_mm"] <= .001
    sample = Path(audit["af"]["input_path"])
    assert digest(sample) == audit["af"]["features_sha256"]
    values = read_features(sample)
    selected = np.r_[np.flatnonzero(values[-1] == 0)[:8], np.flatnonzero(values[-1] == 1)[:8]]
    assert len(selected) == 16
    xyz, neighbors, signals, y = (torch.from_numpy(v[selected]) for v in values)
    base = Neighbor3DLogits(2, k=20)
    base_logits = base(xyz, neighbors)
    F.cross_entropy(base_logits, y).backward()
    endpoints = xyz[:, :, [0, 24]].transpose(1, 2).reshape(-1, 6)
    for index in SIGNAL_INDEX.values():
        model = EndpointEvidence(base).train()
        with torch.no_grad():
            before = base(xyz, neighbors)
        out = model.forward_cached(before, endpoints, signals[:, index])
        torch.testing.assert_close(out, before, rtol=0, atol=0)
        loss = F.cross_entropy(out, y) + .1 * model.auxiliary_loss(y)
        loss.backward()
        assert model.evidence_head[-1].weight.grad.abs().sum() > 0
        assert not model.frozen.training
    save(run / "training_preflight.json", dict(passed=True, subject="3001", gpus=0, cohort=str(shared),
         geometry_forward_backward=True, math_story_forward_backward=True, zero_initial_correction=True,
         code_sha256=digest(Path(__file__))))
    print("Real geometry and both Language Evidence branches passed CPU preflight.", flush=True)


def process_alive(pid, entry):
    try:
        return entry.encode() in (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except FileNotFoundError:
        return False


def wait_for_shared(run, shared):
    done = shared / "ALL_200_JOINT_VERIFIED.json"
    views = shared / "MODEL_VIEWS_READY.json"
    while not (done.is_file() and views.is_file()):
        status = json.loads((shared / "status.json").read_text())
        # Read the current launch records so an intentional cohort resume can
        # continue this queued run with the same shared cohort directory.
        prep = json.loads((shared / "launch.json").read_text())
        publisher = json.loads((shared / "model_views_launch.json").read_text())
        prep_alive = process_alive(prep["pid"], "joint_cohort.py")
        views_alive = process_alive(publisher["pid"], "publish_model_views.py")
        if not (prep_alive or views_alive) and not (done.is_file() and views.is_file()):
            state = dict(phase="blocked_on_shared_cohort", verified=status.get("usable",0),
                required=200, cohort_status=status.get("phase"),
                missing_markers=[p.name for p in (done,views) if not p.is_file()],
                pid=os.getpid(), gpus=0, updated=str(datetime.now()))
            save(run/"training_status.json", state)
            print(json.dumps(state), flush=True)
            return False
        state = dict(phase="queued_waiting_for_shared_200", verified=status.get("usable",0),
            required=200, cohort_pid=prep["pid"], view_publisher_pid=publisher["pid"],
            pid=os.getpid(), gpus=0, updated=str(datetime.now()))
        save(run/"training_status.json", state)
        time.sleep(20)
    return True


def load_shared(shared):
    ids, folds, joint_manifest = check_shared(shared)
    ready = shared / "MODEL_VIEWS_READY.json"
    views = json.loads(ready.read_text())
    af_path = shared / "af/input_manifest.json"
    cst_path = shared / "cst/input_manifest200.json"
    assert views["complete"] and views["subjects"] == 200
    assert views["shared_folds_sha256"] == digest(shared/"folds.json")
    assert views["af_manifest_sha256"] == digest(af_path)
    assert views["cst_manifest_sha256"] == digest(cst_path)
    af_manifest = json.loads(af_path.read_text())
    cst_manifest = json.loads(cst_path.read_text())
    assert af_manifest["complete"] and af_manifest["subject_count"] == cst_manifest["subjects"] == 200
    assert af_manifest["shared_folds_sha256"] == cst_manifest["shared_folds_sha256"] == views["shared_folds_sha256"]
    assert af_manifest["label_names"] == ["LH_IFG","LH_PostTemp"] and af_manifest["condition_order"] == list(SIGNAL_INDEX)
    cst_ids = [x["subject"] for x in cst_manifest["records"]]
    assert len(cst_ids) == len(set(cst_ids)) == 200
    assert set(ids) == set(af_manifest["subjects"]) == set(cst_ids)
    subject_fold = {sid: f["fold"] for f in folds for sid in f["test_subjects"]}
    assert np.bincount(list(subject_fold.values()), minlength=6).tolist() == [0,40,40,40,40,40]
    return ids, subject_fold, af_manifest["subjects"], joint_manifest, af_path


def train(run, shared):
    if not wait_for_shared(run, shared):
        return
    selected, subject_fold, af_records, joint_manifest, ready = load_shared(shared)
    parts, groups = [], []
    for i, sid in enumerate(selected):
        entry = af_records[sid]
        path = shared / "af/subjects" / sid / "features.npz"
        assert entry["subject"] == sid and entry["usable"] and entry["fsl_direct_roundtrip_max_error_mm"] <= .001
        assert path.resolve() == Path(entry["feature_path"]).resolve() == Path(joint_manifest[sid]["af"]).resolve()
        assert digest(path) == entry["features_sha256"] == joint_manifest[sid]["af_sha256"]
        values = read_features(path)
        assert len(values[-1]) == joint_manifest[sid]["af_rows"]
        assert np.bincount(values[-1], minlength=2).tolist() == entry["selected_endpoint_counts"]
        parts.append(values)
        groups.extend([i] * len(values[-1]))
    xyz, neighbors, bold, y = (torch.from_numpy(np.concatenate(v)) for v in zip(*parts))
    groups = np.asarray(groups)
    fold_ids = np.array([subject_fold[selected[i]] for i in groups])
    endpoints = xyz[:, :, [0, 24]].transpose(1, 2).reshape(-1, 6)
    protocol = dict(usable_subjects=selected, subject_index=selected, subset_size=len(selected),
        joint_cohort=str(shared), endpoint_rows=len(y), class_counts=torch.bincount(y, minlength=2).tolist(),
        main_inputs={"dmri": "AF geometry and neighbors", "endpoint_only": "coordinates with zero BOLD",
                     "math": "coordinates plus Math BOLD", "story": "coordinates plus Story BOLD"},
        fixed_epochs=EPOCHS, gpu_count=0, torch_threads=4, batch_size=BATCH,
        source_input_manifest_sha256=digest(ready), inherited_fold_sha256=digest(shared/"folds.json"),
        joint_manifest_sha256=digest(shared/"joint_manifest.json"),
        source_model_sha256=digest(ARCHIVE/"utils/model.py"),
        source_evidence_sha256=digest(ARCHIVE/"novel_fusion_batch2_models.py"),
        train_code_sha256=digest(Path(__file__)),
        test_policy="same subject folds and endpoint rows for all models; no test metric selection")
    protocol_file = run / "training_protocol.json"
    if protocol_file.exists():
        assert protocol == json.loads(protocol_file.read_text())
    else:
        save(protocol_file, protocol)
    binding = digest(protocol_file)
    all_metrics = {k:[] for k in EPOCHS}
    all_prob = {k:np.full(len(y), np.nan) for k in EPOCHS}
    for fold in range(1, 6):
        seed = 42 + fold
        test = np.flatnonzero(fold_ids == fold)
        train_rows = np.flatnonzero(fold_ids != fold)
        assert len(set(groups[test])) == 40 and len(set(groups[train_rows])) == 160
        assert len(np.unique(y[test].numpy())) == 2, ("Both classes needed in held-out fold", fold)
        assert not set(groups[train_rows]) & set(groups[test])
        folder = run / f"fold_{fold}"
        torch.manual_seed(seed)
        base = fit_stage(run, folder/"dmri", "dmri", Neighbor3DLogits(2,k=20),
                         (xyz, neighbors), y, train_rows, seed, binding)
        logits = evaluate_logits(base, (xyz, neighbors))
        all_prob["dmri"][test] = logits[test].softmax(1)[:,1].numpy()
        for mode in ("endpoint_only", "math", "story"):
            torch.manual_seed(seed)
            signal = bold[:, SIGNAL_INDEX[mode]] if mode in SIGNAL_INDEX else torch.zeros_like(bold[:,0])
            aux = fit_stage(run, folder/mode, mode, EndpointEvidence(base), (logits, endpoints, signal),
                            y, train_rows, seed, binding)
            final = evaluate_logits(aux.forward_cached, (logits[test], endpoints[test], signal[test]))
            all_prob[mode][test] = final.softmax(1)[:,1].numpy()
        for mode,p in all_prob.items():
            assert np.isfinite(p[test]).all()
            all_metrics[mode].append(metric_record(y[test].numpy(), p[test], groups[test]))
        save(run/"comparison_summary.json", dict(complete=False, completed_folds=fold, fold_metrics=all_metrics))
    result = {k:dict(folds=rows, pooled=metric_record(y.numpy(), all_prob[k], groups),
        mean={m:float(np.mean([row[m] for row in rows])) for m in ("accuracy","balanced_accuracy","macro_f1","auc","subject_mean_accuracy")},
        sd={m:float(np.std([row[m] for row in rows],ddof=1)) for m in ("accuracy","balanced_accuracy","macro_f1","auc","subject_mean_accuracy")})
        for k,rows in all_metrics.items()}
    np.savez_compressed(run/"out_of_fold_predictions.npz", label=y.numpy(), subject_index=groups,
                        fold=fold_ids, **all_prob)
    save(run/"comparison_summary.json", dict(complete=True, completed_folds=5, subjects=len(selected),
         rows=len(y), fixed_epochs=EPOCHS, results=result))
    save(run/"ALL_5_FOLDS_COMPLETE.json", dict(complete=True, binding=binding, subjects=len(selected),
         rows=len(y), fixed_epochs=EPOCHS, finished=str(datetime.now())))
    save(run/"training_status.json", dict(phase="complete", completed_folds=5, gpus=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--shared-cohort", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    lock = (args.run / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.preflight:
        preflight(args.run, args.shared_cohort)
        return
    record = json.loads((args.run/"training_preflight.json").read_text())
    assert record["passed"] and record["code_sha256"] == digest(Path(__file__))
    assert record["cohort"] == str(args.shared_cohort)
    if (args.run/"ALL_5_FOLDS_COMPLETE.json").is_file():
        print("Already complete.", flush=True)
        return
    try:
        train(args.run, args.shared_cohort)
    except Exception:
        save(args.run/"training_status.json", dict(phase="failed", error=traceback.format_exc(), gpus=0))
        raise


if __name__ == "__main__":
    main()
