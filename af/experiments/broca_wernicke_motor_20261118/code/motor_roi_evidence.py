"""Fit BOLD residual models on the frozen subject folds of the ROI screen."""

import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from motor_roi_probe import classifier, metrics, save


MODES = ("direct_residual", "dirichlet_evidence")
EPOCHS = 20
BATCH = 32


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BOLDResidual(nn.Module):
    def __init__(self, encoder, mode):
        super().__init__()
        self.mode = mode
        self.encoder = encoder(in_ch=1, feat_dim=256)
        self.head = nn.Sequential(
            nn.Linear(256, 256), nn.BatchNorm1d(256), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 2),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        if mode == "dirichlet_evidence":
            self.log_prior_strength = nn.Parameter(torch.tensor(0.))

    def forward(self, signal, base_logits):
        raw = self.head(self.encoder(signal[:, None, :]))
        if self.mode == "direct_residual":
            return base_logits + raw, None
        evidence = F.softplus(raw)
        alpha = evidence + 1
        centered = alpha.log() - alpha.log().mean(dim=1, keepdim=True)
        strength = evidence.sum(dim=1, keepdim=True)
        prior = self.log_prior_strength.exp().clamp(.1, 100)
        gate = strength / (strength + alpha.shape[1] * prior)
        return base_logits + 2 * gate * torch.tanh(centered / 2), alpha


def evidence_loss(alpha, labels):
    correct = alpha.gather(1, labels[:, None]).squeeze(1)
    total = alpha.sum(1)
    wrong_evidence = total - correct - (alpha.shape[1] - 1)
    return (total.digamma() - correct.digamma() + .01 * wrong_evidence).mean()


def load_inputs(source):
    load = lambda name: json.loads((source / name).read_text())
    assert load("ALL_SCREENING_COMPLETE.json")["complete"]
    assert load("integrity_audit.json")["passed"]
    cohort = load("protocol.json")["cohort"]
    fold_by_subject = {sid: f["fold"] for f in load("folds.json") for sid in f["test_subjects"]}
    assert set(fold_by_subject) == set(cohort) and len(cohort) == len(fold_by_subject) == 200
    excluded = set(load("quality_policy.json")["exclude_PA_subjects"])
    reference = {row["name"]: row for row in load("quality_filtered_results.json")["models"]}
    inputs = {}
    cache_hashes = {}
    recheck = {}
    for direction, count, location in [("AP", 199, "predictions"),
                                       ("PA", 189, "quality_filtered_predictions")]:
        features, subjects = [], []
        for index, sid in enumerate(cohort):
            path = source / "subjects" / sid / "features.npz"
            if not path.exists() or (direction == "PA" and sid in excluded):
                continue
            with np.load(path) as cache:
                key = f"atlas__{direction}__trace_z"
                if key not in cache:
                    continue
                signal = cache[key]
            assert signal.shape == (2, 288) and np.isfinite(signal).all()
            assert np.allclose(signal.mean(1), 0, atol=1e-5)
            assert np.allclose(signal.std(1), 1, atol=1e-5)
            recorded = json.loads(path.with_name("complete.json").read_text())["cache_sha256"]
            assert cache_hashes.setdefault(sid, fingerprint(path)) == recorded
            features.append(signal)
            subjects.append(index)
        assert len(subjects) == count
        x = np.concatenate(features)
        y = np.tile([0, 1], count)
        groups = np.repeat(subjects, 2)
        folds = np.array([fold_by_subject[cohort[i]] for i in groups])
        name = f"atlas__{direction}_to_{direction}__trace_z"
        with np.load(source / location / (name + ".npz")) as saved:
            assert np.array_equal(groups, saved["subject_indices"])
            assert np.array_equal(y, saved["labels"])
            baseline = saved["probability"]
        fold_scores = [metrics(y[folds == f], baseline[folds == f])["accuracy"] for f in range(1, 6)]
        assert np.isclose(np.mean(fold_scores), reference[name]["mean"]["accuracy"], atol=1e-12)
        assert np.isclose(np.std(fold_scores, ddof=1), reference[name]["std"]["accuracy"], atol=1e-12)
        inputs[direction] = dict(x=x, y=y, groups=groups, folds=folds, baseline=baseline)
        recheck[direction] = dict(subjects=count, fold_accuracy=fold_scores,
                                  mean=float(np.mean(fold_scores)), std=float(np.std(fold_scores, ddof=1)))
    return inputs, cache_hashes, recheck


def base_logits(decision):
    scores = torch.from_numpy(decision.astype(np.float32))
    return torch.stack((-scores / 2, scores / 2), dim=1)


def fit(encoder, mode, seed, x, y, train_scores):
    torch.manual_seed(seed)
    model = BOLDResidual(encoder, mode)
    tensors = TensorDataset(torch.from_numpy(x), torch.from_numpy(y), base_logits(train_scores))
    loader = DataLoader(tensors, batch_size=BATCH, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    assert len(y) % BATCH != 1, "BatchNorm needs at least two examples in the final batch"
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    history = []
    for epoch in range(1, EPOCHS + 1):
        total_loss, correct = 0., 0
        for signal, labels, logits in loader:
            optimizer.zero_grad(set_to_none=True)
            final, alpha = model(signal, logits)
            loss = F.cross_entropy(final, labels)
            if alpha is not None:
                loss = loss + .1 * evidence_loss(alpha, labels)
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += int((final.argmax(1) == labels).sum())
        scheduler.step()
        history.append(dict(epoch=epoch, loss=total_loss / len(y), accuracy=correct / len(y)))
    return model.eval(), history


def bootstrap_delta(y, model, baseline):
    delta = (((model >= .5) == y).astype(float) - ((baseline >= .5) == y)).reshape(-1, 2).mean(1)
    rng = np.random.default_rng(42)
    estimates = delta[rng.integers(len(delta), size=(5000, len(delta)))].mean(1)
    return np.quantile(estimates, [.025, .975]).tolist()


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "run", "encoder-root"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    lock = (args.run / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return run(args)


def run(args):
    sys.path.insert(0, str(args.encoder_root))
    from utils.model import FMRISeriesEncoder

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    inputs, hashes, recheck = load_inputs(args.source)
    manifest = dict(
        source=str(args.source), code_sha256=fingerprint(Path(__file__)),
        encoder_path=str(args.encoder_root / "utils/model.py"),
        encoder_sha256=fingerprint(args.encoder_root / "utils/model.py"),
        source_folds_sha256=fingerprint(args.source / "folds.json"),
        input_cache_sha256=hashes, baseline_recheck=recheck,
        epochs=EPOCHS, batch_size=BATCH, lr=.0001, weight_decay=.001,
        seed_rule="42 + fold (1..5), same initialization and minibatch seeds across arms",
        train_unit="one 288-frame z-scored Motor trace per ROI; fixed subject folds; AP/PA fitted separately",
        architecture="frozen fold-specific full-BOLD logistic regression plus 1D-CNN residual",
        selection="fixed epoch 20; no outer-test selection",
        gpus=0, torch_cpu_threads=1,
    )
    protocol = args.run / "protocol.json"
    if protocol.exists():
        assert manifest == json.loads(protocol.read_text()), "Protocol or inputs changed"
    else:
        save(protocol, manifest)
    if args.preflight:
        x, y, folds, baseline = (inputs["AP"][key] for key in ("x", "y", "folds", "baseline"))
        train = folds != 1
        base = classifier().fit(x[train], y[train])
        scores = base.decision_function(x[~train])
        assert np.allclose(expit(scores), baseline[~train], atol=1e-8, rtol=1e-8)
        signal, labels, logits = torch.from_numpy(x[~train][:8]), torch.from_numpy(y[~train][:8]), base_logits(scores[:8])
        model = BOLDResidual(FMRISeriesEncoder, "dirichlet_evidence")
        final, alpha = model(signal, logits)
        torch.testing.assert_close(final, logits, atol=0, rtol=0)
        loss = F.cross_entropy(final, labels) + .1 * evidence_loss(alpha, labels)
        loss.backward()
        assert model.head[-1].weight.grad.abs().sum() > 0
        save(args.run / "preflight.json", dict(passed=True, baseline_recheck=recheck,
            zero_initial_correction=True, backward_pass=True, gpus=0))
        print("Real-data preflight passed", flush=True)
        return
    rows = []
    try:
        for direction, data in inputs.items():
            x, y, groups, folds, baseline = (data[key] for key in ("x", "y", "groups", "folds", "baseline"))
            probabilities = {name: np.full(len(y), np.nan) for name in MODES}
            fold_rows = {name: [] for name in ("logistic", *MODES)}
            for fold in range(1, 6):
                test = folds == fold
                train = ~test
                assert not set(groups[test]) & set(groups[train])
                base = classifier().fit(x[train], y[train])
                train_scores = base.decision_function(x[train])
                test_scores = base.decision_function(x[test])
                assert np.allclose(expit(test_scores), baseline[test], atol=1e-8, rtol=1e-8)
                fold_rows["logistic"].append(metrics(y[test], baseline[test]))
                for name in MODES:
                    folder = args.run / direction / f"fold_{fold}" / name
                    folder.mkdir(parents=True, exist_ok=True)
                    marker = folder / "complete.json"
                    weights = folder / "weights.pt"
                    if marker.exists():
                        fit_result = json.loads(marker.read_text())
                        assert fingerprint(weights) == fit_result["weights_sha256"]
                        assert fit_result["test_subject_indices"] == groups[test].tolist()
                    else:
                        save(args.run / "status.json", dict(phase="training", direction=direction,
                            fold=fold, model=name, gpus=0, pid=os.getpid()))
                        model, history = fit(FMRISeriesEncoder, name, 42 + fold, x[train], y[train], train_scores)
                        with torch.inference_mode():
                            final, _ = model(torch.from_numpy(x[test]), base_logits(test_scores))
                            p = final.softmax(1)[:, 1].numpy()
                        assert np.isfinite(p).all()
                        torch.save(model.state_dict(), weights)
                        fit_result = dict(test_subject_indices=groups[test].tolist(), probability=p.tolist(),
                            history=history, weights_sha256=fingerprint(weights))
                        save(marker, fit_result)
                    p = np.asarray(fit_result["probability"])
                    probabilities[name][test] = p
                    fold_rows[name].append(metrics(y[test], p))
                    print(datetime.now(), direction, "fold", fold, name,
                          f"accuracy={fold_rows[name][-1]['accuracy']:.4f}", flush=True)
            np.savez_compressed(args.run / f"{direction}_predictions.npz", labels=y, subject_indices=groups,
                                folds=folds, logistic=baseline, **probabilities)
            for name, records in fold_rows.items():
                p = baseline if name == "logistic" else probabilities[name]
                assert np.isfinite(p).all()
                row = dict(direction=direction, model=name, subjects=len(y)//2, folds=records,
                           pooled=metrics(y, p))
                for stat, reducer in [("mean", np.mean), ("std", lambda a: np.std(a, ddof=1))]:
                    row[stat] = {key: float(reducer([f[key] for f in records])) for key in records[0]}
                if name != "logistic":
                    row["pooled_accuracy_delta"] = row["pooled"]["accuracy"] - metrics(y, baseline)["accuracy"]
                    row["paired_subject_bootstrap_delta_95"] = bootstrap_delta(y, p, baseline)
                rows.append(row)
        save(args.run / "results.json", dict(complete=True, finished_beijing=str(datetime.now()), rows=rows))
        save(args.run / "status.json", dict(phase="complete", fold_models=20, gpus=0))
    except Exception:
        save(args.run / "status.json", dict(phase="failed", error=traceback.format_exc(), gpus=0))
        raise


if __name__ == "__main__":
    main()
