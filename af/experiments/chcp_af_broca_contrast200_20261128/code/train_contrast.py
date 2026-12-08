"""Test an explicit anterior endpoint Story–Math feature in AF Broca Evidence."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1")

import argparse
import fcntl
from functools import lru_cache
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

GATE_RUN = Path("/data01/zixi/ISBI/result/chcp_af_broca_confidence_gate200_20261128")
sys.path.insert(0, str(GATE_RUN / "code"))
import train_confidence_gate as gate
from contrast_evidence import FRAMES, build_evidence, frontal_contrast

read, save, digest = gate.read, gate.save, gate.digest
SOURCE = gate.SOURCE
ARMS = ("contrast_zero", "contrast_real")
BASELINES = ("dmri_calibrated", *gate.ARMS)
MODELS = (*BASELINES, *ARMS)
PROBE_ARMS = ("xyz", "contrast", "xyz_contrast")
torch_modules = lru_cache(maxsize=1)(gate.original.language.bilateral.torch_modules)


def configure(run):
    upstream = read(GATE_RUN / "protocol.json")
    manifest = SOURCE / "inputs_verified.json"
    inputs = read(manifest)
    ids = upstream["subjects"]
    assert inputs["complete"] and len(ids) == len(set(ids)) == 200
    assert set(ids) == set(inputs["subjects"])
    assert sorted(s for f in upstream["folds"] for s in f["test_subjects"]) == sorted(ids)
    for fold in upstream["folds"]:
        groups = [set(fold[k + "_subjects"]) for k in ("backbone", "calibration", "test")]
        assert [len(g) for g in groups] == [128, 32, 40] and set.union(*groups) == set(ids)
    artifacts = (Path(__file__), Path(__file__).with_name("contrast_evidence.py"),
                 Path(gate.__file__), Path(gate.__file__).with_name("confidence_evidence.py"),
                 GATE_RUN / "protocol.json", gate.PHASE1 / "protocol.json", manifest)
    plan = dict(subjects=ids, folds=upstream["folds"], gpus=0, cpu_workers=1, epochs=gate.EPOCHS,
                fingerprints={str(p): digest(p) for p in artifacts},
                feature="Choose larger MNI Y without class labels. Mean Story18 minus Math18 "
                        "of stored Language AP event-averaged residual profiles. Zero arm uses zero.",
                probe="Five subject folds, fit on the other 160 subjects. Logistic regression for"
                      " scalar only; matched histogram boosting for XYZ with and without contrast.",
                fusion="Keep bilateral temporal CNN and endpoint XYZ. Append one standardized"
                       " contrast scalar to both evidence head and confidence gate, initialized"
                       " at zero weight. Fit scaler and head on the 32 out-of-backbone subjects.",
                test="Identical rows and 40 test subjects per fold. Fixed final epoch.",
                models=list(MODELS))
    path = run / "protocol.json"
    if path.exists():
        assert read(path) == plan
    else:
        save(path, plan)
    return plan, digest(path), inputs


def probe_inputs(plan, manifest):
    chunks = []
    for i, sid in enumerate(plan["subjects"]):
        path = SOURCE / "inputs" / sid / "features.npz"
        rec = manifest["subjects"][sid]
        assert digest(path) == rec["sha256"]
        with np.load(path, allow_pickle=False) as z:
            g, ids, sides, y, b = (z[k] for k in
                ("geometry", "source_streamline", "frontal_side", "label", "bold"))
        assert b.shape == (len(y), 2, 2 * FRAMES)
        assert np.bincount(y, minlength=2).tolist() == rec["counts"]
        xyz = g[ids[:, None], np.column_stack((sides, 1 - sides)) * 24]
        front = (xyz[:, 1, 1] > xyz[:, 0, 1]).astype(int)
        traces = b[np.arange(len(y)), front]
        delta = traces[:, :FRAMES].mean(axis=1) - traces[:, FRAMES:].mean(axis=1)
        features = np.column_stack((xyz[np.arange(len(y)), front], delta))
        assert np.isfinite(features).all()
        chunks.append((features, y, np.full(len(y), i, np.int32), front))
    return tuple(np.concatenate(column) for column in zip(*chunks))


def pooled_metrics(y, prob):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    pred = prob >= .5
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"), auc=roc_auc_score(y, prob))


def mean_sd(names, records):
    return {name: {metric: dict(mean=float(np.mean(values)),
                                sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)
                   for metric in ("accuracy", "balanced_accuracy", "macro_f1", "auc")
                   for values in [[r["models"][name][metric] for r in records]]}
            for name in names}


def probes(run, plan, binding, manifest):
    path = run / "probe_summary.json"
    if path.exists():
        assert read(path)["binding"] == binding and read(path)["complete"]
        return
    x, y, subject, front = probe_inputs(plan, manifest)
    records = []
    predictions = {name: np.full(len(y), np.nan) for name in PROBE_ARMS}
    for fold in plan["folds"]:
        indices = [plan["subjects"].index(s) for s in fold["test_subjects"]]
        held = np.isin(subject, indices)
        scale = StandardScaler().fit(x[~held, 3:])
        contrast = scale.transform(x[:, 3:])
        models = {}
        for name, xx in zip(PROBE_ARMS, (x[:, :3], contrast, np.column_stack((x[:, :3], contrast)))):
            model = (LogisticRegression(max_iter=150) if name == "contrast" else
                     HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31,
                                                    random_state=42, early_stopping=False))
            model.fit(xx[~held], y[~held])
            pred = model.predict_proba(xx[held])[:, 1]
            assert np.isnan(predictions[name][held]).all()
            predictions[name][held] = pred
            models[name] = pooled_metrics(y[held], pred)
        records.append(dict(fold=fold["fold"], models=models, held_rows=int(held.sum()),
                            scaler=dict(mean=float(scale.mean_[0]), sd=float(scale.scale_[0]))))
        print("Probe fold", fold["fold"], models, flush=True)
    assert all(np.isfinite(p).all() for p in predictions.values())
    np.savez_compressed(run / "probe_held_out.npz", labels=y, subject=subject, **predictions)
    save(path, dict(complete=True, binding=binding, folds=records, rows=len(y), subjects=200,
                    anterior_is_stored_end_zero=int((front == 0).sum()), mean_sd=mean_sd(PROBE_ARMS, records),
                    prediction_sha256=digest(run / "probe_held_out.npz")))


def build(trainer, net, temperature, stats):
    return build_evidence(trainer, net, temperature=temperature, mode="confidence_gate",
                          confidence_envelope=True, no_harm_weight=gate.NO_HARM,
                          no_harm_margin=gate.MARGIN, contrast_stats=stats)


def normalization(pool, train):
    _, contrast, _ = frontal_contrast(pool.coords[train], pool.b[train])
    scal = contrast.double()
    return scal.mean().item(), scal.std(correction=0).item()


def preflight(run, fold, binding):
    marker = run / "preflight.json"
    if marker.exists():
        assert read(marker)["binding"] == binding and read(marker)["passed"]
        return
    trainer, torch = torch_modules()
    weights, temp = gate.fold_source(fold)
    temperature = temp["temperature"]
    sid = fold["calibration_subjects"][0]
    pool = gate.original.Pool(torch, [SOURCE / "inputs" / sid / "features.npz"])
    rows = torch.cat([torch.where(pool.y == c)[0][:16] for c in (0, 1)])
    net = trainer.original.Neighbor3DLogits(2, k=20)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval()
    raw = torch.zeros((len(pool.y), 2))
    raw[rows] = trainer.inference(net, pool.dmri, rows)
    logits = raw / temperature
    with TemporaryDirectory(dir=run, prefix="contrast_smoke_") as tempdir:
        scratch = Path(tempdir)
        for arm in ARMS:
            real = arm == "contrast_real"
            stats = normalization(pool, rows) if real else (0., 1.)
            batch = gate.make_batch(pool, torch, logits, real)
            torch.manual_seed(43)
            model = build(trainer, net, temperature, stats).eval()
            z, c, b = batch(rows)
            _, features, _ = frontal_contrast(c, b)
            assert bool(torch.any(features != 0)) == real
            with torch.inference_mode():
                torch.testing.assert_close(model.forward_cached(z, c, b), z, atol=0, rtol=0)
                model.evidence_head[-1].bias.copy_(torch.tensor([.4, -.3]))
                output = model.forward_cached(z, c, b)
                torch.testing.assert_close(output.log_softmax(1), model(*pool.dmri(rows), c, b),
                                           atol=1e-6, rtol=1e-5)
                if real:
                    _, swapped, _ = frontal_contrast(c.reshape(-1, 2, 3).flip(1).flatten(1), b.flip(1))
                    torch.testing.assert_close(features, swapped)
            model = build(trainer, net, temperature, stats)
            model = trainer.fit(scratch, scratch / arm, model, batch, pool.y, rows, arm, 2, 43,
                                binding + "/preflight")
            assert bool(torch.any(model.evidence_head[0].weight[:, -1] != 0)) == real
    save(marker, dict(passed=True, binding=binding, gpus=0, subject=sid, checked=list(ARMS)))


def compute_fold(run, fold, ids, binding):
    n = fold["fold"]
    upstream = GATE_RUN / f"fold_{n}"
    reference = read(upstream / "metrics.json")
    baseline_file = upstream / "held_out.npz"
    weights, temp = gate.fold_source(fold)
    assert digest(baseline_file) == reference["prediction_sha256"]
    assert reference["temperature"] == temp["temperature"]
    binding += f"/fold_{n}/" + digest(weights) + "/" + reference["prediction_sha256"]
    out = run / f"fold_{n}"
    out.mkdir(exist_ok=True)
    final = out / "metrics.json"
    oof = out / "held_out.npz"
    if final.exists():
        result = read(final)
        assert result["binding"] == binding and result["prediction_sha256"] == digest(oof)
        for arm in ARMS:
            proof = read(out / arm / "complete.json")
            assert len(proof["history"]) == gate.EPOCHS
            assert digest(out / arm / "weights.pt") == proof["weights_sha256"]
        return result

    trainer, torch = torch_modules()
    cal, test = (set(fold[key + "_subjects"]) for key in ("calibration", "test"))
    order = [s for s in ids if s in cal | test]
    assert not cal & test and len(order) == 72
    pool = gate.original.Pool(torch, [SOURCE / "inputs" / s / "features.npz" for s in order])
    train, held = [gate.phase1.selected(fold, order, part, torch, pool) for part in ("calibration", "test")]
    labels = pool.y[held].numpy()
    subjects = np.asarray([ids.index(s) for s in order])[pool.subject[held].numpy()]
    with np.load(baseline_file, allow_pickle=False) as baseline:
        np.testing.assert_array_equal(labels, baseline["labels"])
        np.testing.assert_array_equal(subjects, baseline["subject"])
        predictions = {name: baseline[name] for name in BASELINES}

    net = trainer.original.Neighbor3DLogits(2, k=20)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval()
    temperature = temp["temperature"]
    logits = trainer.inference(net, pool.dmri, torch.arange(len(pool.y))) / temperature
    np.testing.assert_allclose(logits[held].numpy(), predictions["dmri_calibrated"], atol=3e-6, rtol=1e-5)
    stats = normalization(pool, train)
    seed = 42 + n
    for arm in ARMS:
        real = arm == "contrast_real"
        torch.manual_seed(seed)
        model = build(trainer, net, temperature, stats if real else (0., 1.))
        batch = gate.make_batch(pool, torch, logits, real)
        model = trainer.fit(out, out / arm, model, batch, pool.y, train, arm, gate.EPOCHS,
                            seed, binding + "/" + arm)
        predictions[arm] = trainer.inference(model.forward_cached, batch, held).numpy()

    scores = {k: gate.phase1.score(trainer, p, labels, subjects) for k, p in predictions.items()}
    base = predictions["dmri_calibrated"].argmax(1) == labels
    for k, p in predictions.items():
        hit = p.argmax(1) == labels
        scores[k].update(corrected=int((~base & hit).sum()), spoiled=int((base & ~hit).sum()))
    tmp = oof.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, labels=labels, subject=subjects, **predictions)
    tmp.replace(oof)
    result = dict(fold=n, binding=binding, models=scores, scaler=dict(mean=stats[0], sd=stats[1]),
                  train_rows=len(train), test_rows=len(held), prediction_sha256=digest(oof))
    save(final, result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    run = ap.parse_args().run.resolve()
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / "ALL_5_FOLDS_COMPLETE.json").exists():
            return
        try:
            gate.original.status(run, "auditing")
            plan, binding, manifest = configure(run)
            preflight(run, plan["folds"][0], binding)
            gate.original.status(run, "probes")
            probes(run, plan, binding, manifest)
            pending = {f["fold"]: f for f in plan["folds"]}
            records = []
            summary = run / "comparison_summary.json"
            while pending:
                ready = next((n for n in pending if (GATE_RUN / f"fold_{n}/metrics.json").exists()), None)
                if ready is None:
                    if read(GATE_RUN / "workflow_status.json")["phase"] == "failed":
                        raise RuntimeError("Upstream confidence gate failed before producing remaining folds")
                    gate.original.status(run, "awaiting_reference", pending=list(pending),
                                         completed_folds=len(records))
                    time.sleep(30)
                    continue
                gate.original.status(run, "training_contrast", active_fold=ready, completed_folds=len(records))
                records.append(compute_fold(run, pending.pop(ready), plan["subjects"], binding))
                save(summary, dict(complete=not pending, folds=sorted(records, key=lambda r: r["fold"]),
                                   mean_sd=mean_sd(MODELS, records)))
            assert sum(r["test_rows"] for r in records) == sum(manifest["counts"])
            save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, summary_sha256=digest(summary)))
            gate.original.status(run, "complete", completed_folds=5)
        except Exception:
            gate.original.status(run, "failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
