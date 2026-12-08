"""Evaluate an accuracy-oriented gate on frozen left DK AF fold checkpoints."""

from functools import lru_cache
import fcntl
from pathlib import Path
import sys
import time
import traceback

ROOT = Path("/data01/zixi/ISBI/result")
SOURCE = ROOT / "chcp_af_dk200_learned_residual_gate_20261130"
sys.path.insert(0, str(SOURCE / "code"))
import run_learned_gate as original

import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

parent, previous = original.parent, original.previous
read, save, digest, status = original.read, original.save, original.digest, original.status
ARMS = ("real_bold", "zero_bold")
OLD_MODELS = ("dmri", "original_evidence", "learned_real", "learned_zero")
MEASURES = original.MEASURES
SEED = 20261130
BOOTSTRAPS = 10000
MIN_GAIN = .01


@lru_cache(maxsize=1)
def torch_modules():
    return parent.source.language.bilateral.torch_modules()


def get_protocol(run):
    src = SOURCE / "protocol.json"
    before = read(src)
    assert before["side"] == "L" and len(before["subjects"]) == 200
    folds = []
    for fold in before["folds"]:
        n = fold["fold"]
        order = np.random.default_rng(SEED + n).permutation(sorted(fold["calibration"])).tolist()
        split = dict(fold, gate_fit=order[:24], threshold_fit=order[24:])
        roles = [split[k] for k in ("train", "gate_fit", "threshold_fit", "test")]
        assert list(map(len, roles)) == [128, 24, 8, 40]
        assert len(set().union(*roles)) == 200
        folds.append(split)
    assert sorted(s for f in folds for s in f["test"]) == sorted(before["subjects"])
    plan = dict(subjects=before["subjects"], classes=before["classes"], folds=folds,
                source_sha256=digest(src), base_binding=before["source_binding"],
                code_sha256=digest(Path(__file__)), gpus=0, cpu_workers=1,
                min_accuracy_gain=MIN_GAIN, bootstrap_replicates=BOOTSTRAPS,
                comparison="same frozen checksummed 20/30 checkpoints; original weighted gates versus "
                           "unweighted gates with zero and independently selected nonnegative thresholds",
                gate="unchanged feature definition and 16-unit MLP; unweighted three-class cross entropy, "
                     "fixed 20 epochs; temperature fitted on gate-fit subjects",
                threshold="maximize net corrections on 8 independent subjects, searching positive score cutoffs "
                          "including a no-op; ties prefer fewer modifications; choose separately for Real and Zero",
                primary="pooled out-of-fold per-streamline Accuracy; subject-cluster paired percentile "
                        "bootstrap within outer test folds; fold means and auxiliary metrics also reported")
    path = run / "protocol.json"
    if path.is_file():
        assert read(path) == plan
    else:
        save(path, plan)
    return plan, digest(path)


def pick_threshold(score, utility):
    """Search strict score cutoffs with tied scores accepted or rejected together."""
    positive = score > 0
    values, utility = score[positive], utility[positive]
    if not len(values):
        return dict(threshold=1., net=0, accepted=0)
    order = np.argsort(-values, kind="stable")
    values = values[order]
    boundary = np.r_[np.flatnonzero(values[:-1] != values[1:]) + 1, len(values)]
    net = np.r_[0, np.cumsum(utility[order])[boundary - 1]]
    best = int(net.argmax())
    if best == 0:
        return dict(threshold=1., net=0, accepted=0)
    n = int(boundary[best - 1])
    cutoff = float(values[n]) if n < len(values) else 0.
    assert int((values > cutoff).sum()) == n
    return dict(threshold=cutoff, net=int(net[best]), accepted=n)


def preflight(run, binding):
    path = run / "preflight.json"
    if path.is_file():
        assert read(path) == dict(passed=True, binding=binding)
        return
    rng = np.random.default_rng(SEED)
    for _ in range(30):
        score = rng.integers(-4, 5, 60) / 5
        u = rng.integers(-1, 2, len(score))
        best = pick_threshold(score, u)
        expected = max((u[score > t].sum(), -(score > t).sum())
                       for t in set(score[score > 0]) | {0., 1.})
        assert (best["net"], -best["accepted"]) == expected
        assert int(u[score > best["threshold"]].sum()) == best["net"]
    save(path, dict(passed=True, binding=binding))


def train_gate(torch, x, target, seed):
    assert len(x) == len(target) and len(target) > 0
    scaler = StandardScaler().fit(x)
    xx = torch.from_numpy(scaler.transform(x).astype(np.float32))
    y = torch.from_numpy(target.astype(np.int64))
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(xx.shape[1], 16), torch.nn.GELU(),
                                torch.nn.Linear(16, 3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    rng = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(20):
        total = 0.
        for batch in torch.randperm(len(y), generator=rng).split(512):
            loss = torch.nn.functional.cross_entropy(model(xx[batch]), y[batch])
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / len(y))
    return model.eval(), scaler, dict(loss=losses, outcomes=np.bincount(target, minlength=3).tolist())


def score_gate(torch, model, scaler, features, old, proposal):
    _, p = original.apply_meta(torch, model, scaler, features, old, proposal)
    return p[:, 1] - p[:, 2]


def frozen_checkpoint(folder, model, arm, plan, n, train_rows, torch):
    path = folder / arm
    marker = read(path / "complete.json")
    assert marker["binding"] == f"{plan['base_binding']}/fold_{n}/{arm}"
    assert len(marker["history"]) == original.EPOCHS[arm]
    assert all(h["rows"] == train_rows for h in marker["history"])
    weights = path / "weights.pt"
    assert digest(weights) == marker["weights_sha256"]
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval(), marker["weights_sha256"]


def fold_job(run, fold, source, plan, binding, geometry):
    n = fold["fold"]
    out = run / f"fold_{n}"
    out.mkdir(exist_ok=True)
    marker, held_path = out / "metrics.json", out / "held_out.npz"
    source_path = source / "held_out.npz"
    source_record = read(source / "metrics.json")
    assert source_record["binding"] == plan["source_sha256"]
    source_hash = digest(source_path)
    assert source_hash == source_record["prediction_sha256"]
    if marker.is_file():
        record = read(marker)
        assert record["binding"] == binding and record["source_prediction_sha256"] == source_hash
        assert record["prediction_sha256"] == digest(held_path)
        return record

    trainer, torch = torch_modules()
    ids = plan["subjects"]
    p = parent.Pool(torch, previous.SOURCE, ids, "L", geometry)
    train, fit, tune, held = [previous.take_rows(torch, p, ids, fold[role])
                              for role in ("train", "gate_fit", "threshold_fit", "test")]
    num_rows = [len(r) for r in (train, fit, tune, held)]
    assert sum(num_rows) == len(p.y)
    selection = torch.cat((fit, tune, held))
    base, geo_hash = frozen_checkpoint(source, trainer.original.Neighbor3DLogits(4, k=20),
                                      "dmri", plan, n, len(train), torch)
    z = torch.empty((len(p.y), 4))
    required = torch.zeros(len(p.y), dtype=torch.bool)
    required[selection] = True
    # Match the original geometry batch boundaries for numerical parity.
    batches = trainer.index_batches(torch.arange(len(p.y)))
    with torch.inference_mode():
        for batch_rows in batches:
            if required[batch_rows].any():
                z[batch_rows] = base(*p.dmri(batch_rows))
    zg = [z[rows].numpy() for rows in (fit, tune, held)]
    yf, yv = p.y[fit].numpy(), p.y[tune].numpy()
    temperature = previous.temperature(zg[0], yf)
    with np.load(source_path, allow_pickle=False) as archive:
        assert np.array_equal(archive["subject"], p.subject[held].numpy())
        assert np.array_equal(archive["rows"], p.rows[held].numpy())
        original_predictions = {k: archive[k] for k in (*OLD_MODELS, "original_zero")}
        old_labels = archive["labels"]
    check_prediction(zg[2], original_predictions["dmri"])

    support_model = original.train_support(p, train)
    functional = [original.support_probabilities(support_model, p, rows)
                  for rows in (fit, tune, held)]
    predictions = {k: original_predictions[k] for k in OLD_MODELS}
    diagnostics, oracle = {}, {}
    arrays = {}
    for arm, src_name in zip(ARMS, ("original_evidence", "original_zero")):
        model, weight_hash = frozen_checkpoint(source, parent.evidence(trainer, base),
                                               arm, plan, n, len(train), torch)
        def batch(indices):
            logits, xyz, wave = p.auxiliary(indices, z)
            return logits, xyz, wave if arm == "real_bold" else torch.zeros_like(wave)
        e = [trainer.inference(model.forward_cached, batch, rows).numpy()
             for rows in (fit, tune, held)]
        check_prediction(e[2], original_predictions[src_name])
        feat_support = functional if arm == "real_bold" else (None, None, None)
        feats = [original.features(g, pred, temperature, support)
                 for g, pred, support in zip(zg, e, feat_support)]
        x, old, new, _ = feats[0]
        changed = old != new
        target = np.where(new == yf, 1, np.where(old == yf, 2, 0))
        g, scaler, training = train_gate(torch, x[changed], target[changed], 42 + n)

        x, old, new, _ = feats[1]
        val_score = score_gate(torch, g, scaler, x, old, new)
        utility = (new == yv).astype(int) - (old == yv).astype(int)
        policy = pick_threshold(val_score, utility)
        diagnostics[arm] = dict(training=training, threshold_selection=policy,
                                threshold_rows=len(tune), fixed_zero_net=int(utility[val_score > 0].sum()),
                                evidence_sha256=weight_hash)
        model_path = out / f"{arm}_gate.pt"
        trainer.atomic_pt(model_path, dict(weights=g.state_dict(), mean=scaler.mean_.tolist(),
                                         std=scaler.scale_.tolist(), temperature=temperature, **policy))

        x, old, new, _ = feats[2]
        held_score = score_gate(torch, g, scaler, x, old, new)
        tag = "real" if arm == "real_bold" else "zero"
        for suffix, threshold in (("fixed", 0.), ("tuned", policy["threshold"])):
            accept = (new != old) & (held_score > threshold)
            predictions[f"accuracy_{tag}_{suffix}"] = np.where(
                accept[:, None], original_predictions[src_name], original_predictions["dmri"])
            arrays[f"accuracy_{tag}_{suffix}_accepted"] = accept
        arrays[f"{tag}_utility_score"] = held_score
        oracle[tag] = int(((old != old_labels) & (new == old_labels)).sum())

    y, subjects = p.y[held].numpy(), p.subject[held].numpy()
    assert np.array_equal(y, old_labels) and len(np.unique(subjects)) == 40
    base_y = predictions["dmri"].argmax(1)
    metrics = {name: original.metric(y, pred, subjects, base_y) for name, pred in predictions.items()}
    tmp = held_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, subject=subjects, rows=p.rows[held].numpy(), labels=y, **predictions, **arrays)
    tmp.replace(held_path)
    record = dict(fold=n, rows=len(y), models=metrics, binding=binding,
                  source_prediction_sha256=source_hash, prediction_sha256=digest(held_path),
                  backbone_sha256=geo_hash, temperature=temperature, diagnostics=diagnostics,
                  proposal_oracle_corrected=oracle, roles={k: fold[k] for k in ("gate_fit", "threshold_fit", "test")})
    save(marker, record)
    return record


def check_prediction(logits, probabilities):
    actual = softmax(logits, axis=1)
    assert np.array_equal(actual.argmax(1), probabilities.argmax(1))
    np.testing.assert_allclose(actual, probabilities, atol=1e-4, rtol=1e-4)


def summarize(run, records, binding):
    ordered = [records[n] for n in sorted(records)]
    names = tuple(ordered[0]["models"])
    pairs = (("accuracy_real_tuned", "dmri"), ("accuracy_real_tuned", "accuracy_zero_tuned"),
             ("accuracy_real_tuned", "learned_real"))
    pooled = np.zeros(1 + len(names), dtype=np.int64)
    paired = np.zeros((BOOTSTRAPS, len(pairs)))
    denominators = np.zeros(BOOTSTRAPS)
    seen = set()
    rng = np.random.default_rng(SEED)
    for record in ordered:
        path = run / f"fold_{record['fold']}" / "held_out.npz"
        assert record["prediction_sha256"] == digest(path)
        with np.load(path, allow_pickle=False) as a:
            unique, index = np.unique(a["subject"], return_inverse=True)
            assert len(unique) == 40 and not seen.intersection(unique)
            seen.update(unique)
            y = a["labels"]
            rows = np.bincount(index)
            correct = np.column_stack([np.bincount(index[a[k].argmax(1) == y], minlength=len(rows))
                                       for k in names])
        pooled += np.r_[rows.sum(), correct.sum(axis=0)]
        sample = rng.integers(0, len(rows), (BOOTSTRAPS, len(rows)))
        denominators += rows[sample].sum(axis=1)
        for i, (a, b) in enumerate(pairs):
            wins = correct[:, names.index(a)] - correct[:, names.index(b)]
            paired[:, i] += wins[sample].sum(axis=1)
    by_model = {}
    for i, name in enumerate(names):
        measures = {k: np.array([v["models"][name][k] for v in ordered]) for k in MEASURES}
        by_model[name] = dict(pooled_accuracy=float(pooled[i + 1] / pooled[0]),
                             fold_mean={k: float(v.mean()) for k, v in measures.items()},
                             fold_sd={k: float(v.std(ddof=1)) if len(v) > 1 else None
                                      for k, v in measures.items()},
                             **{k: sum(v["models"][name][k] for v in ordered) for k in ("corrected", "spoiled")})
    contrasts = {}
    for i, (a, b) in enumerate(pairs):
        contrasts[f"{a}_vs_{b}"] = dict(gain=by_model[a]["pooled_accuracy"] - by_model[b]["pooled_accuracy"],
                                      subject_bootstrap_ci95=np.quantile(paired[:, i] / denominators, [.025, .975]).tolist(),
                                      fold_gains=[f["models"][a]["accuracy"] - f["models"][b]["accuracy"] for f in ordered])
    complete = len(records) == 5
    result = dict(complete=complete, folds=ordered, n_rows=int(pooled[0]), n_subjects=len(seen),
                  models=by_model, accuracy_contrasts=contrasts,
                  proposal_oracle_accuracy_gain={k: sum(f["proposal_oracle_corrected"][k] for f in ordered)
                                                   / int(pooled[0]) for k in ("real", "zero")})
    save(run / "comparison_summary.json", result)
    if complete:
        assert seen == set(range(200))
        save(run / "ALL_5_FOLDS_COMPLETE.json",
             dict(complete=True, binding=binding, summary_sha256=digest(run / "comparison_summary.json")))


def main(run):
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            plan, binding = get_protocol(run)
            preflight(run, binding)
            geo = read(previous.SOURCE / "GEOMETRY_L_200_COMPLETE.json")
            assert geo["complete"] and set(geo["subjects"]) == set(plan["subjects"])
            records = {}
            while len(records) < 5:
                for fold in plan["folds"]:
                    n = fold["fold"]
                    upstream = SOURCE / f"fold_{n}"
                    if n in records or not (upstream / "metrics.json").is_file():
                        continue
                    status(run, "evaluating_accuracy_gate", fold=n, complete_folds=len(records))
                    records[n] = fold_job(run, fold, upstream, plan, binding, geo["subjects"])
                    summarize(run, records, binding)
                if len(records) == 5:
                    break
                upstream_status = read(SOURCE / "status.json")
                status(run, "waiting_for_shared_checkpoints", complete_folds=len(records),
                       source_phase=upstream_status["phase"],
                       pending=[f["fold"] for f in plan["folds"] if f["fold"] not in records])
                time.sleep(60)
            status(run, "complete", complete_folds=5)
        except Exception:
            status(run, "failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
