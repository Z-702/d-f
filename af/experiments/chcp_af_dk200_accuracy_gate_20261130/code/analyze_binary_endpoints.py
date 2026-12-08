"""Audit binary endpoint decisions made by the completed four-class Accuracy Gate."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


MODELS = ("dmri", "original_evidence", "accuracy_zero_tuned", "accuracy_real_tuned")
REGIONS = {"Broca": 1, "pSTG": 2}
OUTCOMES = ("tn", "fp", "fn", "tp")


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rates(counts):
    tn, fp, fn, tp = np.moveaxis(counts, -1, 0)
    return dict(accuracy=(tn + tp) / (tn + fp + fn + tp),
                recall=tp / (tp + fn), precision=tp / (tp + fp),
                fnr=fn / (fn + tp), f1=2 * tp / (2 * tp + fp + fn))


def proposal_stats(mask, accepted, utility, score):
    chosen = mask & accepted
    helpful = utility > 0
    harmful = utility < 0
    return dict(proposals=int(mask.sum()), accepted=int(chosen.sum()),
                helpful_proposals=int((mask & helpful).sum()),
                harmful_proposals=int((mask & harmful).sum()),
                accepted_helpful=int((chosen & helpful).sum()),
                accepted_harmful=int((chosen & harmful).sum()),
                median_score=float(np.median(score[mask])))


def analyze(run):
    path = run / "comparison_summary.json"
    complete = read_json(run / "ALL_5_FOLDS_COMPLETE.json")
    summary = read_json(path)
    assert complete["complete"] and complete["summary_sha256"] == sha256(path)
    assert len(summary["folds"]) == 5 and summary["n_subjects"] == 200
    per_subject = []
    decisions = []
    global_decisions = []
    seen = set()
    for fold in summary["folds"]:
        source = run / f"fold_{fold['fold']}" / "held_out.npz"
        assert fold["prediction_sha256"] == sha256(source)
        with np.load(source, allow_pickle=False) as z:
            subjects, subject = np.unique(z["subject"], return_inverse=True)
            y = z["labels"]
            predictions = {m: z[m].argmax(1) for m in MODELS}
            accepted = z["accuracy_real_tuned_accepted"].astype(bool)
            score = z["real_utility_score"]
        assert len(subjects) == 40 and not (seen & set(subjects))
        seen.update(subjects)
        old, candidate, real = (predictions[m] for m in (MODELS[0], MODELS[1], MODELS[-1]))
        assert np.array_equal(real, np.where(accepted, candidate, old))
        # Refuse to mix cohorts, folds, model families, or hold-out geometries.
        by_region = {}
        for region, bit in REGIONS.items():
            truth = (y & bit) != 0
            base = (old & bit) != 0
            proposed = (candidate & bit) != 0
            matrix = {}
            for model, pred in predictions.items():
                hit = (pred & bit) != 0
                cell = 2 * truth + hit
                matrix[model] = np.bincount(4 * subject + cell, minlength=160).reshape(40, 4)
            by_region[region] = matrix
            utility = (proposed == truth).astype(int) - (base == truth).astype(int)
            decisions.append((region, ~base & proposed, base & ~proposed, accepted, utility, score))
        per_subject.append(by_region)
        frontal = ((old ^ candidate) & REGIONS["Broca"]) != 0
        posterior = ((old ^ candidate) & REGIONS["pSTG"]) != 0
        utility = (candidate == y).astype(int) - (old == y).astype(int)
        global_decisions.append((frontal & ~posterior, posterior & ~frontal,
                                 frontal & posterior, accepted, utility, score))
    assert len(seen) == 200
    # Resample forty subjects within each fold using the same draws for all models.
    rng = np.random.default_rng(20261203)
    draw = rng.integers(40, size=(10000, 5, 40))
    fold_index = np.arange(5)[None, :, None]
    report = dict(subjects=200, rows=summary["n_rows"], regions={})
    for name in REGIONS:
        stats = dict(models={}, comparisons={}, decisions={})
        full, simulated = {}, {}
        for model in MODELS:
            block = np.stack([f[name][model] for f in per_subject])
            folds = rates(block.sum(1))
            counts = block.sum((0, 1))
            assert int(counts.sum()) == summary["n_rows"]
            full[model] = rates(counts)
            simulated[model] = rates(block[fold_index, draw].sum((1, 2)))
            stats["models"][model] = dict(
                pooled_counts=dict(zip(OUTCOMES, counts.tolist())),
                fold_mean={k: float(v.mean()) for k, v in folds.items()},
                fold_sd={k: float(v.std(ddof=1)) for k, v in folds.items()})
        real = MODELS[-1]
        for other in MODELS[:-1]:
            stats["comparisons"][other] = {
                k: dict(delta=float(full[real][k] - full[other][k]),
                        ci95=np.quantile(simulated[real][k]-simulated[other][k], [.025, .975]).tolist())
                for k in ("accuracy", "recall")}
        add, drop, accept, utility, score = map(
            np.concatenate, zip(*(row[1:] for row in decisions if row[0] == name)))
        stats["decisions"]["add_hit"] = proposal_stats(add, accept, utility, score)
        stats["decisions"]["drop_hit"] = proposal_stats(drop, accept, utility, score)
        report["regions"][name] = stats
    front, post, both, accept, utility, score = map(np.concatenate, zip(*global_decisions))
    report["four_class_decisions"] = {
        name: proposal_stats(mask, accept, utility, score)
        for name, mask in (("frontal_only", front), ("posterior_only", post), ("both", both))}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run), indent=2))
