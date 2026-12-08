"""Run a ten-person radius pilot with two participants from each existing test fold."""

import numpy as np
from sklearn.metrics import roc_auc_score

from probe_radius import ARMS, DK, ENDS, GATE, RADII, digest, read, save, score_proposals, subject, support


def pilot(cache, output):
    gate_summary = read(GATE / "comparison_summary.json")
    gate_plan = read(GATE / "protocol.json")
    cache_protocol = cache / "protocol.json"
    cache_binding = digest(cache_protocol)
    assert read(cache_protocol)["plan_sha256"] == digest(GATE / "protocol.json")
    known = read(DK / "BOLD_200_COMPLETE.json")
    selected = {fold["fold"]: sorted(fold["test"])[:2] for fold in gate_plan["folds"]}
    cohort = [sid for ids in selected.values() for sid in ids]
    assert len(cohort) == len(set(cohort)) == 10
    arrays = {}
    waves, local, offset = [], [], 0
    for sid in cohort:
        record = subject(cache, sid, known["records"][sid], cache_binding)
        path = cache / "features" / f"{sid}.npz"
        assert digest(path) == record["sha256"]
        with np.load(path, allow_pickle=False) as z:
            waves.append(z["wave"])
            local.append(z["local"])
            arrays[sid] = dict(labels=z["labels"], rows=z["rows"], pair=z["pair"] + offset,
                               counts=z["counts"])
        offset += len(waves[-1])
    waves = np.concatenate(waves)
    local = np.concatenate(local)
    counts = np.concatenate([arrays[sid]["counts"] for sid in cohort])
    subject_ids = {s: i for i, s in enumerate(gate_plan["subjects"])}
    result = dict(complete=False, subject_count=10, selected=selected,
                  rows=sum(len(arrays[s]["labels"]) for s in cohort),
                  radius_mm=list(RADII), median_vertices=np.median(counts, axis=0).tolist(),
                  gate_summary_sha256=digest(GATE / "comparison_summary.json"), folds=[])
    for fold, test in selected.items():
        train = [s for s in cohort if s not in test]
        assert len(train) == 8
        marker = next(d for d in gate_summary["folds"] if d["fold"] == fold)
        path = GATE / f"fold_{fold}/held_out.npz"
        assert marker["prediction_sha256"] == digest(path)
        with np.load(path, allow_pickle=False) as z:
            groups = z["subject"]
            chosen = np.concatenate([np.flatnonzero(groups == subject_ids[s]) for s in test])
            truth = z["labels"][chosen]
            assert np.array_equal(truth, np.concatenate([arrays[s]["labels"] for s in test]))
            assert np.array_equal(z["rows"][chosen], np.concatenate([arrays[s]["rows"] for s in test]))
            dmri = z["dmri"][chosen].argmax(1)
            evidence = z["original_evidence"][chosen].argmax(1)
        train_labels = np.concatenate([arrays[s]["labels"] for s in train])
        train_pairs = np.concatenate([arrays[s]["pair"] for s in train])
        test_pairs = np.concatenate([arrays[s]["pair"] for s in test])
        entry = {"fold": fold, "test_subjects": test}
        for end, label in enumerate(ENDS):
            bit = 1 << end
            target = (truth & bit) > 0
            old, new = ((x & bit) > 0 for x in (dmri, evidence))
            trained_label = (train_labels & bit) > 0
            train_rows = np.arange(len(train_labels))
            stats = {}
            for radius, name in enumerate(ARMS):
                prob = support(train_rows, waves, local, train_pairs[:, end],
                               trained_label, radius)[test_pairs[:, end]]
                stats[name] = dict(hit_auc=float(roc_auc_score(target, prob)),
                                   proposals=score_proposals(target, old, new, prob))
            entry[label] = stats
        result["folds"].append(entry)
        print("fold", fold, "complete", flush=True)
    result["summary"] = {}
    for end in ENDS:
        result["summary"][end] = {}
        for name in ARMS:
            stats = [entry[end][name] for entry in result["folds"]]
            result["summary"][end][name] = dict(
                hit_auc=float(np.mean([x["hit_auc"] for x in stats])),
                proposal_auc=float(np.mean([x["proposals"]["auc"] for x in stats])),
                **{key: sum(x["proposals"][key] for x in stats) for key in
                   ("n_candidates", "accepted_top20", "corrected", "harmed", "net")})
    result["complete"] = True
    save(output / "comparison_summary.json", result)
    print(result["summary"], flush=True)


if __name__ == "__main__":
    import fcntl
    from pathlib import Path
    import sys

    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot(Path(sys.argv[1]), output)
