"""Compare matched-budget Broca correction with and without frontal BOLD."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import argparse
import fcntl
from pathlib import Path
import sys
from time import sleep
import traceback

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/data01/zixi/ISBI/result")
BOLD = ROOT / "chcp_af_broca_bold_endpoints200_20261128"
PHASE = ROOT / "chcp_af_broca_temperature_phase1_20261128"
sys.path.insert(0, str(PHASE / "code"))
import phase1

source = phase1.original
SOURCE = phase1.SOURCE
read, save, digest = source.read, source.save, source.digest
ARMS = ("xyz_confidence", "xyz_confidence_frontal_bold")
BUDGETS = (5, 10, 20, 40)
PRIMARY_BUDGET = 10
CONF_MAX = .80
OPTIONS = dict(max_iter=100, max_leaf_nodes=15, min_samples_leaf=100,
               learning_rate=.08, l2_regularization=1., early_stopping=False, random_state=42)


def verify_summary(folder):
    marker = read(folder / "ALL_5_FOLDS_COMPLETE.json")
    path = folder / "comparison_summary.json"
    assert marker["complete"] and marker["summary_sha256"] == digest(path)
    report = read(path)
    assert report["complete"] and sorted(x["fold"] for x in report["folds"]) == [1, 2, 3, 4, 5]
    return report


def configure(run):
    verify_summary(PHASE)
    upstream = read(PHASE / "protocol.json")
    bold = read(BOLD / "protocol.json")
    manifest = SOURCE / "inputs_verified.json"
    proof = read(manifest)
    ids = upstream["subjects"]
    assert len(ids) == len(set(ids)) == 200 and ids == bold["subjects"]
    assert proof["complete"] and digest(manifest) == upstream["manifest_sha256"]
    assert set(ids) == set(proof["subjects"]) and bold["input_shape"] == [2, 36]
    assert len(upstream["folds"]) == len(bold["folds"]) == 5
    for f, bf in zip(upstream["folds"], bold["folds"]):
        assert f["fold"] == bf["fold"] and f["test_subjects"] == bf["test_subjects"]
        base, cal, held = (set(f[k + "_subjects"]) for k in ("backbone", "calibration", "test"))
        assert list(map(len, (base, cal, held))) == [128, 32, 40]
        assert base | cal | held == set(ids)
        assert base | cal == set(bf["train_subjects"])
    assert sorted(s for f in upstream["folds"] for s in f["test_subjects"]) == sorted(ids)
    pinned = (Path(__file__), Path(phase1.__file__), Path(source.__file__), manifest,
              PHASE / "protocol.json", BOLD / "protocol.json")
    plan = dict(subjects=ids, folds=upstream["folds"], gpus=0, arms=list(ARMS),
                confidence_below=CONF_MAX, budget_percent_of_eligible=list(BUDGETS),
                primary_budget_percent_of_eligible=PRIMARY_BUDGET, ranker=OPTIONS,
                features="XYZ of both endpoints, dMRI predicted class and calibrated P(Broca)."
                         " The BOLD arm adds the frontal endpoint Story18 and Math18 values.",
                eligibility="calibrated probability of the predicted class < 0.80 in both train and test",
                selection="rank estimated dMRI error probability in each held-out fold."
                          " Flip exactly floor(eligible rows × budget/100) per arm. Stable ties by row ID.",
                training="per fold, frozen dMRI fit on 128; rankers fit on the other 32."
                         " Temperature is reused from those 32. The 40 holdout labels are used only for scoring.",
                uncertainty="paired, stratified resampling of 40 subjects within each fold;"
                            " conditional on held-out predictions and locked intervention rules",
                upstream_hashes={str(p): digest(p) for p in pinned})
    cfg = run / "protocol.json"
    if cfg.exists():
        assert read(cfg) == plan
    else:
        save(cfg, plan)
    return plan, proof, digest(cfg)


def check_source(ids, proof):
    paths = [SOURCE / "inputs" / sid / "features.npz" for sid in ids]
    for sid, path in zip(ids, paths):
        assert digest(path) == proof["subjects"][sid]["sha256"], sid
    return paths


def read_inputs(paths, groups):
    chunks = []
    for path, g in zip(paths, groups):
        with np.load(path, allow_pickle=False) as z:
            bold, y, ids, side, geom = (z[k] for k in
                ("bold", "label", "source_streamline", "frontal_side", "geometry"))
        ends = np.column_stack((side, 1 - side)) * 24
        coords = geom[ids[:, None], ends].reshape(-1, 6) / np.float32(100)
        assert bold.shape == (len(y), 2, 36) and len(coords) == len(ids) == len(y)
        assert np.isfinite(bold).all() and np.isfinite(coords).all()
        chunks.append((coords, bold[:, 0], y, np.full(len(y), g, np.int32)))
    return tuple(np.concatenate(col) for col in zip(*chunks))


def dmri_checkpoint(fold):
    folder = PHASE / f"fold_{fold['fold']}"
    weights = folder / "dmri/weights.pt"
    checkpoint = read(folder / "dmri/complete.json")
    t = read(folder / "temperature.json")
    binding = digest(PHASE / "protocol.json") + f"/fold_{fold['fold']}"
    assert t["binding"] == binding and t["fit_subjects"] == fold["calibration_subjects"]
    assert checkpoint["binding"] == binding + "/dmri" and len(checkpoint["history"]) == 30
    assert digest(weights) == checkpoint["weights_sha256"]
    assert np.isfinite(t["temperature"]) and t["temperature"] > 0
    return weights, t["temperature"]


def inference(trainer, weights, pool, rows):
    torch = trainer.torch
    net = trainer.original.Neighbor3DLogits(2, k=20)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval()
    return trainer.inference(net, pool.dmri, rows).numpy()


def features(coords, bold, calibrated):
    margin = phase1.binary_margin(calibrated)
    confidence = expit(np.abs(margin))
    geometry_pred = np.argmax(calibrated, axis=1)
    signed = expit(margin)
    # Use the predicted class as well, to preserve the original tie decision.
    base = np.column_stack((coords, signed, geometry_pred)).astype(np.float32)
    return (base, np.column_stack((base, bold))), (confidence < CONF_MAX), geometry_pred


def intervention(scores, row_ids, budget):
    count = len(scores) * budget // 100
    order = np.lexsort((row_ids, -scores))
    selected = np.zeros(len(scores), dtype=bool)
    selected[order[:count]] = True
    return selected


def preflight(run, trainer, plan, proof, binding):
    stamp = run / "preflight.json"
    if stamp.exists():
        assert read(stamp)["binding"] == binding and read(stamp)["passed"]
        return
    torch = trainer.torch
    fold = plan["folds"][0]
    ids = fold["calibration_subjects"][:2]
    paths = check_source(ids, proof)
    weights, temperature = dmri_checkpoint(fold)
    coords, wave, y, _ = read_inputs(paths, (0, 1))
    pool = source.Pool(torch, paths)
    np.testing.assert_array_equal(y, pool.y.numpy())
    np.testing.assert_array_equal(wave, pool.b[:, 0].numpy())
    np.testing.assert_array_equal(coords, pool.coords.numpy())
    z = inference(trainer, weights, pool, torch.arange(len(y))) / temperature
    x, mask, pred = features(coords, wave, z)
    assert [a.shape[1] for a in x] == [8, 44] and mask.sum() > 100
    errors = (y != pred)[mask]
    assert np.unique(errors).size == 2
    for a in x:
        m = HistGradientBoostingClassifier(**OPTIONS).fit(a[mask], errors)
        p = m.predict_proba(a[mask])[:, 1]
        assert np.isfinite(p).all()
        assert intervention(p, np.flatnonzero(mask), PRIMARY_BUDGET).sum() == len(p) // 10
    save(stamp, dict(passed=True, binding=binding, calibration_subjects=ids, eligible_rows=int(mask.sum())))


def aligned_holdout(fold, y, subject):
    n = fold["fold"]
    paths = [root / f"fold_{n}/held_out.npz" for root in (PHASE, BOLD)]
    for p in paths:
        assert digest(p) == read(p.parent / "metrics.json")["prediction_sha256"]
    with np.load(paths[0], allow_pickle=False) as g, np.load(paths[1], allow_pickle=False) as b:
        for key in ("labels", "subject", "rows"):
            np.testing.assert_array_equal(g[key], b[key])
        np.testing.assert_array_equal(g["labels"], y)
        np.testing.assert_array_equal(g["subject"], subject)
        return g["dmri_temperature"], g["rows"], [digest(p) for p in paths]


def run_fold(run, trainer, plan, proof, fold, binding):
    n = fold["fold"]
    folder = run / f"fold_{n}"
    folder.mkdir(exist_ok=True)
    marker, output = folder / "metrics.json", folder / "held_out.npz"
    ids = plan["subjects"]
    held = [s for s in ids if s in fold["test_subjects"]]
    coords, wave, y, subject = read_inputs(check_source(held, proof), [ids.index(s) for s in held])
    z, rows, hashes = aligned_holdout(fold, y, subject)
    weights, temperature = dmri_checkpoint(fold)
    binding += f"/fold_{n}/" + "/".join([digest(weights), *hashes])
    if marker.exists():
        result = read(marker)
        assert result["binding"] == binding and result["held_out_sha256"] == digest(output)
        return result
    tx, eligible, pred = features(coords, wave, z)

    torch = trainer.torch
    training = [s for s in ids if s in fold["calibration_subjects"]]
    pool = source.Pool(torch, check_source(training, proof))
    traw = inference(trainer, weights, pool, torch.arange(len(pool.y))) / temperature
    x, train_eligible, train_pred = features(pool.coords.numpy(), pool.b[:, 0].numpy(), traw)
    train_error = (pool.y.numpy() != train_pred)[train_eligible]
    errors = (y != pred)[eligible]
    assert np.unique(train_error).size == np.unique(errors).size == 2
    arrays = dict(rows=rows, labels=y, subject=subject, eligible=eligible, dmri_label=pred)
    report = {}
    for arm, a, t in zip(ARMS, x, tx):
        model = HistGradientBoostingClassifier(**OPTIONS).fit(a[train_eligible], train_error)
        p = model.predict_proba(t[eligible])[:, 1]
        arrays[arm] = p
        report[arm] = dict(auroc=float(roc_auc_score(errors, p)),
                           average_precision=float(average_precision_score(errors, p)))
        for budget in BUDGETS:
            flips = intervention(p, rows[eligible], budget)
            corrected = int((flips & errors).sum())
            spoiled = int((flips & ~errors).sum())
            report[arm][str(budget)] = dict(corrected=corrected, spoiled=spoiled, net=corrected-spoiled,
                                           interventions=corrected+spoiled)
    tmp = output.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(output)
    result = dict(fold=n, binding=binding, held_out_sha256=digest(output), test_rows=len(y),
                  test_eligible=int(eligible.sum()), test_errors=int(errors.sum()),
                  train_eligible=int(train_eligible.sum()), arms=report)
    save(marker, result)
    print("Fold finished:", n, report, flush=True)
    return result


def summarize(run, records, total_rows):
    sums = {}
    for budget in map(str, BUDGETS):
        totals = {a:{k:sum(r["arms"][a][budget][k] for r in records)
                    for k in ("corrected", "spoiled", "net", "interventions")} for a in ARMS}
        assert totals[ARMS[0]]["interventions"] == totals[ARMS[1]]["interventions"]
        delta = {k:totals[ARMS[1]][k]-totals[ARMS[0]][k] for k in ("corrected","spoiled","net")}
        sums[budget] = dict(**totals, bold_minus_control=delta)
    complete = len(records) == 5
    report = dict(complete=complete, folds=records, budgets=sums,
                  test_rows=sum(r["test_rows"] for r in records),
                  test_eligible=sum(r["test_eligible"] for r in records),
                  test_errors_in_eligible=sum(r["test_errors"] for r in records))
    if complete:
        rng = np.random.default_rng(42)
        samples = {str(k):np.zeros((3, 5000)) for k in BUDGETS}
        all_rows = []
        all_subjects = []
        for f in records:
            with np.load(run / f"fold_{f['fold']}/held_out.npz", allow_pickle=False) as data:
                m = data["eligible"]
                all_rows.append(data["rows"])
                subjects, row_group = np.unique(data["subject"], return_inverse=True)
                group = row_group[m]
                all_subjects.extend(subjects.tolist())
                wrong = (data["dmri_label"] != data["labels"])[m]
                draws = rng.integers(len(subjects), size=(5000, len(subjects)))
                for budget in BUDGETS:
                    q = [intervention(data[a], data["rows"][m], budget).astype(int) for a in ARMS]
                    change = q[1]-q[0]
                    for i, sign in enumerate((wrong, ~wrong, 2*wrong.astype(int)-1)):
                        subject_delta = np.bincount(group, weights=sign*change, minlength=len(subjects))
                        samples[str(budget)][i] += subject_delta[draws].sum(axis=1)
        assert len(all_subjects) == len(set(all_subjects)) == 200
        assert np.array_equal(np.sort(np.concatenate(all_rows)), np.arange(total_rows))
        for budget, sample in samples.items():
            sums[budget]["bold_minus_control_ci95_subject_bootstrap"] = {
                k:np.quantile(v, [.025,.975]).tolist()
                for k,v in zip(("corrected","spoiled","net"),sample)}
    p = run / "comparison_summary.json"
    save(p, report)
    if complete:
        save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, summary_sha256=digest(p)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    run = ap.parse_args().run.resolve()
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / "ALL_5_FOLDS_COMPLETE.json").exists():
            verify_summary(run)
            return
        try:
            source.status(run, "preflight")
            plan, proof, binding = configure(run)
            trainer, _ = source.language.bilateral.torch_modules()
            preflight(run, trainer, plan, proof, binding)
            previous = None
            while not (BOLD / "ALL_5_FOLDS_COMPLETE.json").exists():
                current = read(BOLD / "workflow_status.json")
                if current["phase"] == "failed":
                    raise RuntimeError("BOLD-only upstream failed")
                state = (current.get("active_fold"), current["completed_folds"])
                if state != previous:
                    source.status(run, "waiting_for_bold_only", upstream_active_fold=state[0],
                                  upstream_completed_folds=state[1])
                    previous = state
                sleep(45)
            upstream = verify_summary(BOLD)
            assert upstream["held_subjects"] == 200 and upstream["held_rows"] == sum(proof["counts"])
            records = []
            for f in plan["folds"]:
                source.status(run, "running", active_fold=f["fold"], completed_folds=len(records))
                records.append(run_fold(run, trainer, plan, proof, f, binding))
                summarize(run, records, sum(proof["counts"]))
            source.status(run, "complete", completed_folds=5)
        except Exception:
            source.status(run, "failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
