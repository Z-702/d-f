"""Compare dual, distal and frontal endpoint features for fixed-budget AF correction."""
import argparse
import fcntl
from pathlib import Path
import sys
from time import sleep
import traceback

ROOT = Path("/data01/zixi/ISBI/result")
PREVIOUS = ROOT / "chcp_af_broca_bold_correction200_20261129/code"
sys.path.insert(0, str(PREVIOUS))
import run_bold_correction as shared

import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

BOLD, PHASE, SOURCE = shared.BOLD, shared.PHASE, shared.SOURCE
phase1, source = shared.phase1, shared.source
read, save, digest = shared.read, shared.save, shared.digest
ARMS = {"A_bilateral": (0, 1), "B_distal": (1,), "C_frontal": (0,)}
PAIRS = (("A_bilateral", "B_distal"), ("A_bilateral", "C_frontal"), ("B_distal", "C_frontal"))
BUDGETS = shared.BUDGETS
SHAPE_OPTIONS = dict(shared.OPTIONS, max_iter=60, max_bins=63, max_leaf_nodes=23)
LOCAL_POINTS = 8


def configure(run):
    shared.verify_summary(PHASE)
    upstream, bold = [read(root / "protocol.json") for root in (PHASE, BOLD)]
    manifest = SOURCE / "inputs_verified.json"
    proof = read(manifest)
    ids = upstream["subjects"]
    assert len(ids) == len(set(ids)) == 200 and ids == bold["subjects"]
    assert digest(manifest) == upstream["manifest_sha256"] and proof["complete"]
    assert set(ids) == set(proof["subjects"]) and bold["input_shape"] == [2, 36]
    assert len(upstream["folds"]) == len(bold["folds"]) == 5
    for f, bf in zip(upstream["folds"], bold["folds"]):
        b, c, t = [set(f[k + "_subjects"]) for k in ("backbone", "calibration", "test")]
        assert [len(b), len(c), len(t)] == [128, 32, 40] and b | c | t == set(ids)
        assert f["fold"] == bf["fold"] and f["test_subjects"] == bf["test_subjects"]
        assert b | c == set(bf["train_subjects"])
    assert sorted(s for f in upstream["folds"] for s in f["test_subjects"]) == sorted(ids)
    files = [Path(__file__), Path(shared.__file__), Path(phase1.__file__), Path(source.__file__),
             manifest, PHASE / "protocol.json", BOLD / "protocol.json"]
    plan = dict(subjects=ids, folds=upstream["folds"], gpus=0,
                arms={arm:list(ends) for arm,ends in ARMS.items()},
                feature_per_end="XYZ + calibrated endpoint-local dMRI P(Broca) + frontal or distal Language AP Story18/Math18",
                endpoints="slot0=labelled frontal; slot1=stored opposite AF endpoint, without temporal ROI restriction",
                local_geometry="first 8 of 25 existing resampled points starting from that endpoint,"
                               " subtract the endpoint XYZ before flattening the other 7 vectors",
                confidence_model=SHAPE_OPTIONS, correction_ranker=shared.OPTIONS,
                split="128 for each endpoint classifier, 32 for endpoint temperature and correction rankers,"
                      " 40 only for paired evaluation",
                confidence_below=shared.CONF_MAX, budget_percent_of_eligible=list(BUDGETS),
                primary_budget_percent_of_eligible=shared.PRIMARY_BUDGET,
                intervention="common frozen whole-tract dMRI for eligibility and the prediction being corrected."
                             " Rank estimated error within each eligible test fold, break ties by stable row ID,"
                             " and flip exactly floor(budget * eligible count/100) per arm.",
                upstream_hashes={str(p):digest(p) for p in files})
    path = run / "protocol.json"
    if path.is_file():
        assert read(path) == plan
    else:
        save(path, plan)
    return plan, proof, digest(path)


def load_subjects(plan, ids, proof, input_role):
    chunks = []
    subject_index = {s:i for i,s in enumerate(plan["subjects"])}
    for sid, path in zip(ids, shared.check_source(ids, proof)):
        with np.load(path, allow_pickle=False) as z:
            y = z["label"]
            end = z["frontal_side"].astype(int)
            rows = z["source_streamline"]
            geometry = z["geometry"][rows]
            indices = end[:, None] * 24 + (1 - 2*end[:, None])*np.arange(LOCAL_POINTS)
            rr = np.arange(len(rows))[:, None]
            ends = np.stack((geometry[rr,indices], geometry[rr,24-indices]), axis=1)
            relative = (ends[:,:,1:] - ends[:,:,:1]).reshape(len(rows),2,-1) / np.float32(100)
            assert ends.shape == (len(y),2,LOCAL_POINTS,3)
            assert np.isfinite(relative).all()
            if input_role == "backbone":
                chunks.append((relative,y))
            else:
                bold = z["bold"]
                assert bold.shape == (len(y),2,36) and np.isfinite(bold).all()
                chunks.append((relative,ends[:,:,0]/np.float32(100),bold,y,
                               np.full(len(y),subject_index[sid],np.int32)))
    return tuple(np.concatenate(col) for col in zip(*chunks))


def local_features(backbone, cal, held):
    relative, y = backbone
    outputs = [[], []]
    diagnostics = []
    for i in (0, 1):
        model = HistGradientBoostingClassifier(**SHAPE_OPTIONS).fit(relative[:,i],y)
        logits = []
        for case in (cal,held):
            p = model.predict_proba(case[0][:,i])[:,1]
            margin = logit(np.clip(p, 1e-7, 1-1e-7))
            logits.append(np.column_stack((np.zeros_like(margin),margin)))
        t = phase1.fit_temperature(logits[0],cal[3])["temperature"]
        for result,case,raw in zip(outputs,(cal,held),logits):
            probability = expit(raw[:,1] / t).astype(np.float32)
            result.append(np.column_stack((case[1][:,i], probability, case[2][:,i])))
        diagnostics.append(dict(endpoint=i,temperature=t,
            calibration_auc=float(roc_auc_score(cal[3],logits[0][:,1]))))
    return outputs, diagnostics


def rank(cal_features, held_features, cal_errors):
    scores = {}
    for arm, ends in ARMS.items():
        x, xheld = [np.concatenate([feats[i] for i in ends], axis=1)
                   for feats in (cal_features,held_features)]
        assert x.shape[1] == xheld.shape[1] == 40*len(ends)
        model = HistGradientBoostingClassifier(**shared.OPTIONS).fit(x,cal_errors)
        scores[arm] = model.predict_proba(xheld)[:,1]
        assert np.isfinite(scores[arm]).all()
    return scores


def cal_predictions(trainer, fold, proof, ids, cal):
    torch = trainer.torch
    weights, t = shared.dmri_checkpoint(fold)
    pool = source.Pool(torch, shared.check_source(ids, proof))
    np.testing.assert_array_equal(cal[3],pool.y.numpy())
    np.testing.assert_array_equal(cal[1].reshape(-1,6),pool.coords.numpy())
    np.testing.assert_array_equal(cal[2],pool.b.numpy())
    z = shared.inference(trainer,weights,pool,torch.arange(len(pool.y)))/t
    return z, weights


def eligible(z):
    margin = phase1.binary_margin(z)
    return expit(np.abs(margin)) < shared.CONF_MAX


def preflight(run, trainer, plan, proof, binding):
    p = run / "preflight.json"
    if p.is_file():
        assert read(p)["binding"] == binding and read(p)["passed"]
        return
    f = plan["folds"][0]
    b = f["backbone_subjects"][:2]
    c = f["calibration_subjects"][:2]
    backbone = load_subjects(plan,b,proof,"backbone")
    cal = load_subjects(plan,c,proof,"calibration")
    z,_ = cal_predictions(trainer,f,proof,c,cal)
    m = eligible(z)
    e = (z.argmax(1) != cal[3])[m]
    features,_ = local_features(backbone,cal,cal)
    score = rank([x[m] for x in features[0]], [x[m] for x in features[1]], e)
    for a in score:
        assert np.isfinite(score[a]).all()
        assert shared.intervention(score[a],np.flatnonzero(m),10).sum() == int(m.sum())//10
    save(p,dict(passed=True,binding=binding,backbone_subjects=b,calibration_subjects=c,
                eligible=int(m.sum()),arms=list(ARMS)))


def fold_result(run, trainer, plan, proof, f, binding):
    n = f["fold"]
    folder = run / f"fold_{n}"
    folder.mkdir(exist_ok=True)
    marker, output = folder / "metrics.json", folder / "held_out.npz"
    splits = [[sid for sid in plan["subjects"] if sid in f[k+"_subjects"]]
              for k in ("backbone","calibration","test")]
    held = load_subjects(plan,splits[2],proof,"test")
    z, rows, hashes = shared.aligned_holdout(f,held[3],held[4])
    weights,_ = shared.dmri_checkpoint(f)
    binding += f"/fold_{n}/" + "/".join([digest(weights),*hashes])
    if marker.is_file():
        result = read(marker)
        assert result["binding"] == binding and result["held_out_sha256"] == digest(output)
        return result
    backbone = load_subjects(plan,splits[0],proof,"backbone")
    cal = load_subjects(plan,splits[1],proof,"calibration")
    zcal,_ = cal_predictions(trainer,f,proof,splits[1],cal)
    m, mc = eligible(z), eligible(zcal)
    pred = z.argmax(1)
    wrong = (pred != held[3])[m]
    train_errors = (zcal.argmax(1) != cal[3])[mc]
    (xc,xt), diagnostic = local_features(backbone,cal,held)
    scores = rank([x[mc] for x in xc], [x[m] for x in xt], train_errors)
    records = {}
    for arm,p in scores.items():
        results = dict(auroc=float(roc_auc_score(wrong,p)),
                       average_precision=float(average_precision_score(wrong,p)))
        for budget in BUDGETS:
            chosen = shared.intervention(p,rows[m],budget)
            correct = int((chosen & wrong).sum())
            spoiled = int((chosen & ~wrong).sum())
            results[str(budget)] = dict(corrected=correct,spoiled=spoiled,net=correct-spoiled,
                                        interventions=correct+spoiled)
        records[arm] = results
    tmp = output.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,rows=rows,subject=held[4],labels=held[3],dmri_label=pred,eligible=m,**scores)
    tmp.replace(output)
    report = dict(fold=n,binding=binding,test_rows=len(rows),test_subjects=40,
                  eligible=int(m.sum()),errors=int(wrong.sum()),endpoint_classifiers=diagnostic,
                  arms=records,held_out_sha256=digest(output))
    save(marker,report)
    print("Completed fold",n,records,flush=True)
    return report


def summarize(run, records, total):
    count_keys = ("corrected","spoiled","net","interventions")
    budgets = {}
    for k in map(str,BUDGETS):
        arms = {a:{m:sum(r["arms"][a][k][m] for r in records) for m in count_keys} for a in ARMS}
        assert len({v["interventions"] for v in arms.values()}) == 1
        deltas = {f"{a}_minus_{b}":{m:arms[a][m]-arms[b][m] for m in count_keys[:-1]}
                  for a,b in PAIRS}
        budgets[k] = dict(arms=arms,paired_deltas=deltas)
    report = dict(complete=len(records)==5,folds=records,held_subjects=40*len(records),
                  held_rows=sum(f["test_rows"] for f in records),eligible=sum(f["eligible"] for f in records),
                  errors_in_eligible=sum(f["errors"] for f in records),budgets=budgets)
    if report["complete"]:
        rows, subjects = [], []
        for f in records:
            with np.load(run/f"fold_{f['fold']}/held_out.npz",allow_pickle=False) as z:
                rows.extend(z["rows"])
                subjects.extend(np.unique(z["subject"]))
        assert len(subjects)==len(set(subjects))==200
        assert np.array_equal(np.sort(rows),np.arange(total))
    p = run / "comparison_summary.json"
    save(p,report)
    if report["complete"]:
        save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,summary_sha256=digest(p)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    run = parser.parse_args().run.resolve()
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"ALL_5_FOLDS_COMPLETE.json").exists():
            shared.verify_summary(run)
            return
        try:
            source.status(run,"preflight")
            plan, proof, binding = configure(run)
            trainer,_ = source.language.bilateral.torch_modules()
            preflight(run,trainer,plan,proof,binding)
            previous = None
            while not (BOLD/"ALL_5_FOLDS_COMPLETE.json").exists():
                current = read(BOLD/"workflow_status.json")
                if current["phase"]=="failed":
                    raise RuntimeError("BOLD-only upstream failed")
                status = current.get("active_fold"), current["completed_folds"]
                if status != previous:
                    source.status(run,"waiting_for_bold_only",upstream_active_fold=status[0],
                                  upstream_completed_folds=status[1])
                    previous = status
                sleep(45)
            upstream = shared.verify_summary(BOLD)
            assert upstream["held_subjects"]==200 and upstream["held_rows"]==sum(proof["counts"])
            records = []
            for f in plan["folds"]:
                source.status(run,"running",active_fold=f["fold"],completed_folds=len(records))
                records.append(fold_result(run,trainer,plan,proof,f,binding))
                summarize(run,records,sum(proof["counts"]))
            source.status(run,"complete",completed_folds=5)
        except Exception:
            source.status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main()
