"""Run AF temperature scaling and fixed original Evidence with 128/32/40 subject splits."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import roc_auc_score

SOURCE=Path("/data01/zixi/ISBI/result/chcp_af_broca_volume200_20261126")
sys.path.insert(0,str(SOURCE/"code"))
import train_volume200 as original

read,save,digest=original.read,original.save,original.digest
CAP=4.
SCHEDULE={"dmri":30,"evidence":20}
WORKERS=2
SPLIT_SEED=20261128


def prepare(run):
    manifest=SOURCE/"inputs_verified.json"
    proof=read(manifest)
    protocol=SOURCE/"protocol.json"
    previous=read(protocol)
    assert proof["complete"] and proof["binding"]==digest(protocol)
    assert read(SOURCE/"ALL_5_FOLDS_COMPLETE.json")["summary_sha256"]==digest(SOURCE/"comparison_summary.json")
    ids=previous["subjects"]
    assert len(ids)==len(set(ids))==200 and set(ids)==set(proof["subjects"])
    folds=[]
    for original_fold in previous["folds"]:
        n=original_fold["fold"]
        train=original_fold["train_subjects"]
        test=original_fold["test_subjects"]
        assert len(train)==160 and len(test)==40
        perm=np.random.default_rng(SPLIT_SEED+n).permutation(train)
        fit,cal=set(perm[:128]),set(perm[128:])
        assert len(fit)==128 and len(cal)==32 and len(set(test))==40
        assert not any(a&b for a,b in ((fit,cal),(fit,set(test)),(cal,set(test))))
        assert fit|cal==set(train) and set(train)|set(test)==set(ids)
        folds.append(dict(fold=n,backbone_subjects=[s for s in train if s in fit],
                          calibration_subjects=[s for s in train if s in cal],
                          evidence_subjects=train,test_subjects=test))
    assert sorted(s for f in folds for s in f["test_subjects"])==sorted(ids)
    plan=dict(subjects=ids,folds=folds,counts=proof["counts"],epochs=SCHEDULE,seed=SPLIT_SEED,
              calibration="one positive temperature per outer fold minimizing unweighted calibration NLL",
              fit_temperature_bounds=[.05,100.],calibration_unit="fiber NLL on subject-disjoint calibration set",
              evidence="original M=2 Real Story+Math BOLD, trained on all 160 outer-training subjects",
              comparisons=["dmri_T1","dmri_temperature","evidence_temperature"],
              gpus=0,cpu_fold_workers=WORKERS,manifest_sha256=digest(manifest),
              original_protocol_sha256=digest(protocol),code_sha256=digest(Path(__file__)),
              original_training_code_sha256=digest(Path(original.__file__)),
              backbone_and_optimizer="reuse the training code and matched geometry; fresh checkpoints")
    path=run/"protocol.json"
    if path.is_file():
        assert read(path)==plan
    else:
        save(path,plan)
    for subject in ids:
        f=SOURCE/"inputs"/subject/"features.npz"
        assert digest(f)==proof["subjects"][subject]["sha256"], subject
    return plan,digest(path)


def binary_margin(logits):
    x=np.asarray(logits,dtype=np.float64)
    assert x.ndim==2 and x.shape[1]==2 and np.isfinite(x).all()
    return x[:,1]-x[:,0]


def nll(margin,y):
    return float(np.mean(np.logaddexp(0,-(2*y-1)*margin)))


def fit_temperature(logits,y):
    m=binary_margin(logits)
    assert len(np.unique(y))==2
    bounds=np.log([.05,100.])
    result=minimize_scalar(lambda log_t:nll(m/np.exp(log_t),y),method="bounded",bounds=bounds,
                           options={"xatol":1e-9})
    assert result.success and np.isfinite(result.fun)
    # Include T=1 in the allowed search to guard against numeric optimizer noise.
    T=float(np.exp(result.x)) if result.fun<=nll(m,y) else 1.
    return dict(temperature=T,calibration_nll_T1=nll(m,y),calibration_nll_fitted=nll(m/T,y),
                calibration_rows=len(y),optimum_near_search_boundary=bool(np.min(np.abs(bounds-np.log(T)))<1e-4))


def score(trainer,logits,y,subject):
    m=binary_margin(logits)
    p=expit(m)
    pred=p>=.5
    conf=np.maximum(p,1-p)
    ok=pred==y
    idx=np.minimum(np.floor(conf*15).astype(int),14)
    bins=[]
    for i in range(15):
        mask=idx==i
        if mask.any():
            bins.append(dict(index=i,n=int(mask.sum()),mean_confidence=float(conf[mask].mean()),
                             accuracy=float(ok[mask].mean())))
    sum_ece=sum(b["n"]*abs(b["mean_confidence"]-b["accuracy"]) for b in bins)
    original_scores=original.metrics(trainer,y,p,subject)
    return dict(**original_scores, nll=nll(m,y),ece15=float(sum_ece/len(y)),
                brier=float(np.mean((p-y)**2)),rank_auc_from_raw_margin=float(roc_auc_score(y,m)),
                over_M2_cap_errors=int((~ok&(np.abs(m)>=CAP)).sum()),
                median_error_abs_margin=float(np.median(np.abs(m[~ok]))) if (~ok).any() else None,
                mean_confidence=float(conf.mean()),calibration_bins=bins)


def preflight(run,binding):
    marker=run/"preflight.json"
    if marker.is_file():
        assert read(marker)["binding"]==binding and read(marker)["passed"]
        return
    trainer,torch=original.language.bilateral.torch_modules()
    pool=original.Pool(torch,[SOURCE/"inputs/3001/features.npz"])
    rows=torch.cat([torch.where(pool.y==c)[0][:16] for c in (0,1)])
    assert len(rows)==32
    train=rows[torch.arange(len(rows))%2==0]
    cal=rows[torch.arange(len(rows))%2==1]
    torch.manual_seed(43)
    with TemporaryDirectory(dir=run,prefix="phase1_preflight_") as temporary:
        root=Path(temporary)
        base=trainer.fit(root,root/"trial"/"dmri",trainer.original.Neighbor3DLogits(2,k=20),
                         pool.dmri,pool.y,train,"dmri",1,43,"preflight/dmri")
        raw=torch.zeros((len(pool.y),2))
        raw[rows]=trainer.inference(base,pool.dmri,rows)
        fit=fit_temperature(raw[cal].numpy(),pool.y[cal].numpy())
        scaled=raw/fit["temperature"]
        assert torch.equal(raw[rows].argmax(1),scaled[rows].argmax(1))
        net=original.language.bilateral.evidence(trainer,base).eval()
        with torch.inference_mode():
            net.evidence_head[-1].bias.copy_(torch.tensor([.25,-.15]))
            original_cached=net.forward_cached(*pool.evidence(rows,raw))
            calibrated_cached=net.forward_cached(*pool.evidence(rows,scaled))
            torch.testing.assert_close(original_cached-raw[rows],calibrated_cached-scaled[rows],
                                       rtol=1e-5,atol=1e-6)
            assert not torch.equal(original_cached,raw[rows])
            assert not net.frozen.training
        trainer.fit(root,root/"trial"/"evidence",net,lambda a:pool.evidence(a,scaled),
                    pool.y,rows,"evidence",1,43,"preflight/evidence")
    save(marker,dict(binding=binding,passed=True,source_real_subject="3001",
                     test="actual CPU geometry and Evidence updates; calibration and frozen residual checks",gpus=0))


TRAINER=None
TORCH=None
BANK=None


def initialize(ids):
    global TRAINER,TORCH,BANK
    TRAINER,TORCH=original.language.bilateral.torch_modules()
    BANK=original.Pool(TORCH,[SOURCE/"inputs"/s/"features.npz" for s in ids])


def selected(fold,ids,role,torch,pool):
    subjects=[ids.index(s) for s in fold[role+"_subjects"]]
    rows=torch.from_numpy(np.flatnonzero(np.isin(pool.subject.numpy(),subjects)))
    assert len(torch.unique(pool.subject[rows]))==len(subjects)
    assert pool.y[rows].bincount(minlength=2).min()>0
    return rows


def run_fold(run,fold,ids,binding):
    trainer,torch,pool=TRAINER,TORCH,BANK
    n=fold["fold"]
    folder=run/f"fold_{n}"
    folder.mkdir(parents=True,exist_ok=True)
    local_binding=binding+f"/fold_{n}"
    backbone,cal,evidence,test=[selected(fold,ids,role,torch,pool) for role in
                                ("backbone","calibration","evidence","test")]
    assert len(backbone)+len(cal)==len(evidence) and len(evidence)+len(test)==len(pool.y)
    progress=folder/"progress.json"
    done=folder/"metrics.json"
    if done.is_file():
        rec=read(done)
        assert rec["binding"]==local_binding
        assert rec["prediction_sha256"]==digest(folder/"held_out.npz")
        return rec
    seed=42+n
    torch.manual_seed(seed)
    save(progress,dict(phase="dmri",fold=n,train_subjects=128,calibration_subjects=32,test_subjects=40))
    net=trainer.fit(folder,folder/"dmri",trainer.original.Neighbor3DLogits(2,k=20),
                    pool.dmri,pool.y,backbone,"dmri",SCHEDULE["dmri"],seed,local_binding+"/dmri")
    save(progress,dict(phase="calibrating",fold=n,calibration_subjects=32))
    raw=trainer.inference(net,pool.dmri,torch.arange(len(pool.y)))
    t=fit_temperature(raw[cal].numpy(),pool.y[cal].numpy())
    t["fit_subjects"]=fold["calibration_subjects"]
    t["binding"]=local_binding
    save(folder/"temperature.json",t)
    scaled=raw/t["temperature"]
    assert torch.equal(raw.argmax(1),scaled.argmax(1))
    save(progress,dict(phase="evidence",fold=n,temperature=t["temperature"],train_subjects=160))
    torch.manual_seed(seed)
    evidence_net=trainer.fit(folder,folder/"evidence",original.language.bilateral.evidence(trainer,net),
                             lambda rows:pool.evidence(rows,scaled),pool.y,evidence,"evidence",
                             SCHEDULE["evidence"],seed,local_binding+"/evidence")
    ev_logits=trainer.inference(evidence_net.forward_cached,lambda rows:pool.evidence(rows,scaled),test)
    y=pool.y[test].numpy()
    groups=pool.subject[test].numpy()
    logits=dict(dmri_T1=raw[test].numpy(),dmri_temperature=scaled[test].numpy(),
                evidence_temperature=ev_logits.numpy())
    values={name:score(trainer,entry,y,groups) for name,entry in logits.items()}
    assert values["dmri_T1"]["accuracy"]==values["dmri_temperature"]["accuracy"]
    pred=folder/"held_out.npz"
    tmp=folder/"held_out.tmp.npz"
    np.savez_compressed(tmp,rows=test.numpy(),labels=y,subject=groups,**logits)
    tmp.replace(pred)
    record=dict(fold=n,binding=local_binding,temperature=t,models=values,prediction_sha256=digest(pred))
    save(done,record)
    save(progress,dict(phase="complete",fold=n))
    return record


def verify_and_summarize(run,plan,records):
    covered=[]
    metric_names=("accuracy","balanced_accuracy","macro_f1","weighted_f1","rank_auc_from_raw_margin",
                  "nll","ece15","brier","over_M2_cap_errors","median_error_abs_margin")
    report={}
    for item in records:
        f=item["fold"]
        base=run/f"fold_{f}"
        with np.load(base/"held_out.npz",allow_pickle=False) as out:
            covered.append(out["rows"])
            subjects={plan["subjects"][i] for i in out["subject"]}
            assert subjects==set(plan["folds"][f-1]["test_subjects"])
        for arm,epochs in SCHEDULE.items():
            proof=read(base/arm/"complete.json")
            assert len(proof["history"])==epochs and proof["weights_sha256"]==digest(base/arm/"weights.pt")
    assert np.array_equal(np.sort(np.concatenate(covered)),np.arange(sum(plan["counts"])))
    for method in plan["comparisons"]:
        report[method]={k:dict(mean=float(np.mean([v["models"][method][k] for v in records])),
                                sd=float(np.std([v["models"][method][k] for v in records],ddof=1))) for k in metric_names}
    path=run/"comparison_summary.json"
    save(path,dict(complete=True,folds=records,mean_sd=report,subjects=len(plan["subjects"]),counts=plan["counts"]))
    save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,summary_sha256=digest(path)))
    original.status(run,"complete",folds=5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    args=parser.parse_args()
    run=args.run.resolve()
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"ALL_5_FOLDS_COMPLETE.json").is_file():
            return
        try:
            original.status(run,"auditing")
            plan,binding=prepare(run)
            preflight(run,binding)
            records={}
            original.status(run,"training",completed_folds=0,total_folds=5)
            with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context("spawn"),
                                     initializer=initialize,initargs=(plan["subjects"],)) as pool:
                active=[pool.submit(run_fold,run,f,plan["subjects"],binding) for f in plan["folds"]]
                for task in as_completed(active):
                    result=task.result()
                    records[result["fold"]]=result
                    ordered=[records[i] for i in sorted(records)]
                    save(run/"comparison_summary.json",dict(complete=False,folds=ordered))
                    original.status(run,"training",completed_folds=len(records),total_folds=5)
            verify_and_summarize(run,plan,ordered)
        except Exception:
            original.status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main()
