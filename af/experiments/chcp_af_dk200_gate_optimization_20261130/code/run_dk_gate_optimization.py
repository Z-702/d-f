"""Left DK AF: calibrate a shared Real/Zero Evidence policy inside each fold."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

ROOT = Path("/data01/zixi/ISBI/result")
SOURCE = ROOT / "chcp_af_dk200_tractcloud_evidence20plus30_20261129"
sys.path.insert(0, str(SOURCE/"code"))
import run_dk_fusion as parent

read, save, digest, status = parent.read, parent.save, parent.digest, parent.status
ARMS = ("zero_bold","real_bold")
MODELS = ("dmri",*ARMS)
THRESHOLDS = (.50,.65,.80,.90,.95,1.)
WEIGHTS = (.125,.25,.50,1.)
PROTOCOL_SPLIT_SEED = 20261130
WORKERS = 2
METRICS = (*parent.METRICS,"posterior_hit_recall")


def configure(run):
    pp=SOURCE/"protocol.json"
    gp=SOURCE/"GEOMETRY_L_200_COMPLETE.json"
    bp=parent.UPSTREAM/"BOLD_200_COMPLETE.json"
    p,g,b=read(pp),read(gp),read(bp)
    ids=p["subjects"]
    assert g["complete"] and b["complete"] and g["binding"]==digest(pp)
    assert len(ids)==len(set(ids))==200 and set(ids)==set(g["subjects"])==set(b["records"])
    foldlist=[]
    for f in p["folds"]:
        n=f["fold"]
        t=f["train_subjects"]
        held=f["test_subjects"]
        shuffled=np.random.default_rng(PROTOCOL_SPLIT_SEED+n).permutation(t)
        cal=set(shuffled[128:])
        inner=[s for s in t if s not in cal]
        val=[s for s in t if s in cal]
        assert len(inner)==128 and len(val)==32 and len(held)==40
        assert len(set(inner)|set(val)|set(held))==200
        foldlist.append(dict(fold=n,train=inner,calibration=val,test=held))
    assert [f["fold"] for f in foldlist]==[1,2,3,4,5]
    assert sorted(s for f in foldlist for s in f["test"])==sorted(ids)
    files=[Path(__file__),Path(parent.__file__),pp,gp,bp]
    plan=dict(subjects=ids,folds=foldlist,classes=p["classes"],side="L",gpus=0,cpu_workers=WORKERS,
        epochs=parent.EPOCHS,
        configuration="fresh 128-subject backbone and matched Real/Zero branches; 32 independent calibration; 40 held out",
        scaling="fit one multiclass temperature on calibration NLL. Only use temperature for eligibility;"
                " compute correction on raw dMRI logit scale. Intervention if calibrated top score < threshold",
        correction_weights=list(WEIGHTS),thresholds=list(THRESHOLDS),
        selection="one shared policy maximizing mean Real/Zero balanced accuracy on calibration;"
                  " each arm must retain baseline posterior-hit recall. Include a zero-weight baseline."
                  " Ties prefer fewer changed decisions and smaller correction.",
        hashes={str(x):digest(x) for x in files})
    path=run/"protocol.json"
    if path.is_file():
        assert read(path)==plan
    else:
        save(path,plan)
    return plan,g["subjects"],digest(path)


def take_rows(torch,p,ids,member_ids):
    s=np.flatnonzero(np.isin(ids,member_ids))
    rows=torch.from_numpy(np.flatnonzero(np.isin(p.subject.numpy(),s)))
    assert len(torch.unique(p.subject[rows]))==len(member_ids)
    assert min(p.y[rows].bincount(minlength=4))>0
    return rows


def temperature(raw,y):
    a=raw.astype(np.float64)
    t=np.arange(len(y))
    def nll(log_t):
        z=a/np.exp(log_t)
        return float((logsumexp(z,axis=1)-z[t,y]).mean())
    res=minimize_scalar(nll,method="bounded",bounds=(np.log(.05),np.log(100.)))
    assert res.success and np.isfinite(res.fun)
    return float(np.exp(res.x)) if res.fun<nll(0.) else 1.


def confidence(raw,temp):
    return softmax(raw.astype(np.float64)/temp,axis=1).max(1)


def apply(raw,fused,prob,threshold,weight):
    if weight==0:
        return raw
    scale=(prob<threshold).astype(raw.dtype)[:,None]*weight
    return raw+scale*(fused-raw)


def measures(y,pred):
    cor=y==pred
    class_count=np.bincount(y,minlength=4)
    assert class_count.min()>0
    recall=np.bincount(y[cor],minlength=4)/class_count
    positive=(y&2)!=0
    posterior=((pred[positive]&2)!=0).mean()
    return float(recall.mean()),float(posterior)


def choose(raw,branches,y,temp):
    p=confidence(raw,temp)
    base=raw.argmax(1)
    ba,post=measures(y,base)
    best=(ba,0,0.)
    chosen=dict(threshold=0.,weight=0.)
    trials=[]
    for threshold in THRESHOLDS:
        for weight in WEIGHTS:
            forecasts={k:apply(raw,z,p,threshold,weight).argmax(1) for k,z in branches.items()}
            scores={k:measures(y,pred) for k,pred in forecasts.items()}
            changes=sum(int((pred!=base).sum()) for pred in forecasts.values())
            safe=all(r>=post for _,r in scores.values())
            objective=float(np.mean([ba for ba,_ in scores.values()]))
            rank=(objective,-changes,-weight)
            trial=dict(threshold=threshold,weight=weight,mean_ba=objective,changes=changes,
                       eligible_for_selection=safe,arms={
                           k:dict(balanced_accuracy=a,posterior_hit_recall=b) for k,(a,b) in scores.items()})
            trials.append(trial)
            if safe and rank>best:
                chosen=dict(threshold=threshold,weight=weight)
                best=rank
    return dict(temperature=temp,selected=chosen,calibration_baseline=dict(balanced_accuracy=ba,
                posterior_hit_recall=post),calibration_trials=trials)


def aux_model(trainer,folder,base,pool,logits,train,seed,ep,binding,arm):
    torch=trainer.torch
    torch.manual_seed(seed)
    model=parent.evidence(trainer,base)
    def batch(rows):
        z,xyz,wave=pool.auxiliary(rows,logits)
        return z,xyz,torch.zeros_like(wave) if arm=="zero_bold" else wave
    model=trainer.fit(folder,folder/arm,model,batch,pool.y,train,arm,ep,seed,binding+"/"+arm)
    return model,batch


def preflight(run,plan,proof,binding):
    mark=run/"preflight.json"
    if mark.is_file():
        assert read(mark)["passed"] and read(mark)["binding"]==binding
        return
    trainer,torch=parent.source.language.bilateral.torch_modules()
    ids=plan["subjects"]
    f=plan["folds"][0]
    actual=[f[role][0] for role in ("train","calibration","test")]
    order=[s for s in ids if s in actual]
    p=parent.Pool(torch,SOURCE,order,"L",proof)
    def sample_with_classes(role):
        who=order.index(f[role][0])
        rows=torch.cat([torch.where((p.subject==who)&(p.y==k))[0][:8] for k in range(4)])
        assert len(rows)==32
        return rows
    train,cal,held=(sample_with_classes(r) for r in ("train","calibration","test"))
    with TemporaryDirectory(dir=run,prefix="gate_smoke_") as tmp:
        scratch=Path(tmp)
        torch.manual_seed(43)
        base=trainer.fit(scratch,scratch/"dmri",trainer.original.Neighbor3DLogits(4,k=20),p.dmri,p.y,train,
                         "dmri",1,43,binding+"/synthetic_marker")
        z=torch.zeros((len(p.y),4))
        active=torch.cat((train,cal,held))
        z[active]=trainer.inference(base,p.dmri,active)
        pred={}
        for arm in ARMS:
            model,batch=aux_model(trainer,scratch,base,p,z,train,43,1,binding,arm)
            observed=batch(cal)[2]
            assert bool(torch.any(observed!=0))==(arm=="real_bold")
            pred[arm]=trainer.inference(model.forward_cached,batch,cal).numpy()
        temp=temperature(z[cal].numpy(),p.y[cal].numpy())
        rule=choose(z[cal].numpy(),pred,p.y[cal].numpy(),temp)
        frozen=rule["selected"]
        prob=confidence(z[held].numpy(),temp)
        assert np.isfinite(apply(z[held].numpy(),z[held].numpy(),prob,**frozen)).all()
        assert np.array_equal(apply(z[held].numpy(),z[held].numpy()+1,prob,.8,0),z[held].numpy())
    save(mark,dict(passed=True,binding=binding,subjects=actual,verified=list(ARMS),gpus=0))


def fold_job(run,plan,proof,f,binding):
    n=f["fold"]
    out=run/f"fold_{n}"
    out.mkdir(exist_ok=True)
    pred_path=out/"held_out.npz"
    marker=out/"metrics.json"
    binding+=f"/fold_{n}"
    if marker.is_file():
        r=read(marker)
        assert r["binding"]==binding and r["prediction_sha256"]==digest(pred_path)
        for arm in MODELS:
            p=read(out/arm/"complete.json")
            expected=plan["epochs"]["dmri" if arm=="dmri" else "evidence"]
            assert len(p["history"])==expected and digest(out/arm/"weights.pt")==p["weights_sha256"]
        assert r["selection_sha256"]==digest(out/"selection.json")
        return r
    trainer,torch=parent.source.language.bilateral.torch_modules()
    ids=plan["subjects"]
    pool=parent.Pool(torch,SOURCE,ids,"L",proof)
    train,cal,held=[take_rows(torch,pool,ids,f[r]) for r in ("train","calibration","test")]
    assert len(train)+len(cal)+len(held)==len(pool.y)
    seed=42+n
    torch.manual_seed(seed)
    save(out/"progress.json",dict(fold=n,stage="dmri",train_subjects=128))
    base=trainer.fit(out,out/"dmri",trainer.original.Neighbor3DLogits(4,k=20),pool.dmri,pool.y,train,
        "dmri",plan["epochs"]["dmri"],seed,binding+"/dmri")
    z=trainer.inference(base,pool.dmri,torch.arange(len(pool.y)))
    train_labels=pool.y[cal].numpy()
    zcal=z[cal].numpy()
    temp=temperature(zcal,train_labels)
    calibration, trained = {}, {}
    for arm in ARMS:
        save(out/"progress.json",dict(fold=n,stage=arm,train_subjects=128))
        model,batch=aux_model(trainer,out,base,pool,z,train,seed,plan["epochs"]["evidence"],binding,arm)
        trained[arm]=(model,batch)
        calibration[arm]=trainer.inference(model.forward_cached,batch,cal).numpy()
    selection=choose(zcal,calibration,train_labels,temp)
    selection=dict(**selection,binding=binding,calibration_subjects=f["calibration"],
                   calibration_rows=len(cal))
    decision=out/"selection.json"
    if decision.exists():
        assert read(decision)==selection
    else:
        save(decision,selection)
    save(out/"progress.json",dict(fold=n,stage="held_out_eval",rule=selection["selected"]))
    zh=z[held].numpy()
    y,subject=pool.y[held].numpy(),pool.subject[held].numpy()
    p=confidence(zh,temp)
    outputs={"dmri":softmax(zh,axis=1)}
    raw={}
    for arm,(model,batch) in trained.items():
        ze=trainer.inference(model.forward_cached,batch,held).numpy()
        raw[arm]=softmax(ze,axis=1)
        outputs[arm]=softmax(apply(zh,ze,p,**selection["selected"]),axis=1)
    scores={}
    baseline=outputs["dmri"].argmax(1)==y
    for arm,prob in outputs.items():
        pred=prob.argmax(1)
        correct=pred==y
        _,posterior=measures(y,pred)
        scores[arm]=dict(**parent.metrics(y,prob,subject),posterior_hit_recall=posterior,
                        corrected=int((~baseline&correct).sum()),spoiled=int((baseline&~correct).sum()))
    tmp=pred_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,subject=subject,rows=pool.rows[held].numpy(),labels=y,confidence=p,
        zero_bold_ungated=raw["zero_bold"],real_bold_ungated=raw["real_bold"],**outputs)
    tmp.replace(pred_path)
    report=dict(fold=n,rows=len(held),subjects=len(f["test"]),binding=binding,
                selection=dict(**selection["selected"],temperature=temp),selection_sha256=digest(decision),
                models=scores,prediction_sha256=digest(pred_path))
    save(marker,report)
    return report


def summarize(run,records):
    folds=[records[n] for n in sorted(records)]
    means={}
    for arm in MODELS:
        means[arm]={}
        for metric in METRICS:
            values=[r["models"][arm][metric] for r in folds]
            means[arm][metric]=dict(mean=float(np.mean(values)),
                sd=float(np.std(values,ddof=1)) if len(values)>1 else None)
        means[arm]["totals"]={k:sum(r["models"][arm][k] for r in folds) for k in ("corrected","spoiled")}
    complete=len(folds)==5
    p=run/"comparison_summary.json"
    save(p,dict(complete=complete,side="L",folds=folds,mean_sd=means))
    if complete:
        save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,summary_sha256=digest(p)))


def main(run):
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"ALL_5_FOLDS_COMPLETE.json").is_file():
            assert read(run/"ALL_5_FOLDS_COMPLETE.json")["summary_sha256"]==digest(run/"comparison_summary.json")
            return
        try:
            status(run,"audit")
            plan,proof,binding=configure(run)
            preflight(run,plan,proof,binding)
            records={}
            with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context("spawn")) as ex:
                tasks={ex.submit(fold_job,run,plan,proof,f,binding):f["fold"] for f in plan["folds"]}
                status(run,"training",complete_folds=0,pending=sorted(tasks.values()))
                for job in as_completed(tasks):
                    n=tasks.pop(job)
                    records[n]=job.result()
                    summarize(run,records)
                    status(run,"training",complete_folds=len(records),pending=sorted(tasks.values()))
            status(run,"complete",complete_folds=5)
        except Exception:
            status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
