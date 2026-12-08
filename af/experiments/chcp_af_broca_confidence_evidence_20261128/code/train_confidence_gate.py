"""Compare calibrated AF dMRI with confidence-weighted Real/Zero-BOLD Evidence."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np

PHASE1=Path("/data01/zixi/ISBI/result/chcp_af_broca_temperature_phase1_20261128")
sys.path.insert(0,str(PHASE1/"code"))
import phase1
from confidence_evidence import build_evidence

SOURCE=phase1.SOURCE
original=phase1.original
read,save,digest=original.read,original.save,original.digest
ARMS=("gate_zero","gate_real")
EPOCHS=20
WORKERS=2
NO_HARM=.1
MARGIN=.25
METRICS=("accuracy","balanced_accuracy","macro_f1","weighted_f1","auc",
         "rank_auc_from_raw_margin","nll","ece15","brier","subject_mean_accuracy")


def configure(run):
    upstream=read(PHASE1/"protocol.json")
    subjects=upstream["subjects"]
    proof=read(SOURCE/"inputs_verified.json")
    assert digest(SOURCE/"inputs_verified.json")==upstream["manifest_sha256"]
    assert proof["complete"] and len(subjects)==len(set(subjects))==200
    assert set(subjects)==set(proof["subjects"])
    folds=upstream["folds"]
    for f in folds:
        p,c,t=(set(f[k+"_subjects"]) for k in ("backbone","calibration","test"))
        assert tuple(map(len,(p,c,t)))==(128,32,40)
        assert not (p&c or p&t or c&t) and p|c|t==set(subjects)
    assert sorted(s for f in folds for s in f["test_subjects"])==sorted(subjects)
    files=[Path(__file__),Path(__file__).with_name("confidence_evidence.py"),Path(phase1.__file__),
           PHASE1/"protocol.json",SOURCE/"inputs_verified.json",Path(original.__file__)]
    plan=dict(subjects=subjects,counts=proof["counts"],folds=folds,gpus=0,cpu_workers=WORKERS,
              epochs=EPOCHS,arms=ARMS,geometry="frozen Phase 1 128-subject checkpoint plus its 32-subject temperature",
              auxiliary_train="same 32 out-of-backbone subjects; paired Real/Zero weights, initialization and rows",
              evaluation="paired 40-subject holdout; locked final epoch; no test selection",
              correction="M=2 original evidence times learned confidence gate and 2*sigmoid(-abs(calibrated logit margin))",
              no_harm=dict(weight=NO_HARM,margin=MARGIN),fingerprints={str(x.resolve()):digest(x) for x in files})
    path=run/"protocol.json"
    if path.is_file():
        assert read(path)==plan
    else:
        save(path,plan)
    for s in subjects:
        assert digest(SOURCE/"inputs"/s/"features.npz")==proof["subjects"][s]["sha256"]
    return plan,digest(path)


def fold_source(fold):
    n=fold["fold"]
    parent=PHASE1/f"fold_{n}"
    temperature=parent/"temperature.json"
    mark=parent/"dmri"/"complete.json"
    if not (temperature.is_file() and mark.is_file()):
        return None
    t=read(temperature)
    m=read(mark)
    assert t["fit_subjects"]==fold["calibration_subjects"]
    assert t["binding"]==digest(PHASE1/"protocol.json")+f"/fold_{n}"
    assert m["binding"]==t["binding"]+"/dmri"
    weights=mark.with_name("weights.pt")
    assert digest(weights)==m["weights_sha256"] and len(m["history"])==30
    return weights,t


def build(trainer,net,T):
    return build_evidence(trainer,net,temperature=T,mode="confidence_gate",
                          confidence_envelope=True,no_harm_weight=NO_HARM,no_harm_margin=MARGIN)


def make_batch(pool,torch,logits,real):
    def batch(rows):
        z,c,b=pool.evidence(rows,logits)
        return z,c,b if real else torch.zeros_like(b)
    return batch


def preflight(run,binding,plan):
    marker=run/"preflight.json"
    if marker.is_file():
        assert read(marker)["binding"]==binding and read(marker)["passed"]
        return
    trainer,torch=original.language.bilateral.torch_modules()
    fold=plan["folds"][0]
    weights,t=fold_source(fold)
    sid=fold["calibration_subjects"][0]
    assert sid not in fold["test_subjects"] and sid not in fold["backbone_subjects"]
    pool=original.Pool(torch,[SOURCE/"inputs"/sid/"features.npz"])
    rows=torch.cat([torch.where(pool.y==c)[0][:16] for c in (0,1)])
    assert len(rows)==32
    net=trainer.original.Neighbor3DLogits(2,k=20)
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    net.eval()
    raw=torch.zeros((len(pool.y),2))
    raw[rows]=trainer.inference(net,pool.dmri,rows)
    calibrated=raw/t["temperature"]
    with TemporaryDirectory(dir=run,prefix="gate_smoke_") as temp:
        scratch=Path(temp)
        for arm in ARMS:
            torch.manual_seed(43)
            m=build(trainer,net,t["temperature"]).eval()
            batch=make_batch(pool,torch,calibrated,arm=="gate_real")
            z,c,b=batch(rows)
            with torch.inference_mode():
                torch.testing.assert_close(m.forward_cached(z,c,b),z,rtol=0,atol=0)
                m.evidence_head[-1].bias.copy_(torch.tensor([.4,-.3]))
                x=m.forward_cached(z,c,b)
                torch.testing.assert_close(x.log_softmax(1),m(*pool.dmri(rows),c,b),atol=1e-6,rtol=1e-5)
                torch.testing.assert_close(
                    m.last_gate,
                    (2.*torch.sigmoid(-(z[:,1:2]-z[:,0:1]).abs()))/t["temperature"],
                    rtol=1e-6,atol=1e-7)
            m=build(trainer,net,t["temperature"])
            before=m.gate[-1].weight.detach().clone()
            trainer.fit(scratch,scratch/arm,m,batch,pool.y,rows,arm,2,43,binding+"/trial")
            assert not torch.equal(before,m.gate[-1].weight)
    save(marker,dict(passed=True,binding=binding,subject=sid,gpus=0,verified=list(ARMS)))


def compute_fold(run,fold,ids,binding):
    weights,t=fold_source(fold)
    n=fold["fold"]
    folder=run/f"fold_{n}"
    folder.mkdir(parents=True,exist_ok=True)
    binding=binding+f"/fold_{n}/"+digest(weights)+"/"+digest(PHASE1/f"fold_{n}/temperature.json")
    marker=folder/"metrics.json"
    outfile=folder/"held_out.npz"
    if marker.is_file():
        x=read(marker)
        assert x["binding"]==binding and digest(outfile)==x["prediction_sha256"]
        for arm in ARMS:
            proof=read(folder/arm/"complete.json")
            assert len(proof["history"])==EPOCHS and digest(folder/arm/"weights.pt")==proof["weights_sha256"]
        return x
    trainer,torch=original.language.bilateral.torch_modules()
    cal,test=set(fold["calibration_subjects"]),set(fold["test_subjects"])
    order=[s for s in ids if s in cal|test]
    assert len(order)==72 and not cal&test
    pool=original.Pool(torch,[SOURCE/"inputs"/s/"features.npz" for s in order])
    train,held=[phase1.selected(fold,order,part,torch,pool) for part in ("calibration","test")]
    assert len(train)+len(held)==len(pool.y)
    net=trainer.original.Neighbor3DLogits(2,k=20)
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    net.eval()
    save(folder/"progress.json",dict(phase="cache_calibrated_logits",fold=n))
    logits=trainer.inference(net,pool.dmri,torch.arange(len(pool.y)))/t["temperature"]
    y=pool.y[held].numpy()
    group=np.asarray([ids.index(s) for s in order])[pool.subject[held].numpy()]
    original_file=PHASE1/f"fold_{n}/held_out.npz"
    if original_file.is_file():
        with np.load(original_file,allow_pickle=False) as z:
            assert np.array_equal(y,z["labels"]) and np.array_equal(group,z["subject"])
            np.testing.assert_allclose(logits[held].numpy(),z["dmri_temperature"],atol=3e-6,rtol=1e-5)
    results={"dmri_calibrated":logits[held].numpy()}
    seed=42+n
    for arm in ARMS:
        save(folder/"progress.json",dict(phase=arm,fold=n,train_subjects=32,temperature=t["temperature"]))
        torch.manual_seed(seed)
        model=build(trainer,net,t["temperature"])
        batch=make_batch(pool,torch,logits,arm=="gate_real")
        model=trainer.fit(folder,folder/arm,model,batch,pool.y,train,arm,EPOCHS,seed,binding+"/"+arm)
        results[arm]=trainer.inference(model.forward_cached,batch,held).numpy()
    scores={k:phase1.score(trainer,v,y,group) for k,v in results.items()}
    dm=results["dmri_calibrated"].argmax(1)==y
    for arm in ARMS:
        pred=results[arm].argmax(1)==y
        scores[arm]["corrected"]=int((~dm&pred).sum())
        scores[arm]["spoiled"]=int((dm&~pred).sum())
    tmp=folder/"held_out.tmp.npz"
    np.savez_compressed(tmp,labels=y,subject=group,**results)
    tmp.replace(outfile)
    x=dict(fold=n,binding=binding,models=scores,temperature=t["temperature"],
           prediction_sha256=digest(outfile),test_rows=len(y),train_rows=len(train))
    save(marker,x)
    save(folder/"progress.json",dict(phase="complete",fold=n))
    return x


def summary(run,records,complete=False):
    x=dict(complete=complete,folds=[records[i] for i in sorted(records)])
    if records:
        ms=[q["models"] for q in x["folds"]]
        x["mean_sd"]={k:{v:dict(mean=float(np.mean([r[k][v] for r in ms])),
                               sd=float(np.std([r[k][v] for r in ms],ddof=1)) if len(ms)>1 else None)
                         for v in METRICS} for k in ("dmri_calibrated",*ARMS)}
    path=run/"comparison_summary.json"
    save(path,x)
    if complete:
        save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,summary_sha256=digest(path)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    run=p.parse_args().run.resolve()
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"ALL_5_FOLDS_COMPLETE.json").is_file():
            return
        try:
            original.status(run,"auditing")
            plan,binding=configure(run)
            preflight(run,binding,plan)
            pending={f["fold"]:f for f in plan["folds"]}
            results={}
            while pending:
                ready=[fold for fold in pending.values() if fold_source(fold) is not None][:WORKERS]
                if not ready:
                    upstream=read(PHASE1/"workflow_status.json")
                    if upstream["phase"]=="failed":
                        raise RuntimeError("Phase 1 stopped before all checkpoints became available")
                    original.status(run,"awaiting_phase1",completed_folds=len(results),pending=list(pending))
                    time.sleep(45)
                    continue
                original.status(run,"running",completed_folds=len(results),active=[f["fold"] for f in ready])
                with ProcessPoolExecutor(max_workers=len(ready),mp_context=mp.get_context("spawn")) as executor:
                    future={executor.submit(compute_fold,run,f,plan["subjects"],binding):f["fold"] for f in ready}
                    while future:
                        done,_=wait(future,return_when=FIRST_COMPLETED)
                        for task in done:
                            n=future.pop(task)
                            results[n]=task.result()
                            pending.pop(n)
                            summary(run,results)
                            original.status(run,"running",completed_folds=len(results),active=sorted(future.values()))
            assert sum(x["test_rows"] for x in results.values())==sum(plan["counts"])
            summary(run,results,complete=True)
            original.status(run,"complete",folds=5)
        except Exception:
            original.status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main()
