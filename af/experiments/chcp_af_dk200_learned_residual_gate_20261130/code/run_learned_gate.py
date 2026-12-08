"""Train a subject-held-out gate to accept or reject full DK AF Evidence proposals."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1")
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path("/data01/zixi/ISBI/result")
PREVIOUS = ROOT / "chcp_af_dk200_gate_optimization_20261130"
sys.path.insert(0, str(PREVIOUS / "code"))
import run_dk_gate_optimization as previous

parent = previous.parent
read, save, digest, status = parent.read, parent.save, parent.digest, parent.status
ARMS = ("zero_bold","real_bold")
MODELS = ("dmri","original_evidence","bold_support_gate","learned_real","learned_zero")
EPOCHS = {"dmri":20, "zero_bold":30, "real_bold":30}
WORKERS = 2
MEASURES = (*parent.METRICS, "posterior_hit_recall")


def configure(run):
    pause=read(PREVIOUS/"PAUSED_BY_USER.json")
    assert pause["phase"]=="paused_by_user"
    old_path=PREVIOUS/"protocol.json"
    old=read(old_path)
    assert old["side"]=="L" and old["epochs"]==parent.EPOCHS
    ids=old["subjects"]
    assert len(ids)==len(set(ids))==200
    for f in old["folds"]:
        sets=[set(f[k]) for k in ("train","calibration","test")]
        assert [len(s) for s in sets]==[128,32,40] and set.union(*sets)==set(ids)
    assert sorted(s for f in old["folds"] for s in f["test"])==sorted(ids)
    g=previous.SOURCE/"GEOMETRY_L_200_COMPLETE.json"
    b=parent.UPSTREAM/"BOLD_200_COMPLETE.json"
    proof=read(g)
    assert proof["complete"] and read(b)["complete"] and set(ids)==set(proof["subjects"])
    hashes=(Path(__file__),Path(previous.__file__),Path(parent.__file__),old_path,g,b)
    p=dict(subjects=ids,folds=old["folds"],classes=old["classes"],side="L",gpus=0,workers=WORKERS,
        base_epochs=EPOCHS,models=list(MODELS),source_binding=digest(old_path),
        support="train three L2 logistic BOLD-only heads on 128 subjects: joint 4-class, frontal hit,"
                " posterior hit. Group identical waveform indices and true label, preserve row weights.",
        gate="same 16-unit MLP in Real/Zero arms, fixed 20 epochs with AdamW 0.002 and 0.01 decay."
             " Inverse true-class frequency weights computed on the 32 gate subjects."
             " For changed proposals predict helpful, harmful or neutral. Accept iff P(helpful)>P(harmful)."
             " Zero uses zero functional support features.",
        gate_features="calibrated dMRI top-1 score, raw top-1/top-2 margin, centered residual norm,"
                      " proposed margin under Evidence, joint BOLD support, front/post BOLD support,"
                      " old and proposed class indicators, two signed endpoint transitions",
        split="128 train frozen base/Evidence/support models, 32 train temperature and gate,"
              " 40 held out for scoring only. No threshold or epoch search.",
        hashes={str(f):digest(f) for f in hashes})
    path=run/"protocol.json"
    if path.is_file():
        assert read(path)==p
    else:
        save(path,p)
    return p,proof["subjects"],digest(path)


def restore_base_artifacts(fold_out,n):
    origin=PREVIOUS/f"fold_{n}"
    restored={}
    for arm in EPOCHS:
        d=fold_out/arm
        d.mkdir(exist_ok=True)
        src=origin/arm
        if (d/"complete.json").exists() or (d/"epoch_resume.pt").exists():
            continue
        out=[]
        if (src/"complete.json").exists():
            marker=read(src/"complete.json")
            assert len(marker["history"])==EPOCHS[arm]
            assert digest(src/"weights.pt")==marker["weights_sha256"]
            out=["weights.pt","complete.json"]
        elif (src/"epoch_resume.pt").is_file():
            out=["epoch_resume.pt"]
        for name in out:
            temp=d/(name+".copying")
            shutil.copy2(src/name,temp)
            assert digest(temp)==digest(src/name)
            temp.replace(d/name)
        if out:restored[arm]=out
    return restored


def waveform_model(waves, pair_rows, truth, ends):
    # Keep the original empirical distribution with sample weights on duplicate rows.
    data=np.column_stack((pair_rows[:,ends],truth))
    rows,counts=np.unique(data,axis=0,return_counts=True)
    x=waves[rows[:,:-1]].reshape(len(rows),-1)
    y=rows[:,-1]
    scaler=StandardScaler().fit(x,sample_weight=counts)
    clf=LogisticRegression(C=1.,max_iter=250).fit(scaler.transform(x),y,sample_weight=counts)
    assert np.array_equal(clf.classes_,np.arange(int(y.max())+1))
    def predict(pairs):
        signals=waves[pairs[:,ends]].reshape(len(pairs),-1)
        return clf.predict_proba(scaler.transform(signals))
    return predict


def train_support(pool,train):
    waves,pairs,y=pool.wave.numpy(),pool.pair[train].numpy(),pool.y[train].numpy()
    return (waveform_model(waves,pairs,y,[0,1]),
            waveform_model(waves,pairs,y&1,[0]),
            waveform_model(waves,pairs,(y>>1)&1,[1]))


def support_probabilities(models,pool,indices):
    pair=pool.pair[indices].numpy()
    return [predict(pair) for predict in models]


def features(z,e,temp,support=None):
    d,new=z.argmax(1),e.argmax(1)
    n=np.arange(len(d))
    p=previous.confidence(z,temp)
    top=np.sort(z,axis=1)[:,-2:]
    delta=e-z
    centered=delta-delta.mean(1,keepdims=True)
    move_f=(new&1)-(d&1)
    move_p=((new>>1)&1)-((d>>1)&1)
    if support is None:
        sb,sf,sp=np.zeros((3,len(d)),np.float32)
    else:
        joint,front,post=support
        sb=joint[n,new]-joint[n,d]
        sf=move_f*(2*front[:,1]-1.)
        sp=move_p*(2*post[:,1]-1.)
    eye=np.eye(4,dtype=np.float32)
    x=np.column_stack((p,top[:,1]-top[:,0],np.linalg.norm(centered,axis=1),
                       e[n,new]-e[n,d],sb,sf,sp,eye[d],eye[new],move_f,move_p))
    return x.astype(np.float32),d,new,sb


def train_meta(torch,z,e,y,temp,support,seed):
    x,d,n,_=features(z,e,temp,support)
    flip=n!=d
    # 0 neutral, 1 helpful, 2 harmful. Same-label proposals require no action.
    target=np.where(n==y,1,np.where(d==y,2,0))[flip]
    assert flip.any() and set(target.tolist())=={0,1,2}
    class_counts=np.bincount(y,minlength=4)
    weights=len(y)/(4.*class_counts[y[flip]])
    scale=StandardScaler().fit(x[flip])
    xx=torch.from_numpy(scale.transform(x[flip]).astype(np.float32))
    target=torch.from_numpy(target.astype(np.int64))
    w=torch.from_numpy(weights.astype(np.float32))
    torch.manual_seed(seed)
    model=torch.nn.Sequential(torch.nn.Linear(xx.shape[1],16),torch.nn.GELU(),torch.nn.Linear(16,3))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    rng=torch.Generator().manual_seed(seed)
    last=[]
    for _ in range(20):
        total=0.
        for batch in torch.randperm(len(w),generator=rng).split(512):
            logits=model(xx[batch])
            loss=(torch.nn.functional.cross_entropy(logits,target[batch],reduction="none")*w[batch]).mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())*len(batch)
        last.append(total/len(w))
    return model.eval(),scale,dict(training_proposals=int(flip.sum()),outcomes=np.bincount(target.numpy(),minlength=3).tolist(),loss=last)


def apply_meta(torch,model,scale,x,d,new):
    flip=new!=d
    prob=np.zeros((len(x),3),np.float32)
    prob[:,0]=1
    if flip.any():
        xx=torch.from_numpy(scale.transform(x[flip]).astype(np.float32))
        with torch.inference_mode():
            prob[flip]=torch.cat([model(v).softmax(1) for v in xx.split(4096)]).numpy()
    accept=flip&(prob[:,1]>prob[:,2])
    return accept,prob


def metric(y,prob,g,d):
    out=parent.metrics(y,prob,g)
    p=prob.argmax(1)
    real_post=(y&2)!=0
    base=d==y; correct=p==y
    byclass=[]
    for cls in range(4):
        mask=y==cls
        byclass.append(dict(corrected=int((mask&~base&correct).sum()),spoiled=int((mask&base&~correct).sum())))
    return dict(**out,posterior_hit_recall=float(((p[real_post]&2)!=0).mean()),
        corrected=int((~base&correct).sum()),spoiled=int((base&~correct).sum()),by_class=byclass)


def smoke(run,proof,plan,binding):
    marker=run/"preflight.json"
    if marker.is_file():
        assert read(marker)["passed"] and read(marker)["binding"]==binding
        return
    trainer,torch=parent.source.language.bilateral.torch_modules()
    f=plan["folds"][0]
    subjects=[f[r][0] for r in ("train","calibration","test")]
    pool=parent.Pool(torch,previous.SOURCE,subjects,"L",proof)
    select=lambda i: previous.take_rows(torch,pool,subjects,[subjects[i]])
    support=train_support(pool,select(0))
    all_probs=support_probabilities(support,pool,select(1))
    y=pool.y[select(1)].numpy()
    # Controlled proposals exercising all three utility states.
    truth=np.arange(48)%4
    old=np.where(np.arange(48)%3==1,truth,(truth+1)%4)
    new=np.where(np.arange(48)%3==0,truth,(truth+2)%4)
    z=np.eye(4,dtype=np.float32)[old]*2
    e=np.eye(4,dtype=np.float32)[new]*2
    t=previous.temperature(z,truth)
    pr=[x[:48] for x in all_probs]
    assert len(y)>=48 and [p.shape for p in pr]==[(48,4),(48,2),(48,2)]
    for input_prob in (None,pr):
        m,sc,rep=train_meta(torch,z,e,truth,t,input_prob,43)
        x,d,n,_=features(z,e,t,input_prob)
        accept,probs=apply_meta(torch,m,sc,x,d,n)
        assert accept.shape==(48,) and np.allclose(probs.sum(1),1) and len(rep["outcomes"])==3
    save(marker,dict(passed=True,binding=binding,subjects=subjects,gpus=0,
        verified="real 128-role BOLD support fit, held calibration feature generation, synthetic utility states and two gates"))


def fold_job(run,plan,proof,f,binding):
    n=f["fold"]; d=run/f"fold_{n}"
    d.mkdir(exist_ok=True)
    marker,pred_path=d/"metrics.json",d/"held_out.npz"
    if marker.exists():
        out=read(marker)
        assert out["binding"]==binding and out["prediction_sha256"]==digest(pred_path)
        return out
    restored=restore_base_artifacts(d,n)
    trainer,torch=parent.source.language.bilateral.torch_modules()
    ids=plan["subjects"]
    p=parent.Pool(torch,previous.SOURCE,ids,"L",proof)
    train,cal,held=[previous.take_rows(torch,p,ids,f[r]) for r in ("train","calibration","test")]
    assert len(train)+len(cal)+len(held)==len(p.y)
    seed=42+n
    b=plan["source_binding"]+f"/fold_{n}"
    def phase(s,**k):
        save(d/"progress.json",dict(stage=s,fold=n,**k))
    phase("dmri",restored=restored,train_subjects=128)
    torch.manual_seed(seed)
    base=trainer.fit(d,d/"dmri",trainer.original.Neighbor3DLogits(4,k=20),p.dmri,p.y,train,
                     "dmri",EPOCHS["dmri"],seed,b+"/dmri")
    z=trainer.inference(base,p.dmri,torch.arange(len(p.y)))
    zc,zt=z[cal].numpy(),z[held].numpy()
    yc=p.y[cal].numpy()
    t=previous.temperature(zc,yc)
    raw={}
    for arm in ARMS:
        phase(arm,train_subjects=128)
        model,batch=previous.aux_model(trainer,d,base,p,z,train,seed,EPOCHS[arm],b,arm)
        raw[arm]=(trainer.inference(model.forward_cached,batch,cal).numpy(),model,batch)
    phase("bold_support",train_subjects=128)
    support=train_support(p,train)
    calib_support=support_probabilities(support,p,cal)
    test_support=support_probabilities(support,p,held)
    metrics={}
    arrays={}
    predictions={"dmri":softmax(zt,axis=1)}
    phase("learning_gate",meta_subjects=32)
    for arm,gate_name in zip(ARMS,("learned_zero","learned_real")):
        ec,model,batch=raw[arm]
        ep=trainer.inference(model.forward_cached,batch,held).numpy()
        is_real=arm=="real_bold"
        m,scale,diagnostics=train_meta(torch,zc,ec,yc,t,calib_support if is_real else None,seed)
        gate_path=d/(gate_name+".pt")
        temp_path=gate_path.with_suffix(".tmp")
        torch.save(dict(weights=m.state_dict(),mean=scale.mean_.tolist(),std=scale.scale_.tolist(),
                       temperature=t,binding=binding),temp_path)
        temp_path.replace(gate_path)
        save(d/(gate_name+"_training.json"),diagnostics)
        x,geometry,new,sb=features(zt,ep,t,test_support if is_real else None)
        accept,prob=apply_meta(torch,m,scale,x,geometry,new)
        p_e=softmax(ep,axis=1)
        predictions[gate_name]=np.where(accept[:,None],p_e,predictions["dmri"])
        arrays[gate_name+"_utility_prob"]=prob
        arrays[gate_name+"_accepted"]=accept
        if is_real:
            predictions["original_evidence"]=p_e
            predictions["bold_support_gate"]=np.where(((new!=geometry)&(sb>0))[:,None],p_e,predictions["dmri"])
        else:
            arrays["original_zero"]=p_e
    phase("held_out_eval",test_subjects=40)
    y,g=p.y[held].numpy(),p.subject[held].numpy()
    assert len(np.unique(g))==40
    dmri=predictions["dmri"].argmax(1)
    metrics={k:metric(y,predictions[k],g,dmri) for k in MODELS}
    tmp=pred_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,subject=g,rows=p.rows[held].numpy(),labels=y,**predictions,**arrays)
    tmp.replace(pred_path)
    out=dict(fold=n,subject_count=40,rows=len(y),models=metrics,binding=binding,
             prediction_sha256=digest(pred_path),temperature=t)
    save(marker,out)
    phase("complete")
    return out


def summarize(run,rows,ids):
    p=run/"comparison_summary.json"
    data=[rows[i] for i in sorted(rows)]
    mean={}
    for a in MODELS:
        mean[a]={}
        for k in MEASURES:
            v=np.array([r["models"][a][k] for r in data])
            mean[a][k]=dict(mean=float(v.mean()),sd=float(v.std(ddof=1)) if len(v)>1 else None)
        for k in ("corrected","spoiled"):
            mean[a][k]=sum(r["models"][a][k] for r in data)
    complete=len(data)==5
    if complete:
        seen=[]
        for f in data:
            with np.load(run/f"fold_{f['fold']}"/"held_out.npz",allow_pickle=False) as z:
                seen.extend(np.unique(z["subject"]).tolist())
        assert sorted(seen)==list(range(len(ids)))
    save(p,dict(complete=complete,folds=data,mean_sd=mean,side="L"))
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
            smoke(run,proof,plan,binding)
            rows={}
            with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context("spawn")) as ex:
                jobs={ex.submit(fold_job,run,plan,proof,f,binding):f["fold"] for f in plan["folds"]}
                status(run,"training",complete_folds=0,pending=sorted(jobs.values()))
                for job in as_completed(jobs):
                    n=jobs.pop(job)
                    rows[n]=job.result()
                    summarize(run,rows,plan["subjects"])
                    status(run,"training",complete_folds=len(rows),pending=sorted(jobs.values()))
            status(run,"complete",complete_folds=5)
        except Exception:
            status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
