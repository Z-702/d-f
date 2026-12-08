"""Create CHCP200 four-class callosal inputs and run matched Evidence fivefold tests."""
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="4", OMP_NUM_THREADS="4")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

import nibabel as nib
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, recall_score, roc_auc_score)

ROOT=Path("/data01/zixi/ISBI/result")
CC5=ROOT/"chcp_cc5_evidence200_20261121"
PROBE=ROOT/"chcp_cc_fourclass_probe_20261122"
sys.path[:0]=[str(CC5/"code"),str(PROBE/"code")]
import cc5_evidence200 as previous
from cc5_evidence200 import SHARED, af, check_shared, digest, oriented_neighbor_indices, read, save
from probe import AREAS, ACTS, isolate_motor

cc=previous.pilot_code
cc.BUNDLES=previous.tracking_code.BUNDLES=("CC_4",)
WORKERS=6
SOURCES=("CC_4","CC_5")
ARMS=("dmri","zero_bold","motor_evidence")
EPOCHS=previous.EPOCHS
GEOMETRIES={"relative_geometry":True,"absolute_geometry":False}
FRAMES=4*18
METRICS=("accuracy","balanced_accuracy","macro_f1","weighted_f1","macro_auc","subject_mean_accuracy")
PAIRS=np.array([[a+"_L",a+"_R"] for a in AREAS])
OriginalWarp=af.BatchFslWarp


class SameToleranceWarp(OriginalWarp):
    """Retain the verified field and tolerance with more iterations for isolated slow points."""
    def __init__(self,pull,inverse):
        super().__init__(pull,inverse,max_iterations=96)
        assert self.tolerance==1e-5


def status(run,phase,**fields):
    previous.status(run,phase,**fields)


def source():
    ids,folds,reused,native=previous.source_cohort()
    inputs=read(CC5/"inputs_verified.json")
    assert inputs["complete"] and set(inputs["subjects"])==set(ids)
    assert inputs["source_binding"]==digest(CC5/"experiment_protocol.json")
    return ids,folds,reused,native,inputs["subjects"]


def protocol(run):
    ids,folds,reused,_,_=source()
    files=[Path(__file__),Path(previous.__file__),PROBE/"code/probe.py",
           previous.PILOT/"code/cc_motor_pilot.py",previous.PILOT/"code/cc_track.py",
           CC5/"experiment_protocol.json",CC5/"inputs_verified.json",SHARED/"folds.json"]
    plan=dict(subjects=ids,folds=folds,reused_CC4=reused,bundles=list(SOURCES),
        labels=list(AREAS),task_profiles=list(ACTS),frames_per_condition=18,
        epochs=EPOCHS,geometries=GEOMETRIES,arms=list(ARMS),workers=WORKERS,gpus=0,
        sampling="all BOLD-QC homologous Brainnetome fibers; native labels independent of BOLD",
        network="original bilateral Evidence and Neighbor3D, 4 classes, 4x18 ordered BOLD per endpoint",
        signatures={str(f.resolve()):digest(f) for f in files})
    path=run/"protocol.json"
    if path.exists():
        assert read(path)==plan
    else:
        save(path,plan)
    return plan,digest(path)


def source_bundle(folder,bundle):
    proof=read(folder/"complete.json")
    path=folder/"eligible_fibers.npz"
    assert digest(path)==proof["cache_sha256"]
    with np.load(path,allow_pickle=False) as z:
        names=z[bundle+"_parcels"]
        matches=np.column_stack([(names==p).all(1) for p in PAIRS])
        valid=matches.any(1)
        assert (matches.sum(1)<=1).all()
        data=dict(track=z[bundle+"_track_index"][valid],
                  side=z[bundle+"_native_left_endpoint_index"][valid],
                  ends=z[bundle+"_ends_mni"][valid],label=matches[valid].argmax(1).astype(np.int64))
        for h in "LR":
            data[h+"_vertex"]=z[bundle+"_"+h+"_vertex"][valid]
            idx=z[bundle+"_"+h+"_bold_index"][valid]
            assert np.array_equal(data[h+"_vertex"],z[h+"_vertices"][idx])
            data[h+"_bold"]=z[h+"_BOLD"][idx]
    assert np.isin(data["side"],[0,1]).all()
    return data,proof


def verify_tracks(folder,bundle):
    p=folder/"tracts"/(bundle+".tck")
    d=read(folder/"tracking_complete.json")["bundles"][bundle]
    assert digest(p)==d["sha256"]
    return p,d


def cc4_geometry(sid,path,count):
    lines=nib.streamlines.load(str(path),lazy_load=True).streamlines
    native=np.asarray([af.resample(c) for c in lines])
    assert native.shape==(count,25,3)
    mni=af.RAW/sid/"MNINonLinear"
    pull=mni/"xfms/acpc_dc2standard.nii.gz"
    warp=SameToleranceWarp(pull,mni/"xfms/standard2acpc_dc.nii.gz")
    points=native.reshape(-1,3)
    transformed=warp.transform(points)
    idx=np.linspace(0,len(points)-1,256,dtype=int)
    error=af.validate_direct_warp(sid,points[idx],transformed[idx],pull,mni)
    assert error<=.001
    return transformed.reshape(-1,25,3).astype(np.float32),error


def prepare_one(run,sid,binding,reused,native,cc5_proof):
    folder=run/"inputs"/sid
    folder.mkdir(parents=True,exist_ok=True)
    cache,marker=folder/"features.npz",folder/"complete.json"
    if marker.is_file():
        v=read(marker)
        assert v["subject"]==sid and v["binding"]==binding and v["sha256"]==digest(cache)
        return v
    previous_pilot=previous.PILOT/"subjects"/sid
    cc5_root=previous_pilot if reused else CC5/"tracking"/"subjects"/sid
    d5,p5=source_bundle(cc5_root,"CC_5")
    assert p5["subject"]==sid and cc5_proof["input_sha256"]==p5["cache_sha256"]
    _,t5=verify_tracks(cc5_root,"CC_5")
    assert t5["sha256"]==cc5_proof["track_sha256"]
    g5path=CC5/"inputs"/sid/"features.npz"
    assert digest(g5path)==cc5_proof["sha256"]
    with np.load(g5path,allow_pickle=False) as f:
        g5=f["geometry"]
    assert g5.shape==(t5["count"],25,3)
    if reused:
        cc4_root=previous_pilot
    else:
        cc4_root=run/"tracking"/"subjects"/sid
        af.BatchFslWarp=SameToleranceWarp
        cc.obtain(run/"tracking",sid,native,binding)
    d4,p4=source_bundle(cc4_root,"CC_4")
    assert p4["subject"]==sid
    assert p4["binding"]==(digest(previous.PILOT/"protocol.json") if reused else binding)
    f4,t4=verify_tracks(cc4_root,"CC_4")
    x=d5["track"]
    s=d5["side"].astype(int)
    actual=np.stack((g5[x,s*24],g5[x,(1-s)*24]),axis=1)
    np.testing.assert_allclose(actual,d5["ends"],rtol=0,atol=.0001,err_msg=sid+"/CC_5")
    g4,error=cc4_geometry(sid,f4,t4["count"])
    x=d4["track"]
    s=d4["side"].astype(int)
    actual=np.stack((g4[x,s*24],g4[x,(1-s)*24]),axis=1)
    np.testing.assert_allclose(actual,d4["ends"],rtol=0,atol=.0001,err_msg=sid+"/CC_4")
    geom=np.concatenate((g4,g5))
    label=np.concatenate((d4["label"],d5["label"]))
    assert len(label)>0,(sid,"no eligible four-class fibers")
    tracks=np.r_[d4["track"],d5["track"]+len(g4)]
    side=np.r_[d4["side"],d5["side"]]
    query,near=oriented_neighbor_indices(geom,tracks,side)
    arrays={}
    used_vertices={}
    for h,key in zip("LR",("left","right")):
        vertex=np.r_[d4[h+"_vertex"],d5[h+"_vertex"]]
        bold=np.concatenate((d4[h+"_bold"],d5[h+"_bold"]))
        unique,index,inverse=np.unique(vertex,return_index=True,return_inverse=True)
        np.testing.assert_allclose(bold,bold[index[inverse]],atol=3e-5,rtol=1e-5,
                                   err_msg=sid+"/"+h+" shared surface vertex")
        profiles=isolate_motor(sid,bold[index])
        assert profiles.shape==(len(unique),len(ACTS),18)
        arrays[key+"_bold"]=profiles.reshape(len(unique),FRAMES)
        arrays[key+"_index"]=inverse.astype(np.int32)
        used_vertices[h]=len(unique)
    origin=np.repeat(np.arange(2,dtype=np.uint8),[len(d4["label"]),len(d5["label"])])
    tmp=folder/"features.tmp.npz"
    np.savez_compressed(tmp,geometry=geom,query=query.astype(np.int32),neighbors=near,labels=label,
        lower_limb=np.isin(label,[1,3]),bundle_source=origin,tracked_index=tracks,**arrays)
    tmp.replace(cache)
    report=dict(subject=sid,binding=binding,sha256=digest(cache),counts=np.bincount(label,minlength=4).tolist(),
        per_bundle={b:np.bincount(d["label"],minlength=4).tolist()
                    for b,d in zip(SOURCES,(d4,d5))},used_vertices=used_vertices,
        track_sha256={b:d["sha256"] for b,d in zip(SOURCES,(t4,t5))},
        cc4_warp_fsl_error_mm=error,reused_CC4=reused)
    save(marker,report)
    return report


def prepare(run,plan,binding):
    ids,_,reused,native,cc5=source()
    assert ids==plan["subjects"] and reused==plan["reused_CC4"]
    order=reused+[s for s in ids if s not in set(reused)]
    records,errors={},{}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures={pool.submit(prepare_one,run,s,binding,s in reused,native[s],cc5[s]):s for s in order}
        for job in as_completed(futures):
            s=futures[job]
            try:
                records[s]=job.result()
            except Exception:
                errors[s]=traceback.format_exc()
                save(run/"preparation_errors.json",errors)
                print(errors[s],flush=True)
            status(run,"preparing",verified=len(records),failed=len(errors),total=len(ids),last_subject=s)
    if errors:
        raise RuntimeError("Training requires verified data for all 200")
    counts=np.array([records[s]["counts"] for s in ids])
    by_fold={}
    for f in plan["folds"]:
        train=counts[np.isin(ids,f["train"])].sum(0)
        test=counts[np.isin(ids,f["test"])].sum(0)
        assert np.min(train)>0 and np.min(test)>0, (f["fold"],train,test)
        by_fold[str(f["fold"])]=dict(train=train.tolist(),test=test.tolist())
    save(run/"inputs_verified.json",dict(complete=True,binding=binding,subjects=records,
         counts=counts.sum(0).tolist(),subjects_by_class=(counts>0).sum(0).tolist(),
         subjects_all_four=int((counts>0).all(1).sum()),fold_class_counts=by_fold))


class Pool(previous.Pool):
    def fmri(self,rows,logits,relative,enabled):
        coords=self.coords[rows]
        if relative:
            ends=coords.reshape(-1,2,3)
            coords=(ends-ends[:,:1]).reshape(-1,6)
        if enabled:
            signal=self.torch.stack((self.left_bold[self.left_index[rows].long()],
                                     self.right_bold[self.right_index[rows].long()]),dim=1)
        else:
            signal=self.torch.zeros((len(rows),2,FRAMES),dtype=self.torch.float32)
        return logits[rows],coords,signal


def make_evidence(trainer,base):
    original=trainer.original.FrozenNeiDirichletEvidence
    torch=trainer.torch

    class FourClassEvidence(original):
        def forward_cached(self,logits,endpoint,bold):
            x=torch.cat((self.endpoint(endpoint),self.fmri(bold)),dim=1)
            e=torch.nn.functional.softplus(self.evidence_head(x))
            self._alpha=e+1.
            log_probs=self._alpha.log()-self._alpha.sum(1,keepdim=True).log()
            centered=log_probs-log_probs.mean(1,keepdim=True)
            strength=e.sum(1,keepdim=True)
            prior=self.log_prior_strength.exp().clamp(.1,100.)
            gate=strength/(strength+self._alpha.shape[1]*prior)
            correction=gate*self.max_correction*torch.tanh(centered/self.max_correction)
            self.last_correction=correction.detach()
            return logits+correction

    return FourClassEvidence(4,base,max_correction=2.)


def preflight(run,binding):
    _,_,_,native,cc5=source()
    row=prepare_one(run,"3001",binding,True,native["3001"],cc5["3001"])
    trainer,torch=previous.torch_modules()
    p=Pool(torch,[run/"inputs/3001/features.npz"])
    rows=torch.cat([torch.where(p.labels==c)[0][:8] for c in range(4)])
    assert len(rows)==32 and torch.bincount(p.labels[rows],minlength=4).tolist()==[8]*4
    base=trainer.original.Neighbor3DLogits(4,k=20)
    x,n=p.dMRI(rows,True)
    loss=torch.nn.functional.cross_entropy(base(x,n),p.labels[rows])
    loss.backward()
    m=make_evidence(trainer,base).eval()
    with torch.no_grad():
        z=base(x,n)
        logits=torch.zeros((len(p.labels),4))
        logits[rows]=z
        inputs=p.fmri(rows,logits,True,True)
        assert inputs[-1].shape==(len(rows),2,FRAMES)
        torch.testing.assert_close(m.forward_cached(*inputs),z,atol=0,rtol=0)
        m.evidence_head[-1].bias.copy_(torch.tensor([.3,-.15,.12,-.2]))
        b=m.forward_cached(*inputs)
        torch.testing.assert_close(b.log_softmax(1),m(x,n,*inputs[1:]),atol=1e-6,rtol=1e-6)
        assert (z-b).abs().max().item()>0
    with TemporaryDirectory(prefix="fourclass_smoke_",dir=run) as scratch:
        stage=Path(scratch)
        for arm in ARMS[1:]:
            trainer.fit(stage,stage/"fold_test"/arm,make_evidence(trainer,base),
                     lambda i:p.fmri(i,logits,True,arm=="motor_evidence"),
                     p.labels,rows,arm,1,42,binding)
    save(run/"preflight.json",dict(passed=True,binding=binding,case=row,forwards_equivalent=True,
                                  optimizer_updates=["zero_bold","motor_evidence"],gpus=0))


def metrics(y,prob,subject):
    pred=prob.argmax(1)
    return dict(accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
         macro_f1=float(f1_score(y,pred,average="macro")),weighted_f1=float(f1_score(y,pred,average="weighted")),
         macro_auc=float(roc_auc_score(y,prob,multi_class="ovr",average="macro")),
         subject_mean_accuracy=float(np.mean([np.mean(y[subject==s]==pred[subject==s]) for s in np.unique(subject)])),
         class_recall=recall_score(y,pred,average=None,labels=range(4),zero_division=0).tolist(),
         confusion=confusion_matrix(y,pred,labels=range(4)).tolist(),rows=len(y))


def compare(run,p,trainer,group,relative,fold,binding):
    torch=trainer.torch
    f=fold["fold"]
    base_dir=run/group/f"fold_{f}"
    seed=42+f
    train_rows=torch.from_numpy(np.flatnonzero(p.row_fold!=f))
    test=torch.from_numpy(np.flatnonzero(p.row_fold==f))
    assert len(p.subject[train_rows].unique())==160 and len(p.subject[test].unique())==40
    status(run,"training",group=group,fold=f,stage="dmri",train_rows=len(train_rows),test_rows=len(test))
    torch.manual_seed(seed)
    net=trainer.fit(run,base_dir/"dmri",trainer.original.Neighbor3DLogits(4,k=20),
        lambda i:p.dMRI(i,relative),p.labels,train_rows,"dmri",EPOCHS["dmri"],seed,binding+"/"+group+"/dmri")
    z=trainer.inference(net,lambda i:p.dMRI(i,relative),torch.arange(len(p.labels)))
    probabilities={"dmri":z[test].softmax(1).numpy()}
    for arm in ARMS[1:]:
        status(run,"training",group=group,fold=f,stage=arm,train_rows=len(train_rows),test_rows=len(test))
        torch.manual_seed(seed)
        model=trainer.fit(run,base_dir/arm,make_evidence(trainer,net),
              lambda i:p.fmri(i,z,relative,arm=="motor_evidence"),p.labels,train_rows,arm,
              EPOCHS[arm],seed,binding+"/"+group+"/"+arm)
        out=trainer.inference(model.forward_cached,lambda i:p.fmri(i,z,relative,arm=="motor_evidence"),test)
        probabilities[arm]=out.softmax(1).numpy()
    y=p.labels[test].numpy()
    subject=p.subject[test].numpy()
    scores={a:metrics(y,v,subject) for a,v in probabilities.items()}
    delta={m:scores["motor_evidence"][m]-scores["zero_bold"][m] for m in METRICS}
    tmp=base_dir/"held_out.tmp.npz"
    np.savez_compressed(tmp,rows=test.numpy(),subject=subject,label=y,**probabilities)
    tmp.replace(base_dir/"held_out.npz")
    result=dict(fold=f,models=scores,motor_minus_zero=delta)
    save(base_dir/"metrics.json",result)
    return result


def mean_sd(records):
    return {m:dict(mean=float(np.mean([r[m] for r in records])),
                   sd=float(np.std([r[m] for r in records],ddof=1))) for m in METRICS}


def train(run,plan,binding):
    trainer,torch=previous.torch_modules()
    proof=read(run/"inputs_verified.json")
    ids=plan["subjects"]
    assert proof["complete"] and proof["binding"]==binding and len(ids)==200 and set(proof["subjects"])==set(ids)
    paths=[]
    for sid in ids:
        path=run/"inputs"/sid/"features.npz"
        record=proof["subjects"][sid]
        assert record==read(path.with_name("complete.json")) and record["sha256"]==digest(path)
        paths.append(path)
    data=Pool(torch,paths)
    assert torch.bincount(data.labels,minlength=4).tolist()==proof["counts"]
    fold_of_subject={s:f["fold"] for f in plan["folds"] for s in f["test"]}
    data.row_fold=np.array([fold_of_subject[ids[i]] for i in data.subject.tolist()])
    binding+="/"+digest(run/"inputs_verified.json")
    folds={group:[] for group in GEOMETRIES}
    for f in plan["folds"]:
        for group,relative in GEOMETRIES.items():
            folds[group].append(compare(run,data,trainer,group,relative,f,binding))
            save(run/"comparison_summary.json",dict(complete=False,subjects=200,class_counts=proof["counts"],
                                                    labels=list(AREAS),folds=folds))
    summary={g:dict(models={a:mean_sd([r["models"][a] for r in rs]) for a in ARMS},
                    motor_minus_zero=mean_sd([r["motor_minus_zero"] for r in rs]),
                    macro_f1_wins=sum(r["motor_minus_zero"]["macro_f1"]>0 for r in rs))
             for g,rs in folds.items()}
    save(run/"comparison_summary.json",dict(complete=True,subjects=200,labels=list(AREAS),
          class_counts=proof["counts"],folds=folds,results=summary))
    save(run/"ALL_FOURCLASS_COMPLETE.json",dict(complete=True,subjects=200,
          summary_sha256=digest(run/"comparison_summary.json"),finished=str(datetime.now())))
    status(run,"complete",groups=list(GEOMETRIES),folds=5)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--train",action="store_true")
    a=p.parse_args()
    run=a.run
    plan,binding=protocol(run)
    if a.preflight:
        preflight(run,binding)
        return
    if a.train:
        train(run,plan,binding)
        return
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"ALL_FOURCLASS_COMPLETE.json").exists():
            return
        save(run/"launch.json",dict(pid=os.getpid(),started=str(datetime.now()),gpus=0,workers=WORKERS))
        assert read(run/"preflight.json")["binding"]==binding
        try:
            status(run,"preparing",verified=0,total=200)
            prepare(run,plan,binding)
            child=[sys.executable,"-u",str(Path(__file__).resolve()),"--run",str(run),"--train"]
            subprocess.run(child,check=True)
            assert read(run/"ALL_FOURCLASS_COMPLETE.json")["complete"]
        except Exception:
            status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main()
