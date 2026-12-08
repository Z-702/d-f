"""Matched dual-endpoint Evidence tests for the complete 200-subject CC_5 cohort."""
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

ROOT = Path("/data01/zixi/ISBI/result")
PILOT = ROOT / "chcp_cc_motor_pilot_20261121"
AF = ROOT / "chcp_af_brainnetome200_all_eligible_20261120"
SMALL = ROOT / "chcp_cc5_evidence_20261121"
sys.path.insert(0, str(AF/"code"))
from prepare_brainnetome import SHARED, af, read, save, digest, check_shared, oriented_neighbor_indices

sys.path.insert(0, str(PILOT/"code"))
import cc_motor_pilot as pilot_code
import cc_track as tracking_code

# The 200-person experiment only generates the CC_5 candidate bundle.
pilot_code.BUNDLES = tracking_code.BUNDLES = ("CC_5",)
PREP_WORKERS = 6
ARMS = ("dmri", "zero_bold", "motor_evidence")
LABELS = ("M1_M1", "S1_S1")
GROUPS = {"full_CC5":False, "matched_lower_limb":True}
EPOCHS = dict(dmri=30,zero_bold=20,motor_evidence=20)


def status(run, phase, **fields):
    value=dict(phase=phase,pid=os.getpid(),gpus=0,updated=str(datetime.now()),**fields)
    save(run/"workflow_status.json",value)
    print(value,flush=True)


def source_cohort():
    ids,folds,_=check_shared(SHARED)
    summary=PILOT/"summary.json"
    verified=read(PILOT/"ALL_CC_PILOT_COMPLETE.json")
    assert verified["complete"] and verified["subjects"]==30
    assert digest(summary)==verified["summary_sha256"]
    reuse=["3001",*read(summary)["subjects"]]
    assert len(reuse)==len(set(reuse))==31 and set(reuse)<=set(ids)
    proof=read(AF/"ALL_200_BRAINNETOME_VERIFIED.json")
    manifest=AF/"input_manifest.json"
    assert proof["complete"] and proof["subjects"]==200 and digest(manifest)==proof["manifest_sha256"]
    records=read(manifest)["subjects"]
    assert set(records)==set(ids)
    split=[dict(fold=f["fold"],train=f["train_subjects"],test=f["test_subjects"]) for f in folds]
    return ids,split,reuse,records


def protocol(run):
    ids,folds,reuse,_=source_cohort()
    source=PILOT/"protocol.json"
    proof=read(PILOT/"ALL_CC_PILOT_COMPLETE.json")
    archive=ROOT/"chcp200_evidence_regularization_5fold_20261112/code"
    pinned=[Path(__file__), AF/"code/prepare_brainnetome.py", AF/"code/train_brainnetome.py",
            archive/"utils/model.py", archive/"novel_fusion_batch2_models.py",
            archive/"novel_fusion_models.py",PILOT/"code/cc_track.py",PILOT/"code/cc_motor_pilot.py"]
    value=dict(subjects=ids,folds=folds,reused_source_subjects=reuse,matched_policy="use every eligible matched fiber; record subjects without a matched endpoint",primary="matched_lower_limb",groups=GROUPS,
        epochs=EPOCHS,labels=list(LABELS),source_run=str(PILOT),pilot_summary_sha256=proof["summary_sha256"],
        pilot_protocol_sha256=digest(source),native_AF_manifest_sha256=digest(AF/"input_manifest.json"),
        small_cache_protocol_sha256=digest(SMALL/"experiment_protocol.json"),subgroup_parcels=[["A4ll_L","A4ll_R"],["A1/2/3ll_L","A1/2/3ll_R"]],
        relative_geometry="subtract left endpoint from both endpoints, target curve and all its neighbors",
        coordinate_control="same geometry and endpoint coordinates, two 288-frame zero BOLD traces",
        samples="all verified rows of each group; held-out subjects throughout",neighbors=20,
        batch_size=64,cpu_threads=4,preprocessing_workers=PREP_WORKERS,gpus=0,
        code_sha256={p.name:digest(p) for p in pinned})
    path=run/"experiment_protocol.json"
    if path.exists():
        assert read(path)==value
    else:
        save(path,value)
    return value,digest(path)


def prepare_one(run,sid,binding,record,reusable):
    folder=run/"inputs"/sid
    folder.mkdir(parents=True,exist_ok=True)
    cache=folder/"features.npz"
    marker=folder/"complete.json"
    if marker.exists():
        record=read(marker)
        assert record["subject"]==sid and record["binding"]==binding and digest(cache)==record["sha256"]
        return record
    if reusable:
        source=PILOT/"subjects"/sid
        proof=read(source/"complete.json")
        assert proof["binding"]==digest(PILOT/"protocol.json")
    else:
        new_source=run/"tracking"
        proof=pilot_code.obtain(new_source,sid,record,binding)
        source=new_source/"subjects"/sid
        assert proof["binding"]==binding
    assert proof["subject"]==sid
    features=source/"eligible_fibers.npz"
    assert digest(features)==proof["cache_sha256"]
    tracks=source/"tracts/CC_5.tck"
    track_proof=read(source/"tracking_complete.json")
    assert track_proof["subject"]==sid and digest(tracks)==track_proof["bundles"]["CC_5"]["sha256"]
    if reusable:
        previous=SMALL/"inputs"/sid
        old=read(previous/"complete.json")
        old_source=previous/"features.npz"
        assert old["binding"]==digest(SMALL/"experiment_protocol.json")
        assert old["subject"]==sid and old["input_sha256"]==proof["cache_sha256"]
        assert old["track_sha256"]==track_proof["bundles"]["CC_5"]["sha256"]
        assert digest(old_source)==old["sha256"]
        expected=[proof["bundles"]["CC_5"]["BOLD_QC"][c]["usable"] for c in LABELS]
        assert old["counts"]["full_CC5"]==expected and sum(expected)>0
        if not cache.is_symlink():
            assert not cache.exists()
            cache.symlink_to(old_source)
        assert cache.resolve()==old_source
        result=dict(old,binding=binding,reused=True)
        save(marker,result)
        return result
    with np.load(features,allow_pickle=False) as data:
        index,side,y=(data["CC_5_"+k] for k in ("track_index","native_left_endpoint_index","label"))
        end_xyz=data["CC_5_ends_mni"]
        p=data["CC_5_parcels"]
        bold={h:data[h+"_BOLD"] for h in "LR"}
        vertex={h:data["CC_5_"+h+"_bold_index"] for h in "LR"}
    subgroup=(p==["A4ll_L","A4ll_R"]).all(1)|(p==["A1/2/3ll_L","A1/2/3ll_R"]).all(1)
    assert np.isin(y,[0,1]).all() and np.isin(side,[0,1]).all()
    assert len(index)==len(np.unique(index))==len(side)==len(y)==len(end_xyz)
    assert all(np.all((i>=0)&(i<len(bold[h]))) for h,i in vertex.items())
    assert all(len(i)==len(y) for i in vertex.values())
    assert all(v.shape[1:]==(288,) and np.isfinite(v).all() for v in bold.values())
    expected=[proof["bundles"]["CC_5"]["BOLD_QC"][c]["usable"] for c in LABELS]
    assert np.bincount(y,minlength=2).tolist()==expected
    counts=dict(full_CC5=expected,matched_lower_limb=np.bincount(y[subgroup],minlength=2).tolist())
    assert sum(counts["full_CC5"])>0, (sid,counts)
    curves=np.asarray([af.resample(c) for c in nib.streamlines.load(str(tracks),lazy_load=True).streamlines])
    assert len(curves)==track_proof["bundles"]["CC_5"]["count"]
    mni=af.RAW/sid/"MNINonLinear"
    warp=af.BatchFslWarp(mni/"xfms/acpc_dc2standard.nii.gz",mni/"xfms/standard2acpc_dc.nii.gz")
    geom=warp.transform(curves.reshape(-1,3)).reshape(-1,25,3).astype(np.float32)
    actual=np.stack((geom[index,side.astype(int)*24],geom[index,(1-side.astype(int))*24]),axis=1)
    np.testing.assert_allclose(actual,end_xyz,rtol=0,atol=1e-4)
    query,near=oriented_neighbor_indices(geom,index,side)
    assert np.isfinite(geom).all() and not (near%len(geom)==index[:,None]).any()
    tmp=folder/"features.tmp.npz"
    np.savez_compressed(tmp,geometry=geom,query=query.astype(np.int32),neighbors=near,
         labels=y,lower_limb=subgroup,left_bold=bold["L"],right_bold=bold["R"],
         left_index=vertex["L"],right_index=vertex["R"])
    tmp.replace(cache)
    record=dict(subject=sid,binding=binding,counts=counts,input_sha256=proof["cache_sha256"],
                track_sha256=track_proof["bundles"]["CC_5"]["sha256"],sha256=digest(cache),reused=False)
    save(marker,record)
    return record


def prepare(run,config,binding):
    ids,_,reuse,records=source_cohort()
    assert ids==config["subjects"] and reuse==config["reused_source_subjects"]
    order=reuse+[s for s in ids if s not in reuse]
    counts,errors={},{}
    with ProcessPoolExecutor(max_workers=PREP_WORKERS) as pool:
        futures={pool.submit(prepare_one,run,sid,binding,records[sid],sid in reuse):sid for sid in order}
        for f in as_completed(futures):
            sid=futures[f]
            try:
                counts[sid]=f.result()
            except Exception:
                errors[sid]=traceback.format_exc()
                save(run/"preparation_errors.json",errors)
                print(sid,errors[sid],flush=True)
            status(run,"preparing",verified=len(counts),failed=len(errors),total=len(ids),last_subject=sid)
    if errors:
        raise RuntimeError("Training requires all 200 verified full-CC5 inputs")
    assert set(counts)==set(ids)
    payload=dict(complete=True,source_binding=binding,subjects=counts,rows={g:
          np.sum([r["counts"][g] for r in counts.values()],axis=0).tolist() for g in GROUPS},
        nonempty_subjects={g:sum(sum(r["counts"][g])>0 for r in counts.values()) for g in GROUPS},
        both_class_subjects={g:sum(min(r["counts"][g])>0 for r in counts.values()) for g in GROUPS})
    save(run/"inputs_verified.json",payload)


def torch_modules():
    import train_brainnetome as trainer
    trainer.setup_cpu()
    return trainer,trainer.torch


class Pool:
    """Keep compact per-fiber and per-vertex arrays, gather neighborhoods by minibatch."""

    def __init__(self,torch,paths):
        pieces={k:[] for k in ("geometry","query","neighbors","labels","lower_limb",
                               "left_bold","right_bold","left_index","right_index","subject")}
        offset=left=right=0
        for subject,path in enumerate(paths):
            with np.load(path,allow_pickle=False) as z:
                g=z["geometry"]
                v=np.concatenate((g,g[:,::-1])).transpose(0,2,1)
                n=len(z["labels"])
                pieces["geometry"].append(np.ascontiguousarray(v/100.,dtype=np.float32))
                pieces["query"].append(z["query"]+offset)
                pieces["neighbors"].append(z["neighbors"]+offset)
                for k in ("labels","lower_limb","left_bold","right_bold"):
                    pieces[k].append(z[k])
                pieces["left_index"].append(z["left_index"]+left)
                pieces["right_index"].append(z["right_index"]+right)
                pieces["subject"].append(np.full(n,subject,dtype=np.int32))
                offset+=len(v)
                left+=len(z["left_bold"])
                right+=len(z["right_bold"])
        self.torch=torch
        for k,values in pieces.items():
            setattr(self,k,torch.from_numpy(np.concatenate(values)))
        self.coords=self.geometry[self.query.long()][:,:,[0,24]].transpose(1,2).reshape(-1,6)

    def dMRI(self,rows,relative):
        x=self.geometry[self.query[rows].long()]
        n=self.geometry[self.neighbors[rows].long()]
        if relative:
            a=x[:,:,:1]
            return x-a,n-a[:,None]
        return x,n

    def fmri(self,rows,logits,relative,enabled):
        coords=self.coords[rows]
        if relative:
            ends=coords.reshape(-1,2,3)
            coords=(ends-ends[:,:1]).reshape(-1,6)
        if enabled:
            signal=self.torch.stack((self.left_bold[self.left_index[rows].long()],
                                     self.right_bold[self.right_index[rows].long()]),dim=1)
        else:
            signal=self.torch.zeros((len(rows),2,288),dtype=self.torch.float32)
        return logits[rows],coords,signal


def evidence(trainer,backbone):
    original=trainer.original.FrozenNeiDirichletEvidence
    torch=trainer.torch

    class CachedBilateralEvidence(original):
        def forward_cached(self,base_logits,endpoint,bold):
            features=torch.cat((self.endpoint(endpoint),self.fmri(bold)),dim=1)
            amount=torch.nn.functional.softplus(self.evidence_head(features))
            self._alpha=amount+1.
            log_mean=self._alpha.log()-self._alpha.sum(1,keepdim=True).log()
            centered=log_mean-log_mean.mean(1,keepdim=True)
            strength=amount.sum(1,keepdim=True)
            prior=self.log_prior_strength.exp().clamp(.1,100.)
            reliability=strength/(strength+self._alpha.shape[1]*prior)
            correction=reliability*self.max_correction*torch.tanh(centered/self.max_correction)
            self.last_correction=correction.detach()
            return base_logits+correction

    return CachedBilateralEvidence(2,backbone,max_correction=2.)


def preflight(run,binding):
    trainer,torch=torch_modules()
    _,_,_,records=source_cohort()
    sample=prepare_one(run,"3001",binding,records["3001"],True)
    p=Pool(torch,[run/"inputs/3001/features.npz"])
    rows=torch.cat([torch.where(p.lower_limb & (p.labels==c))[0][:8] for c in (0,1)])
    assert len(rows)==16
    base=trainer.original.Neighbor3DLogits(2,k=20)
    x,n=p.dMRI(rows,True)
    z=base(x,n)
    torch.nn.functional.cross_entropy(z,p.labels[rows]).backward()
    m=evidence(trainer,base).eval()
    with torch.no_grad():
        z=base(x,n)
        _,coord,bold=p.fmri(rows,torch.empty((len(p.labels),2)),True,True)
        torch.testing.assert_close(m.forward_cached(z,coord,bold),z,rtol=0,atol=0)
        # Make the residual nonzero before testing equivalence with the inherited full forward.
        m.evidence_head[-1].bias.copy_(torch.tensor([.3,-.15]))
        from_cache=m.forward_cached(z,coord,bold)
        actual=m(x,n,coord,bold)
        torch.testing.assert_close(from_cache.log_softmax(1),actual,rtol=1e-6,atol=1e-6)
        assert (from_cache-z).abs().max().item()>0 and not m.frozen.training
    with TemporaryDirectory(prefix="cc5_gradient_",dir=run) as scratch:
        stage=Path(scratch)
        train_rows=rows.numpy()
        logits=torch.zeros((len(p.labels),2))
        logits[rows]=z
        for arm in ("zero_bold","motor_evidence"):
            module=evidence(trainer,base)
            trainer.fit(stage,stage/"fold_test"/arm,module,
               lambda index:p.fmri(index,logits,True,arm=="motor_evidence"),
               p.labels,train_rows,arm,1,42,binding)
    save(run/"preflight.json",dict(passed=True,subject="3001",case=sample,binding=binding,
         original_bilateral_forward_verified=True,frozen_backbone_verified=True,gpus=0))


def compute_group(run,trainer,p,group,fold_id,rows,relative,binding):
    torch=trainer.torch
    f=fold_id
    mode=torch.where(rows)[0]
    train=np.flatnonzero(rows.numpy() & (p.row_fold!=f))
    test=torch.from_numpy(np.flatnonzero(rows.numpy() & (p.row_fold==f)))
    participants=p.subject[mode].unique().numpy()
    test_groups=set(p.subject[test].tolist())
    train_groups=set(p.subject[train].tolist())
    assert len(train_groups)+len(test_groups)==len(participants) and not train_groups&test_groups
    if not relative:
        assert len(train_groups)==160 and len(test_groups)==40
    assert len(torch.unique(p.labels[test]))==len(torch.unique(p.labels[train]))==2
    path=run/group/f"fold_{f}"
    seed=42+f
    status(run,"training",group=group,fold=f,stage="dmri",training_rows=len(train),test_rows=len(test))
    torch.manual_seed(seed)
    base=trainer.fit(run,path/"dmri",trainer.original.Neighbor3DLogits(2,k=20),
        lambda b:p.dMRI(b,relative),p.labels,train,"dmri",EPOCHS["dmri"],seed,binding+"/"+group+"/dmri")
    base_logits=torch.zeros((len(p.labels),2),dtype=torch.float32)
    base_logits[mode]=trainer.inference(base,lambda b:p.dMRI(b,relative),mode)
    prob={"dmri":base_logits[test].softmax(1)[:,1].numpy()}
    for arm in ("zero_bold","motor_evidence"):
        status(run,"training",group=group,fold=f,stage=arm,training_rows=len(train),test_rows=len(test))
        torch.manual_seed(seed)
        model=trainer.fit(run,path/arm,evidence(trainer,base),
            lambda b:p.fmri(b,base_logits,relative,arm=="motor_evidence"),p.labels,train,arm,EPOCHS[arm],
            seed,binding+"/"+group+"/"+arm)
        pred=trainer.inference(model.forward_cached,
            lambda b:p.fmri(b,base_logits,relative,arm=="motor_evidence"),test)
        prob[arm]=pred.softmax(1)[:,1].numpy()
    y=p.labels[test].numpy()
    subjects=p.subject[test].numpy()
    metrics={k:trainer.original.metric_record(y,v,subjects) for k,v in prob.items()}
    delta={k:metrics["motor_evidence"][k]-metrics["zero_bold"][k] for k in trainer.METRICS}
    path.mkdir(parents=True,exist_ok=True)
    temp=path/"held_out_predictions.tmp.npz"
    np.savez_compressed(temp,rows=test.numpy(),label=y,subject=subjects,**prob)
    temp.replace(path/"held_out_predictions.npz")
    save(path/"metrics.json",dict(fold=f,models=metrics,motor_minus_zero=delta))
    return dict(fold=f,train_subjects=len(train_groups),test_subjects=len(test_groups),models=metrics,motor_minus_zero=delta)


def train(run,config,binding):
    trainer,torch=torch_modules()
    proof=read(run/"inputs_verified.json")
    ids=config["subjects"]
    assert proof["complete"] and proof["source_binding"]==binding and set(proof["subjects"])==set(ids)
    paths=[]
    for sid in ids:
        path=run/"inputs"/sid/"features.npz"
        assert proof["subjects"][sid]==read(path.with_name("complete.json"))
        assert proof["subjects"][sid]["sha256"]==digest(path)
        paths.append(path)
    p=Pool(torch,paths)
    fold_by_id={s:f["fold"] for f in config["folds"] for s in f["test"]}
    p.row_fold=np.array([fold_by_id[ids[i]] for i in p.subject.tolist()])
    train_binding=binding+"/"+digest(run/"inputs_verified.json")
    expected={g:torch.bincount(p.labels[p.lower_limb] if rel else p.labels,minlength=2).tolist()
              for g,rel in GROUPS.items()}
    assert proof["rows"]==expected
    results={g:[] for g in GROUPS}
    for f in range(1,6):
        for name,relative in GROUPS.items():
            rows=p.lower_limb if relative else torch.ones(len(p.labels),dtype=torch.bool)
            result=compute_group(run,trainer,p,name,f,rows,relative,train_binding)
            results[name].append(result)
            save(run/"comparison_summary.json",dict(complete=False,subjects=200,per_group_subjects=proof["nonempty_subjects"],rows=expected,folds=results))
    metrics={}
    for group,folds in results.items():
        assert len(folds)==5
        metrics[group]=dict(models={arm:trainer.moments([f["models"][arm] for f in folds])
                                      for arm in ARMS},
            motor_minus_zero=trainer.moments([f["motor_minus_zero"] for f in folds]),
            accuracy_wins=sum(f["motor_minus_zero"]["accuracy"]>0 for f in folds),
            balanced_accuracy_wins=sum(f["motor_minus_zero"]["balanced_accuracy"]>0 for f in folds))
    save(run/"comparison_summary.json",dict(complete=True,subjects=200,per_group_subjects=proof["nonempty_subjects"],rows=expected,folds=results,means=metrics))
    save(run/"ALL_CC5_EVIDENCE_COMPLETE.json",dict(complete=True,subjects=200,groups=list(GROUPS),
         completed_folds=5,summary_sha256=digest(run/"comparison_summary.json"),finished=str(datetime.now())))
    status(run,"complete",completed_folds=5)


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--run",required=True,type=Path)
    args.add_argument("--preflight",action="store_true")
    args.add_argument("--train",action="store_true")
    opt=args.parse_args()
    run=opt.run
    config,binding=protocol(run)
    if opt.preflight:
        preflight(run,binding)
        return
    if opt.train:
        train(run,config,binding)
        return
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"ALL_CC5_EVIDENCE_COMPLETE.json").exists():
            return
        save(run/"launch.json",dict(pid=os.getpid(),started=str(datetime.now()),gpus=0,workers=PREP_WORKERS))
        assert read(run/"preflight.json")["passed"] and read(run/"preflight.json")["binding"]==binding
        try:
            status(run,"preparing",verified=0,total=len(config["subjects"]))
            prepare(run,config,binding)
            entry=[sys.executable,"-u",str(Path(__file__).resolve()),"--run",str(run)]
            subprocess.run([*entry,"--train"],check=True)
            assert read(run/"ALL_CC5_EVIDENCE_COMPLETE.json")["complete"]
        except Exception:
            status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main()
