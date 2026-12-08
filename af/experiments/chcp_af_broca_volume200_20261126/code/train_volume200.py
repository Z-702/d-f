"""Prepare Broca WM3mm labels for shared CHCP200 and compare TractCloud with Evidence."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

ROOT=Path("/data01/zixi/ISBI/result")
VOLUME=ROOT/"chcp_af_broca_volume20_20261126"
SURFACE=ROOT/"chcp_af_freesurfer_broca_pilot_20261126"
LANGUAGE=ROOT/"chcp_af_frontal_language_cst_input200_20261123"
sys.path[:0]=[str(VOLUME/"code"),str(LANGUAGE/"code")]
import compare_volume as volume
import broca_pilot as surface
import frontal_language as language
from prepare_brainnetome import SHARED, check_shared, oriented_neighbor_indices

TRACKS=volume.TRACKS
read,save,digest=volume.read,volume.save,volume.digest
AF=language.AF
WORKERS=10
SCHEDULE={"dmri":30,"evidence":20}
METRICS=("accuracy","balanced_accuracy","macro_f1","weighted_f1","auc","subject_mean_accuracy")


def status(run,phase,**fields):
    payload=dict(phase=phase,pid=os.getpid(),gpus=0,updated=str(datetime.now()),**fields)
    save(run/"workflow_status.json",payload)
    print(payload,flush=True)


def configure(run):
    subjects,folds,_=check_shared(SHARED)
    assert len(subjects)==len(set(subjects))==200
    assert sorted(s for f in folds for s in f["test_subjects"])==sorted(subjects)
    assert [f["fold"] for f in folds]==[1,2,3,4,5]
    for f in folds:
        assert len(f["test_subjects"])==40 and set(f["train_subjects"])==set(subjects)-set(f["test_subjects"])
    native_protocol=TRACKS/"preparation_protocol.json"
    native_manifest=TRACKS/"input_manifest.json"
    upstream=read(TRACKS/"ALL_200_BRAINNETOME_VERIFIED.json")
    assert upstream["complete"] and upstream["subjects"]==200
    assert upstream["manifest_sha256"]==digest(native_manifest)
    assert upstream["preparation_protocol_sha256"]==digest(native_protocol)
    track={r["subject"]:r for r in read(native_protocol)["items"]}
    geometry=read(native_manifest)["subjects"]
    assert set(subjects)==set(track)==set(geometry)
    old=VOLUME/"summary.json"
    assert read(VOLUME/"PILOT_COMPLETE.json")["summary_sha256"]==digest(old)
    previous={r["subject"]:r for r in read(old)["records"]}
    assert len(previous)==20 and set(previous)<=set(subjects)
    missing={}
    for s in subjects:
        t1=AF.RAW/s/"T1w"
        fs=t1/s
        paths=[Path(track[s]["track"]),TRACKS/"subjects"/s/"features.npz",
               t1/"Diffusion/nodif_brain_mask.nii.gz",
               fs/"mri/orig.mgz",fs/"mri/aseg.mgz",fs/"mri/ribbon.mgz"]
        for h,token in (("lh","L"),("rh","R")):
            paths.extend((fs/"label"/f"{h}.aparc.annot",fs/"label"/f"{h}.cortex.label",
                          fs/"surf"/f"{h}.white",fs/"surf"/f"{h}.pial",
                          t1/"Native"/f"{s}.{token}.white.native.surf.gii",
                          AF.RAW/s/"MNINonLinear/fsaverage_LR32k"/f"{s}.{token}.midthickness.32k_fs_LR.surf.gii"))
        bad=[str(p) for p in paths if not p.is_file() or p.stat().st_size==0]
        _,_,_,no_language=AF.language_input(s)
        if bad or no_language:
            missing[s]=bad+no_language
    save(run/"inventory.json",dict(total=200,ready=200-len(missing),missing=missing))
    assert not missing,missing
    original=language.bilateral
    trainer=ROOT/"chcp_af_brainnetome200_all_eligible_20261120/code/train_brainnetome.py"
    dependencies=(Path(__file__),Path(volume.__file__),Path(surface.__file__),Path(language.__file__),
                  Path(AF.__file__),Path(original.__file__),trainer,
                  TRACKS/"code/prepare_brainnetome.py",native_manifest,native_protocol,old,SHARED/"folds.json")
    plan=dict(subjects=subjects, folds=folds, labels=["adjacent_non_broca","broca"], epochs=SCHEDULE,
             source_labels="verified CST WM3mm volume; Broca versus the same adjacent precentral/parsorbitalis control",
             geometry="full absolute MNI 25 points and 20 distinct nearest same-subject AF neighbors",
             evidence="original bilateral endpoint+Dirichlet Evidence; Language AP Story18 followed by Math18 per endpoint",
             row_policy="matched finite two-endpoint BOLD and unique frontal endpoint; all such rows",
             prepared_volume_reuse=sorted(previous),code={str(p.resolve()):digest(p) for p in dependencies},
             gpus=0,cpu_prep_workers=WORKERS,final_checkpoint=True)
    path=run/"protocol.json"
    if path.exists():
        assert read(path)==plan
    else:
        save(path,plan)
    return plan,digest(path),previous,track,geometry


def labels(run,sid,item,old):
    if old:
        case=old
        path=VOLUME/"subjects"/sid/"mapping_pairs.npz"
    else:
        d=run/"volume"
        marker=d/"subjects"/sid/"summary.json"
        if marker.is_file():
            case=read(marker)
        else:
            surface_dir=run/"surface_screen"
            marker_surface=surface_dir/"subjects"/sid/"qc.json"
            prior=read(marker_surface) if marker_surface.is_file() else surface.process(surface_dir,item)
            pilot_root=volume.PILOT
            try:
                volume.PILOT=surface_dir
                case=volume.subject_case(d,item,prior)
            finally:
                volume.PILOT=pilot_root
        path=d/"subjects"/sid/"mapping_pairs.npz"
    assert digest(path)==case["pairs_sha256"] and case["tracks"]==item["count"]
    with np.load(path,allow_pickle=False) as z:
        y,side,ids=(z[k] for k in ("volume_label","volume_side","source_streamline"))
    assert np.array_equal(ids,np.arange(item["count"]))
    valid=(y>=0)&(side>=0)
    return ids[valid],side[valid],y[valid],case["volume_double_same_class"],case["pairs_sha256"]


def prepare_case(run,sid,binding,item,source,old):
    folder=run/"inputs"/sid
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"features.npz"
    marker=folder/"complete.json"
    if marker.is_file():
        r=read(marker)
        assert r["binding"]==binding and r["sha256"]==digest(path)
        return r
    rows,side,y,double_hit,labels_hash=labels(run,sid,item,old)
    assert len(rows)>0
    source_path=TRACKS/"subjects"/sid/"features.npz"
    assert digest(source_path)==source["features_sha256"]
    assert source["fsl_direct_roundtrip_max_error_mm"]<=.001
    with np.load(source_path,allow_pickle=False) as z:
        curves=z["geometry"]
    assert curves.shape==(item["count"],25,3)
    assert np.isfinite(curves).all()
    # With the same TCK order, orient the verified whole curves from the frontal end.
    first=curves[rows,side*24]
    second=curves[rows,(1-side)*24]
    keep,signal,endpoint_valid,sources,events=language.event_signals(sid,np.stack((first,second),axis=1))
    assert keep.any() and signal.shape==(int(keep.sum()),2,2,AF.FRAMES)
    order=[AF.CONDITIONS.index(k) for k in ("story","math")]
    signal=np.ascontiguousarray(signal[:,:,order,:].reshape(-1,2,2*AF.FRAMES),dtype=np.float32)
    counts=np.bincount(y[keep],minlength=2)
    query,neighbors=oriented_neighbor_indices(curves,rows[keep],side[keep].astype(np.int32))
    assert len(np.unique(rows[keep]))==len(query) and query.shape==y[keep].shape
    assert signal.shape==(len(query),2,36) and np.isfinite(signal).all()
    temp=folder/"features.tmp.npz"
    np.savez_compressed(temp,geometry=curves,query=query.astype(np.int32),neighbors=neighbors,
                        label=y[keep].astype(np.int64),bold=signal,source_streamline=rows[keep],
                        frontal_side=side[keep])
    temp.replace(path)
    result=dict(subject=sid,binding=binding,sha256=digest(path),track_sha256=item["track_sha256"],
                mapping_pair_sha256=labels_hash,volume_reused=bool(old),candidate_counts=np.bincount(y,minlength=2).tolist(),
                counts=counts.tolist(),both_ends_same_class_excluded=double_hit,bold_endpoint_valid=endpoint_valid,
                bold_windows=events,bold_sources=sources)
    save(marker,result)
    return result


class Pool:
    def __init__(self,torch,paths):
        chunks=[[] for _ in range(6)]
        offset=0
        for group,path in enumerate(paths):
            with np.load(path,allow_pickle=False) as z:
                g,query,nei,y,b=[z[k] for k in ("geometry","query","neighbors","label","bold")]
            oriented=np.ascontiguousarray(np.concatenate((g,g[:,::-1])).transpose(0,2,1)/100.,dtype=np.float32)
            packed=(oriented,query+offset,nei+offset,y,b,np.full(len(y),group,np.int32))
            for a,v in zip(chunks,packed):
                a.append(v)
            offset+=len(oriented)
        self.g,self.query,self.near,self.y,self.b,self.subject=(torch.from_numpy(np.concatenate(a)) for a in chunks)
        self.coords=self.g[self.query.long()][:,:,[0,24]].transpose(1,2).reshape(-1,6)

    def dmri(self,rows):
        return self.g[self.query[rows].long()],self.g[self.near[rows].long()]

    def evidence(self,rows,logits):
        return logits[rows],self.coords[rows],self.b[rows]


def preflight(run,binding):
    path=run/"preflight.json"
    if path.is_file():
        assert read(path)["binding"]==binding
        return
    # Keep Torch setup outside the multiprocess volume generation controller.
    import subprocess
    subprocess.run([sys.executable,str(Path(__file__).resolve()),"--run",str(run),
                    "--preflight-binding",binding],check=True)


def train_preflight(run,binding):
    trainer,torch=language.bilateral.torch_modules()
    pool=Pool(torch,[run/"inputs/3001/features.npz"])
    rows=torch.cat([torch.where(pool.y==c)[0][:8] for c in (0,1)])
    assert len(rows)==16
    torch.manual_seed(42)
    with TemporaryDirectory(prefix="volume200_preflight_",dir=run) as tmp:
        scratch=Path(tmp)
        base=trainer.fit(scratch,scratch/"dummy"/"dmri",trainer.original.Neighbor3DLogits(2,k=20),pool.dmri,
                         pool.y,rows,"dmri",1,42,"preflight")
        logits=torch.zeros((len(pool.y),2))
        logits[rows]=trainer.inference(base,pool.dmri,rows)
        model=language.bilateral.evidence(trainer,base).eval()
        cached,coord,bold=pool.evidence(rows,logits)
        assert bold.shape==(16,2,36)
        with torch.inference_mode():
            torch.testing.assert_close(model.forward_cached(cached,coord,bold),cached,rtol=0,atol=0)
            model.evidence_head[-1].bias.copy_(torch.tensor([.25,-.15]))
            z=model.forward_cached(cached,coord,bold)
            torch.testing.assert_close(z.log_softmax(1),model(*pool.dmri(rows),coord,bold),
                                       rtol=1e-5,atol=1e-6)
            assert not torch.equal(cached,z)
        trainer.fit(scratch,scratch/"dummy"/"evidence",model,lambda b:pool.evidence(b,logits),
                    pool.y,rows,"evidence",1,42,"preflight")
    case=read(run/"inputs/3001/complete.json")
    save(run/"preflight.json",dict(passed=True,binding=binding,subject="3001",counts=case["counts"],
                                 original_evidence_forward_matches_cache=True,optimizer_updates=list(SCHEDULE),
                                 signal_shape=[2,36],gpus=0))


def prepare(run,plan,binding,old,tracks,sources):
    ids=plan["subjects"]
    first=prepare_case(run,"3001",binding,tracks["3001"],sources["3001"],old["3001"])
    preflight(run,binding)
    verified=run/"inputs_verified.json"
    if verified.is_file():
        proof=read(verified)
        assert proof["binding"]==binding and set(proof["subjects"])==set(ids)
        assert all(digest(run/"inputs"/s/"features.npz")==r["sha256"] for s,r in proof["subjects"].items())
        return proof
    passed={"3001":first}
    errors={}
    ordered=sorted((s for s in ids if s!="3001"),key=lambda s:(s not in old,s))
    status(run,"preparing",verified=1,failed=0,total=200)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        pending={pool.submit(prepare_case,run,s,binding,tracks[s],sources[s],old.get(s)):s for s in ordered}
        for job in as_completed(pending):
            sid=pending[job]
            try:
                passed[sid]=job.result()
            except Exception:
                errors[sid]=traceback.format_exc()
                save(run/"preparation_errors.json",errors)
                print(errors[sid],flush=True)
            status(run,"preparing",verified=len(passed),failed=len(errors),total=200,last_subject=sid)
    assert not errors and len(passed)==200,(len(passed),list(errors))
    counts=np.asarray([passed[s]["counts"] for s in ids])
    assert (counts.sum(1)>0).all()
    for fold in plan["folds"]:
        for part in ("train_subjects","test_subjects"):
            assert counts[np.isin(ids,fold[part])].sum(0).min()>0,fold["fold"]
    proof=dict(complete=True,binding=binding,subjects=passed,counts=counts.sum(0).tolist(),
               subjects_per_class=(counts>0).sum(0).tolist(),subjects_with_both=int((counts>0).all(1).sum()))
    save(verified,proof)
    return proof


def metrics(trainer,y,p,subject):
    result=trainer.original.metric_record(y,p,subject)
    result["weighted_f1"]=float(f1_score(y,p>=.5,average="weighted"))
    matrix=confusion_matrix(y,p>=.5,labels=(0,1))
    result["confusion"]=matrix.tolist()
    result["recall"]=(matrix.diagonal()/matrix.sum(1)).tolist()
    return result


def train(run,plan,input_proof,binding):
    trainer,torch=language.bilateral.torch_modules()
    ids=plan["subjects"]
    pool=Pool(torch,[run/"inputs"/s/"features.npz" for s in ids])
    assert pool.y.bincount(minlength=2).tolist()==input_proof["counts"]
    stages=[]
    all_test=[]
    for f in plan["folds"]:
        fold=f["fold"]
        folder=run/f"fold_{fold}"
        train_rows,test_rows=(torch.from_numpy(np.flatnonzero(np.isin(pool.subject.numpy(),
                              [ids.index(s) for s in f[k]]))) for k in ("train_subjects","test_subjects"))
        assert len(train_rows)+len(test_rows)==len(pool.y)
        assert len(torch.unique(pool.subject[test_rows]))==40
        all_test.append(test_rows.numpy())
        seed=42+fold
        fold_binding=binding+f"/{fold}"
        torch.manual_seed(seed)
        status(run,"training",fold=fold,completed_folds=len(stages),stage="dmri")
        model=trainer.fit(run,folder/"dmri",trainer.original.Neighbor3DLogits(2,k=20),
                          pool.dmri,pool.y,train_rows,"dmri",SCHEDULE["dmri"],seed,fold_binding+"/dmri")
        logits=trainer.inference(model,pool.dmri,torch.arange(len(pool.y)))
        torch.manual_seed(seed)
        status(run,"training",fold=fold,completed_folds=len(stages),stage="evidence")
        aux=trainer.fit(run,folder/"evidence",language.bilateral.evidence(trainer,model),
                        lambda rows:pool.evidence(rows,logits),pool.y,train_rows,"evidence",
                        SCHEDULE["evidence"],seed,fold_binding+"/evidence")
        true=pool.y[test_rows].numpy()
        groups=pool.subject[test_rows].numpy()
        dmri=logits[test_rows].softmax(1)[:,1].numpy()
        evidence=trainer.inference(aux.forward_cached,lambda b:pool.evidence(b,logits),test_rows).softmax(1)[:,1].numpy()
        temp=folder/"held_out.tmp.npz"
        np.savez_compressed(temp,rows=test_rows.numpy(),subject=groups,label=true,dmri=dmri,evidence=evidence)
        temp.replace(folder/"held_out.npz")
        scores={name:metrics(trainer,true,value,groups) for name,value in (("dmri",dmri),("evidence",evidence))}
        stages.append(dict(fold=fold,**scores,delta={k:scores["evidence"][k]-scores["dmri"][k] for k in METRICS}))
        save(folder/"metrics.json",stages[-1])
        save(run/"comparison_summary.json",dict(complete=False,folds=stages))
    assert np.array_equal(np.sort(np.concatenate(all_test)),np.arange(len(pool.y)))
    for n in range(1,6):
        for name,epochs in SCHEDULE.items():
            folder=run/f"fold_{n}"/name
            record=read(folder/"complete.json")
            assert len(record["history"])==epochs and record["weights_sha256"]==digest(folder/"weights.pt")
    summary={}
    for name in ("dmri","evidence","delta"):
        summary[name]={k:{"mean":float(np.mean([s[name][k] for s in stages])),
                          "sd":float(np.std([s[name][k] for s in stages],ddof=1))} for k in METRICS}
    path=run/"comparison_summary.json"
    save(path,dict(complete=True,folds=stages,summary=summary,subject_count=200,
                   counts=input_proof["counts"],subjects_per_class=input_proof["subjects_per_class"],epochs=SCHEDULE))
    save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,summary_sha256=digest(path)))
    status(run,"complete",folds=5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--preflight-binding")
    args=parser.parse_args()
    run=args.run.resolve()
    if args.preflight_binding:
        train_preflight(run,args.preflight_binding)
        return
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"ALL_5_FOLDS_COMPLETE.json").exists():
            return
        try:
            status(run,"auditing")
            plan,binding,old,tracks,sources=configure(run)
            proof=prepare(run,plan,binding,old,tracks,sources)
            train(run,plan,proof,binding+"/"+digest(run/"inputs_verified.json"))
        except Exception:
            status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main()
