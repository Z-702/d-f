"""Extract task BOLD after DK labeling and evaluate a bilateral-input BOLD-only classifier."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from run_dk200 import ROOT, RAW, VOLUME, HEMIS, WORKERS, SCHEDULE, digest, read, save

sys.path.insert(0,str(ROOT/"chcp_af_broca_bold_endpoints200_20261128/code"))
sys.path.insert(0,str(VOLUME/"code"))
import train_volume200 as volume
from train_bold_endpoints import fit

AF = volume.AF
LANG = volume.language
METRICS = ("accuracy","balanced_accuracy","macro_f1","macro_auc","majority_accuracy",
           "subject_mean_accuracy")


def case(args):
    run,sid,proof,binding = args
    folder=run/"bold"/sid
    folder.mkdir(parents=True,exist_ok=True)
    mark=folder/"complete.json"
    if mark.exists():
        old=read(mark)
        assert old["binding"]==binding and old["anatomy_sha256"]=={h:proof[h]["sha256"] for h in HEMIS}
        assert all(digest(folder/(h+".npz"))==old["sides"][h]["sha256"] for h in HEMIS)
        return old
    fmri, motion, events, missing = AF.language_input(sid)
    if missing:
        raise FileNotFoundError(missing)
    mni=RAW/sid/"MNINonLinear"
    warp_files=[mni/"xfms"/(d+".nii.gz") for d in ("acpc_dc2standard","standard2acpc_dc")]
    mesh_files=[mni/"fsaverage_LR32k"/f"{sid}.{h}.midthickness.32k_fs_LR.surf.gii" for h in HEMIS]
    inputs=(fmri,motion,*events,*warp_files,*mesh_files)
    signatures=LANG.cst.input_signatures(inputs)
    image=nib.load(fmri)
    time,brain=(image.header.get_axis(i) for i in (0,1))
    assert image.shape[0] in (320,321) and abs(time.step-.71)<.001 and time.start==0
    warp=AF.BatchFslWarp(*warp_files)
    picks={}
    for h, name, mesh in zip(HEMIS,("LEFT","RIGHT"),mesh_files):
        p=run/"anatomy"/sid/h/"labels.npz"
        assert digest(p)==proof[h]["sha256"]
        with np.load(p,allow_pickle=False) as z:
            valid=z["label"]>=0
            labels=z["label"][valid]
            side=z["frontal_side"][valid]
            ids=z["source_streamline"][valid]
            assert np.isin(side,(0,1)).all()
            endpoints=z["endpoint_xyz"][valid]
        xyz=endpoints[np.arange(len(side))[:,None],np.column_stack((side,1-side)),:].reshape(-1,3)
        mapped=warp.transform(xyz)
        ref=np.linspace(0,len(xyz)-1,min(len(xyz),128),dtype=int)
        error=AF.validate_direct_warp(sid,xyz[ref],mapped[ref],warp_files[0],mni)
        region="CIFTI_STRUCTURE_CORTEX_"+name
        vertices=nib.load(mesh).agg_data("pointset")
        cols=np.flatnonzero(brain.name==region)
        idx=brain.vertex[cols]
        assert len(vertices)==brain.nvertices[region] and len(np.unique(idx))==len(idx)
        distances, indices=cKDTree(vertices[idx]).query(mapped)
        picks[h]=(ids,labels,distances.reshape(-1,2),cols[indices].reshape(-1,2),error)
    targets=np.concatenate([picks[h][3].ravel() for h in HEMIS])
    used=np.unique(targets)
    times,valid=LANG.read_bold(image,used)
    wave, good, event_windows=AF.condition_profiles(times,np.loadtxt(motion,ndmin=2),events,time.step)
    valid &= good & np.isfinite(wave).all((1,2)) & (wave.std(2)>1e-8).all(1)
    order=[AF.CONDITIONS.index(k) for k in ("story","math")]
    wave=np.ascontiguousarray(wave[:,order,:].reshape(-1,36),dtype=np.float32)
    results={}
    for h,(ids,labels,distances,vertices,error) in picks.items():
        lookup=np.searchsorted(used,vertices)
        assert np.array_equal(used[lookup],vertices)
        keep=((distances<=4)&valid[lookup]).all(1)
        ids,labels,lookup=(a[keep] for a in (ids,labels,lookup))
        # Store each vertex waveform once and align both ends using indices.
        idx, inverse=np.unique(lookup.ravel(),return_inverse=True)
        wave_index=inverse.reshape(-1,2)
        assert np.array_equal(idx[wave_index],lookup)
        file=folder/(h+".npz")
        tmp=file.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,rows=ids,labels=labels,waveforms=wave[idx],
                            wave_index=wave_index,vertex_col=used[idx])
        tmp.replace(file)
        by_class=[]
        for k in range(4):
            within=lookup[labels==k]
            row=[]
            for role in (0,1):
                uniq=np.unique(within[:,role])
                if len(uniq):
                    means=wave[uniq].reshape(-1,2,18).mean((0,2),dtype=np.float64)
                    row.append(dict(vertices=len(uniq),story=float(means[0]),math=float(means[1]),
                                    story_minus_math=float(means[0]-means[1])))
                else:
                    row.append(None)
            by_class.append(row)
        results[h]=dict(counts=np.bincount(labels,minlength=4).tolist(),anatomy_rows=len(keep),
            warp_check_mm=error,sha256=digest(file),unique_vertex_profiles=by_class)
    assert signatures==LANG.cst.input_signatures(inputs)
    record=dict(binding=binding,subject=sid,anatomy_sha256={h:proof[h]["sha256"] for h in HEMIS},
                event_windows=event_windows,sides=results,signatures=signatures)
    save(mark,record)
    return record


def build(trainer):
    torch=trainer.torch
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=trainer.original.FMRISeriesEncoder(in_ch=1,feat_dim=256)
            self.head=torch.nn.Linear(512,4)

        def forward(self,x):
            a=self.encoder(x[:,0:1])
            b=self.encoder(x[:,1:2])
            return self.head(torch.cat((a,b),dim=1))
    return Model()


def preflight(run,trainer,binding,rec):
    mark=run/"bold_preflight.json"
    if mark.exists():
        assert read(mark)["binding"]==binding
        return
    torch=trainer.torch
    with TemporaryDirectory(dir=run) as temp:
        for h in HEMIS:
            with np.load(run/"bold/3001"/(h+".npz"),allow_pickle=False) as z:
                y=torch.from_numpy(z["labels"].astype(np.int64))
                b=torch.from_numpy(z["waveforms"][z["wave_index"]])
            use=torch.cat([torch.where(y==k)[0][:8] for k in range(4)])
            assert len(use)==32 and b.shape==(len(y),2,36)
            torch.manual_seed(42)
            model=fit(trainer,Path(temp)/h,build(trainer),lambda rows:(b[rows],),
                      y,use,42,1,binding)
            p=trainer.inference(model,lambda rows:(b[rows],),use)
            assert p.shape==(32,4) and torch.isfinite(p).all()
    save(mark,dict(passed=True,binding=binding,subject="3001",sides=list(HEMIS),
                   signal_shape=[2,36],counts={h:rec["sides"][h]["counts"] for h in HEMIS}))


def pool(run, trainer, ids, proof, h):
    parts=[[] for _ in range(5)]
    offset=0
    for i,s in enumerate(ids):
        path=run/"bold"/s/(h+".npz")
        rec=proof[s]["sides"][h]
        assert digest(path)==rec["sha256"]
        with np.load(path,allow_pickle=False) as z:
            frames,pair,y,rows=(z[k] for k in ("waveforms","wave_index","labels","rows"))
        assert frames.shape[1:]==(36,) and len(pair)==len(y)==len(rows)
        assert np.bincount(y,minlength=4).tolist()==rec["counts"]
        for dst,v in zip(parts,(frames,pair+offset,y.astype(np.int64),rows,np.full(len(y),i,np.int32))):
            dst.append(v)
        offset+=len(frames)
    return tuple(trainer.torch.from_numpy(np.concatenate(part)) for part in parts)


def evaluate(trainer, run, plan, fold, h, data, binding):
    torch=trainer.torch
    wave,idx,y,source,subject=data
    n=fold["fold"]
    out=run/"models"/h/f"fold_{n}"
    marker=out/"metrics.json"
    pred=out/"held_out.npz"
    arm=out/"bold4"
    identity=binding+f"/{h}/{n}"
    if marker.exists():
        record=read(marker)
        proof=read(arm/"complete.json")
        assert record["binding"]==identity==proof["binding"]
        assert digest(pred)==record["prediction_sha256"] and digest(arm/"weights.pt")==proof["weights_sha256"]
        assert len(proof["history"])==SCHEDULE
        return record
    mask=np.isin(subject.numpy(),[plan["subjects"].index(s) for s in fold["test_subjects"]])
    train,held=(torch.from_numpy(np.flatnonzero(m)) for m in (~mask,mask))
    assert min(y[train].bincount(minlength=4))>0 and min(y[held].bincount(minlength=4))>0
    seed=42+n
    torch.manual_seed(seed)
    def batch(rows):
        return (wave[idx[rows].long()],)
    m=fit(trainer,arm,build(trainer),batch,y,train,seed,SCHEDULE,identity)
    p=trainer.inference(m,batch,held).softmax(1).numpy()
    true=y[held].numpy()
    groups=subject[held].numpy()
    vote=p.argmax(1)
    ok=vote==true
    cm=confusion_matrix(true,vote,labels=(0,1,2,3))
    majority=int(y[train].bincount().argmax())
    metrics=dict(accuracy=float(ok.mean()),balanced_accuracy=float(balanced_accuracy_score(true,vote)),
        macro_f1=float(f1_score(true,vote,average="macro")),macro_auc=float(roc_auc_score(true,p,multi_class="ovr")),
        majority_accuracy=float((true==majority).mean()),subject_mean_accuracy=float(np.mean(
            [ok[groups==g].mean() for g in np.unique(groups)])),confusion=cm.tolist(),
        recall=(cm.diagonal()/cm.sum(1)).tolist())
    tmp=pred.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,subject=groups,rows=source[held].numpy(),labels=true,prob=p)
    tmp.replace(pred)
    record=dict(hemisphere=h,fold=n,subjects=len(np.unique(groups)),rows=len(held),binding=identity,
                metrics=metrics,prediction_sha256=digest(pred))
    save(marker,record)
    return record


def profiles(records, classes):
    summary={}
    for h in HEMIS:
        out={}
        for k,name in enumerate(classes):
            out[name]={}
            for idx,role in enumerate(("frontal","temporal")):
                rows=[v["sides"][h]["unique_vertex_profiles"][k][idx] for v in records.values()]
                vals=[r for r in rows if r is not None]
                out[name][role]=dict(subjects=len(vals),**{
                    key:float(np.mean([r[key] for r in vals])) if vals else None
                    for key in ("story","math","story_minus_math")})
        summary[h]=out
    return summary


def run_pipeline(run,plan,proof,binding,status):
    mark=run/"BOLD_200_COMPLETE.json"
    if mark.exists():
        x=read(mark)
        assert x["binding"]==binding and x["complete"] and set(x["records"])==set(plan["subjects"])
        records=x["records"]
    else:
        status(run,"bold_preparing",completed_subjects=0,total=200)
        args=[(run,s,proof["records"][s],binding) for s in plan["subjects"]]
        records={}
        with ProcessPoolExecutor(max_workers=WORKERS) as workers:
            for future in as_completed([workers.submit(case,a) for a in args]):
                r=future.result()
                records[r["subject"]]=r
                status(run,"bold_preparing",completed_subjects=len(records),total=200)
        assert set(records)==set(plan["subjects"])
        save(mark,dict(complete=True,binding=binding,records=records))
    save(run/"endpoint_bold_profiles.json",profiles(records,plan["classes"]))
    trainer,_=volume.language.bilateral.torch_modules()
    preflight(run,trainer,binding,records["3001"])
    results={}
    binding=binding+"/"+digest(mark)+"/"+digest(Path(sys.modules[fit.__module__].__file__))
    for h in HEMIS:
        data=pool(run,trainer,plan["subjects"],records,h)
        stage=[]
        for f in plan["folds"]:
            status(run,"training_bold_only",side=h,fold=f["fold"],side_completed=len(stage),
                   completed_models=sum(len(v["folds"]) for v in results.values()))
            stage.append(evaluate(trainer,run,plan,f,h,data,binding))
            results[h]=dict(folds=stage,mean_sd={k:{
                    "mean":float(np.mean([r["metrics"][k] for r in stage])),
                    "sd":float(np.std([r["metrics"][k] for r in stage],ddof=1)) if len(stage)>1 else None}
                    for k in METRICS})
            save(run/"comparison_summary.json",dict(complete=False,results=results,subject_cohort=200,
                   classes=plan["classes"]))
        assert sum(r["rows"] for r in stage)==len(data[2])
        del data
    p=run/"comparison_summary.json"
    save(p,dict(complete=True,results=results,subject_cohort=200,classes=plan["classes"]))
    save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,summary_sha256=digest(p)))
