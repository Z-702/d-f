"""Train the 20+30 TractCloud/Evidence experiment on the locked DK AF labels."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1")

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import nibabel as nib
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

ROOT = Path("/data01/zixi/ISBI/result")
UPSTREAM = ROOT / "chcp_af_dk200_bold4_20261129"
GEOMETRY = ROOT / "chcp_af_brainnetome200_all_eligible_20261120"
sys.path.insert(0, str(UPSTREAM/"code"))
import dk_bold
from resume_warp_iterations import RetryWarp
from run_dk200 import RAW, HEMIS, TRACKS, read, save, digest

AF = dk_bold.AF
source = dk_bold.volume
neighbor_indices = source.oriented_neighbor_indices
EPOCHS = {"dmri":20,"evidence":30}
WORKERS = 4
METRICS = ("accuracy","balanced_accuracy","macro_f1","macro_auc","subject_mean_accuracy")


def status(run, phase, **fields):
    state = dict(phase=phase,pid=os.getpid(),gpus=0,updated=str(datetime.now()),**fields)
    save(run/"status.json",state)
    print(state,flush=True)


def configure(run):
    p = UPSTREAM/"protocol.json"
    am,bm = [UPSTREAM/x for x in ("ANATOMY_200_COMPLETE.json","BOLD_200_COMPLETE.json")]
    plan,a,b = map(read,(p,am,bm))
    assert a["complete"] and b["complete"] and a["binding"]==b["binding"]==digest(p)
    ids,folds = plan["subjects"],plan["folds"]
    assert len(ids)==len(set(ids))==200 and set(ids)==set(a["records"])==set(b["records"])
    assert sorted(s for f in folds for s in f["test_subjects"])==sorted(ids)
    for f in folds:
        train, test = set(f["train_subjects"]), set(f["test_subjects"])
        assert len(train)==160 and len(test)==40 and not train&test and train|test==set(ids)
    gp=GEOMETRY/"input_manifest.json"
    old=read(gp)
    tracks={v["subject"]:v for v in read(TRACKS)["items"]}
    assert old["complete"] and set(old["subjects"])==set(tracks)==set(ids)
    for s in ids:
        assert a["records"][s]["L"]["track_sha256"]==tracks[s]["track_sha256"]
        for h in HEMIS:
            assert b["records"][s]["anatomy_sha256"][h]==a["records"][s][h]["sha256"]
    hashes=(Path(__file__),p,am,bm,gp,TRACKS,Path(source.__file__),
            Path(sys.modules[neighbor_indices.__module__].__file__),UPSTREAM/"code/resume_warp_iterations.py")
    config=dict(subjects=ids,folds=folds,classes=plan["classes"],epochs=EPOCHS,gpus=0,
        prep_cpu_workers=WORKERS,hemi=list(HEMIS),final_checkpoint=True,
        input="same DK labels, fiber IDs, subjects and both endpoint Language AP profiles as BOLD-only",
        geometry="25 points sampled along the full fiber, absolute MNI scanner coordinates /100,"
                 " 20 distinct same-subject same-hemisphere nearest AF fibers, with orientation matching."
                 " Reuse the known left MNI geometry in original TCK order; resample and warp the right.",
        fusion="frozen TractCloud; original Dirichlet reliability and bounded residual M=2, auxiliary loss .1."
               " Both endpoint XYZ; shared 1D-CNN, ordered frontal and temporal features concatenated",
        source_hashes={str(x):digest(x) for x in hashes})
    out = run/"protocol.json"
    if out.is_file():
        assert read(out)==config
    else:
        save(out,config)
    return config,a["records"],b["records"],old["subjects"],digest(out)


def prep_case(job):
    run,s,h,anatomy,bold,old,binding=job
    folder=run/"geometry"/s
    folder.mkdir(parents=True,exist_ok=True)
    output=folder/(h+".npz")
    mark=folder/(h+".json")
    if mark.is_file():
        saved=read(mark)
        assert saved["binding"]==binding and saved["sha256"]==digest(output)
        return saved
    anatomy_path=UPSTREAM/"anatomy"/s/h/"labels.npz"
    bold_path=UPSTREAM/"bold"/s/(h+".npz")
    assert digest(anatomy_path)==anatomy["sha256"]
    assert digest(bold_path)==bold["sides"][h]["sha256"]
    with np.load(anatomy_path,allow_pickle=False) as v,np.load(bold_path,allow_pickle=False) as b:
        rows=b["rows"]
        assert np.array_equal(v["source_streamline"],np.arange(anatomy["tracked"]))
        assert rows.ndim==1 and np.all(np.diff(rows)>0)
        assert np.array_equal(b["labels"],v["label"][rows])
        side=v["frontal_side"][rows]
        assert np.isin(side,(0,1)).all()
        endpoints=v["endpoint_xyz"]
    fsl_error=None
    if h=="L":
        p=GEOMETRY/"subjects"/s/"features.npz"
        assert digest(p)==old["features_sha256"] and old["fsl_direct_roundtrip_max_error_mm"]<=.001
        with np.load(p,allow_pickle=False) as a:
            geo=a["geometry"]
    else:
        track=Path(anatomy["track"])
        assert digest(track)==anatomy["track_sha256"]
        curves=np.asarray([AF.resample(line) for line in nib.streamlines.load(str(track),lazy_load=True).streamlines])
        np.testing.assert_allclose(curves[:,[0,-1]],endpoints,atol=1e-5,rtol=0)
        mni=RAW/s/"MNINonLinear"
        files=[mni/"xfms"/(x+".nii.gz") for x in ("acpc_dc2standard","standard2acpc_dc")]
        warp=RetryWarp(*files)
        flat=curves.reshape(-1,3)
        mapped=warp.transform(flat)
        spots=np.linspace(0,len(flat)-1,128,dtype=int)
        fsl_error=AF.validate_direct_warp(s,flat[spots],mapped[spots],files[0],mni)
        geo=mapped.reshape(-1,25,3).astype(np.float32)
    assert geo.shape==(anatomy["tracked"],25,3) and np.isfinite(geo).all()
    query,near=neighbor_indices(geo,rows,side)
    assert np.array_equal(query,rows+side.astype(np.int64)*len(geo))
    assert near.shape==(len(rows),20) and not (near%len(geo)==rows[:,None]).any()
    tmp=output.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,geometry=geo,query=query.astype(np.int32),neighbors=near,rows=rows)
    tmp.replace(output)
    report=dict(subject=s,side=h,binding=binding,rows=len(rows),source_bold_sha256=digest(bold_path),
                warp_independent_error_mm=fsl_error,sha256=digest(output))
    save(mark,report)
    return report


def prep_side(run,plan,anatomy,bold,old,h,binding,preflight):
    out=run/f"GEOMETRY_{h}_200_COMPLETE.json"
    if out.is_file():
        x=read(out)
        assert x["complete"] and x["binding"]==binding and set(x["subjects"])==set(plan["subjects"])
        return x["subjects"]
    done={"3001":preflight}
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context("spawn")) as pool:
        tasks=[pool.submit(prep_case,(run,s,h,anatomy[s][h],bold[s],old[s],binding))
               for s in plan["subjects"] if s!="3001"]
        for job in as_completed(tasks):
            x=job.result()
            done[x["subject"]]=x
            status(run,"preparing_geometry",side=h,verified=len(done),total=200)
    assert len(done)==200
    save(out,dict(complete=True,binding=binding,subjects=done))
    return done


class Pool:
    def __init__(self,torch,run,ids,h,records):
        chunks=[[] for _ in range(8)]
        geom_offset=wave_offset=0
        for i,s in enumerate(ids):
            p=run/"geometry"/s/(h+".npz")
            b=UPSTREAM/"bold"/s/(h+".npz")
            r=records[s]
            assert digest(p)==r["sha256"] and digest(b)==r["source_bold_sha256"]
            with np.load(p,allow_pickle=False) as g,np.load(b,allow_pickle=False) as z:
                curves,query,near,source_ids=(g[k] for k in ("geometry","query","neighbors","rows"))
                frames,pair,y=(z[k] for k in ("waveforms","wave_index","labels"))
                assert np.array_equal(source_ids,z["rows"]) and len(y)==len(query)==len(near)==r["rows"]
            oriented=np.ascontiguousarray(np.concatenate((curves,curves[:,::-1])).transpose(0,2,1)/100.,
                                           dtype=np.float32)
            data=(oriented,query+geom_offset,near+geom_offset,frames,pair+wave_offset,y.astype(np.int64),
                  np.full(len(y),i,np.int32),source_ids)
            for buf,x in zip(chunks,data):
                buf.append(x)
            geom_offset+=len(oriented)
            wave_offset+=len(frames)
        (self.geom,self.query,self.near,self.wave,self.pair,self.y,self.subject,self.rows)=(
            torch.from_numpy(np.concatenate(c)) for c in chunks)
        self.xyz=self.geom[self.query.long()][:,:,[0,24]].transpose(1,2).reshape(-1,6)

    def dmri(self,rows):
        return self.geom[self.query[rows].long()],self.geom[self.near[rows].long()]

    def auxiliary(self,rows,logits):
        return logits[rows],self.xyz[rows],self.wave[self.pair[rows].long()]


def evidence(trainer,backbone):
    nn=trainer.torch.nn
    torch=trainer.torch

    class OrderedBold(nn.Module):
        def __init__(self,encoder):
            super().__init__()
            self.encoder=encoder
        def forward(self,x):
            return torch.cat((self.encoder(x[:,0:1]),self.encoder(x[:,1:2])),dim=1)

    class Evidence(trainer.original.FrozenNeiDirichletEvidence):
        def __init__(self):
            super().__init__(4,backbone,max_correction=2.)
            self.fmri=OrderedBold(self.fmri.enc)
            self.evidence_head[0]=nn.Linear(128+2*256,256)

        def forward_cached(self,logits,xyz,bold):
            features=torch.cat((self.endpoint(xyz),self.fmri(bold)),dim=1)
            e=nn.functional.softplus(self.evidence_head(features))
            self._alpha=1.+e
            log_alpha=self._alpha.log()
            centered=log_alpha-log_alpha.mean(1,keepdim=True)
            strength=e.sum(1,keepdim=True)
            prior=self.log_prior_strength.exp().clamp(.1,100.)
            gate=strength/(strength+4*prior)
            residual=gate*self.max_correction*torch.tanh(centered/self.max_correction)
            self.last_correction=residual.detach()
            return logits+residual

    return Evidence()


def preflight(run,trainer,prepared,binding):
    p=run/"preflight.json"
    if p.is_file():
        assert read(p)["passed"] and read(p)["binding"]==binding
        return
    torch=trainer.torch
    with TemporaryDirectory(dir=run,prefix="trimodal_smoke_") as tmp:
        scratch=Path(tmp)
        for h in HEMIS:
            pool=Pool(torch,run,["3001"],h,{"3001":prepared[h]})
            rows=torch.cat([torch.where(pool.y==c)[0][:8] for c in range(4)])
            assert len(rows)==32
            base=trainer.fit(scratch,scratch/h/"dmri",trainer.original.Neighbor3DLogits(4,k=20),
                             pool.dmri,pool.y,rows,"dmri",1,42,binding)
            z=torch.zeros((len(pool.y),4))
            z[rows]=trainer.inference(base,pool.dmri,rows)
            def batch(i):
                return pool.auxiliary(i,z)
            m=evidence(trainer,base).eval()
            r,xyz,bold=batch(rows)
            assert bold.shape==(32,2,36)
            with torch.inference_mode():
                torch.testing.assert_close(m.forward_cached(r,xyz,bold),r,atol=0,rtol=0)
                m.evidence_head[-1].bias.copy_(torch.tensor((.3,-.2,.1,-.1)))
                c=m.forward_cached(r,xyz,bold)
                torch.testing.assert_close(c.log_softmax(1),m(*pool.dmri(rows),xyz,bold),atol=1e-6,rtol=1e-5)
            trainer.fit(scratch,scratch/h/"evidence",m,batch,pool.y,rows,"evidence",1,42,binding)
    save(p,dict(passed=True,binding=binding,subject="3001",sides=list(HEMIS),
                cached_forward_equivalence=True,gpus=0))


def metrics(y,prob,subjects):
    pred=prob.argmax(1)
    correct=pred==y
    cm=confusion_matrix(y,pred,labels=range(4))
    return dict(accuracy=float(correct.mean()),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        macro_f1=float(f1_score(y,pred,average="macro")),macro_auc=float(roc_auc_score(y,prob,multi_class="ovr")),
        subject_mean_accuracy=float(np.mean([correct[subjects==s].mean() for s in np.unique(subjects)])),
        recall=(cm.diagonal()/cm.sum(1)).tolist(),confusion=cm.tolist())


def compare(run,trainer,p,plan,f,h,binding):
    torch=trainer.torch
    n=f["fold"]
    binding+=f"/{h}/{n}"
    out=run/"models"/h/f"fold_{n}"
    record=out/"metrics.json"
    pred=out/"held_out.npz"
    if record.is_file():
        old=read(record)
        assert old["binding"]==binding and digest(pred)==old["prediction_sha256"]
        for arm,epochs in EPOCHS.items():
            m=read(out/arm/"complete.json")
            assert m["binding"]==binding+"/"+arm and len(m["history"])==epochs
            assert digest(out/arm/"weights.pt")==m["weights_sha256"]
        return old
    mask=np.isin(p.subject.numpy(),[plan["subjects"].index(s) for s in f["test_subjects"]])
    train,held=(torch.from_numpy(np.flatnonzero(m)) for m in (~mask,mask))
    assert len(torch.unique(p.subject[train]))==160 and len(torch.unique(p.subject[held]))==40
    assert min(p.y[train].bincount(minlength=4))>0 and min(p.y[held].bincount(minlength=4))>0
    seed=42+n
    status(run,"training",side=h,fold=n,arm="dmri",train_rows=len(train),held_rows=len(held))
    torch.manual_seed(seed)
    base=trainer.fit(out,out/"dmri",trainer.original.Neighbor3DLogits(4,k=20),p.dmri,p.y,train,
                     "dmri",EPOCHS["dmri"],seed,binding+"/dmri")
    logits=trainer.inference(base,p.dmri,torch.arange(len(p.y)))
    d=logits[held].softmax(1).numpy()
    y,g=p.y[held].numpy(),p.subject[held].numpy()
    dmri=metrics(y,d,g)
    save(out/"dmri_held_out_metrics.json",dict(binding=binding,rows=len(held),metrics=dmri))
    status(run,"training",side=h,fold=n,arm="evidence")
    torch.manual_seed(seed)
    def batch(rows):
        return p.auxiliary(rows,logits)
    model=trainer.fit(out,out/"evidence",evidence(trainer,base),batch,p.y,train,
                      "evidence",EPOCHS["evidence"],seed,binding+"/evidence")
    e=trainer.inference(model.forward_cached,batch,held).softmax(1).numpy()
    tmp=pred.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,subject=g,rows=p.rows[held].numpy(),labels=y,dmri=d,evidence=e)
    tmp.replace(pred)
    report=dict(side=h,fold=n,rows=len(held),subjects=len(np.unique(g)),binding=binding,
                models={"dmri":dmri,"evidence":metrics(y,e,g)},prediction_sha256=digest(pred))
    save(record,report)
    return report


def summarize(run,results,plan,complete=False):
    by_side={}
    for h,folds in results.items():
        means={}
        for arm in EPOCHS:
            means[arm]={}
            for m in METRICS:
                vals=[f["models"][arm][m] for f in folds]
                means[arm][m]=dict(mean=float(np.mean(vals)),
                                   sd=float(np.std(vals,ddof=1)) if len(vals)>1 else None)
        by_side[h]=dict(folds=folds,mean_sd=means)
    p=run/"comparison_summary.json"
    save(p,dict(complete=complete,classes=plan["classes"],epochs=EPOCHS,results=by_side))
    if complete:
        save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,summary_sha256=digest(p)))


def main(run):
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"ALL_5_FOLDS_COMPLETE.json").exists():
            assert digest(run/"comparison_summary.json")==read(run/"ALL_5_FOLDS_COMPLETE.json")["summary_sha256"]
            return
        try:
            status(run,"audit")
            plan,anatomy,bold,old,binding=configure(run)
            status(run,"preflight")
            prepared={h:prep_case((run,"3001",h,anatomy["3001"][h],bold["3001"],old["3001"],binding)) for h in HEMIS}
            trainer,_=source.language.bilateral.torch_modules()
            preflight(run,trainer,prepared,binding)
            results={}
            for h in HEMIS:
                proof=prep_side(run,plan,anatomy,bold,old,h,binding,prepared[h])
                pool=Pool(trainer.torch,run,plan["subjects"],h,proof)
                side_binding=binding+"/"+digest(run/f"GEOMETRY_{h}_200_COMPLETE.json")
                results[h]=[]
                for f in plan["folds"]:
                    results[h].append(compare(run,trainer,pool,plan,f,h,side_binding))
                    summarize(run,{k:v for k,v in results.items() if v},plan)
                assert sum(r["rows"] for r in results[h])==len(pool.y)
                del pool
            summarize(run,results,plan,complete=True)
            status(run,"complete",subjects=200,folds_per_side=5)
        except Exception:
            status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
