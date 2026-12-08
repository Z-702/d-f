"""AF classification by one left frontal endpoint, with local geometry and Language BOLD."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1")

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
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

ROOT = Path("/data01/zixi/ISBI/result")
SOURCE = ROOT/"chcp_af_brainnetome200_all_eligible_20261120"
sys.path.insert(0,str(SOURCE/"code"))
from prepare_brainnetome import SHARED, af, cortex_columns, read_bold, check_shared, digest, read, save

BROCA = ("A44d_L","A45c_L","A45r_L","A44op_L")
OTHER = ("IFS_L","A6cvl_L")
WINDOW = 30.
WORKERS = 4
ARMS = {"dmri":30,"zero_bold":20,"story":20,"math":20}


def status(run,phase,**detail):
    record = dict(phase=phase,pid=os.getpid(),gpus=0,updated=str(datetime.now()),**detail)
    save(run/"workflow_status.json",record)
    print(record,flush=True)


def inputs(run):
    ids,folds,_ = check_shared(SHARED)
    marker = read(SOURCE/"ALL_200_BRAINNETOME_VERIFIED.json")
    source = SOURCE/"input_manifest.json"
    prior = SOURCE/"preparation_protocol.json"
    assert marker["complete"] and marker["subjects"]==200
    assert marker["manifest_sha256"]==digest(source)
    assert marker["preparation_protocol_sha256"]==digest(prior)
    records=read(source)["subjects"]
    tracks={v["subject"]:v for v in read(prior)["items"]}
    assert set(ids)==set(records)==set(tracks)
    archive=ROOT/"chcp200_evidence_regularization_5fold_20261112/code"
    dependencies=[Path(__file__),SOURCE/"code/train_brainnetome.py",SOURCE/"code/prepare_brainnetome.py",
                  SHARED/"code/train_af_joint.py",Path(af.__file__),
                  archive/"utils/model.py",archive/"novel_fusion_batch2_models.py"]
    plan=dict(subjects=ids,folds=folds,labels={"0":list(BROCA),"1":list(OTHER)},
              sample="one validated frontal endpoint per original left AF track; remote endpoint not used",
              geometry="30mm from frontal end along MNI curve; 25 points, 20 distinct within-subject neighbors; translated to frontal origin",
              bold="Language AP Math and Story profiles, 18 frames, nearest represented vertex within 4mm",
              epochs=ARMS,source_sha256=digest(source),prior_protocol_sha256=digest(prior),
              code={str(p.resolve()):digest(p) for p in dependencies},gpus=0)
    path=run/"protocol.json"
    if path.exists():
        assert read(path)==plan
    else:
        save(path,plan)
    return ids,folds,records,tracks,digest(path)


def labels_and_geometry(sid,record,track):
    n = track["count"]
    folder=Path(record["native_volume"]).parent
    annotation=read(folder/"annotation_audit.json")["lh"]
    artifact=folder/("AF_endpoint_assignment.npz" if sid=="3001" else "endpoint_assignments.npz")
    if sid=="3001":
        assert read(folder/"PILOT_COMPLETE.json")["source_AF_tck_sha256"]==track["track_sha256"]
    else:
        assert digest(artifact)==read(folder/"complete.json")["endpoint_sha256"]
    with np.load(artifact,allow_pickle=False) as z:
        key="brainnetome_native_volume_id" if sid=="3001" else "native_volume_label"
        raw=z[key]
        native=z["xyz_native"]
        assert np.array_equal(z["source_streamline"],np.arange(n))
    assert raw.shape==(n,2) and native.shape==(n,2,3)
    im=nib.load(record["native_volume"])
    ijk=np.rint(nib.affines.apply_affine(np.linalg.inv(im.affine),native)).astype(int)
    assert np.all((ijk>=0)&(ijk<np.asarray(im.shape)))
    assert np.array_equal(np.asanyarray(im.dataobj)[tuple(np.moveaxis(ijk,-1,0))],raw)
    y=np.full(raw.shape,-1,dtype=np.int8)
    parcel=np.zeros(raw.shape,dtype=np.int16)
    for label,names in enumerate((BROCA,OTHER)):
        for name in names:
            a=annotation[name]
            v=np.isin(raw,[1000+a["lut_id"],3000+a["embedded_index"]])
            y[v]=label
            parcel[v]=a["lut_id"]
    n_frontal=(y>=0).sum(1)
    rows=np.flatnonzero(((y>=0)&(n_frontal[:,None]==1)).ravel())
    assert len(rows)==len(np.unique(rows//2))
    feature=SOURCE/"subjects"/sid/"features.npz"
    assert digest(feature)==record["features_sha256"]
    with np.load(feature,allow_pickle=False) as z:
        geometry=z["geometry"]
    assert geometry.shape==(n,25,3)
    return native,geometry,y.ravel(),parcel.ravel(),rows,int((n_frontal==2).sum())


def signals(sid,coords):
    mni=af.RAW/sid/"MNINonLinear"
    surf=nib.load(mni/f"fsaverage_LR32k/{sid}.L.midthickness.32k_fs_LR.surf.gii")
    xyz=surf.agg_data("pointset")
    path,motion,events,missing=af.language_input(sid)
    assert not missing,missing
    img=nib.load(path)
    lookup,tr=cortex_columns(img,len(xyz),(320,321))
    vertices=np.flatnonzero(lookup>=0)
    distances,loc=cKDTree(xyz[vertices]).query(coords)
    vertex=vertices[loc]
    unique,indices=np.unique(vertex,return_inverse=True)
    bold,good=read_bold(img,lookup[unique])
    profiles,valid,counts=af.condition_profiles(bold,np.loadtxt(motion,ndmin=2),events,tr)
    keep=(distances<=af.CORTEX_DISTANCE_MM)&(good&valid)[indices]
    return keep,profiles,indices,vertex,counts


def crop(curves):
    distances=np.c_[np.zeros(len(curves)),np.cumsum(np.linalg.norm(np.diff(curves,axis=1),axis=2),axis=1)]
    valid=distances[:,-1]>=WINDOW
    cropped=np.empty((len(curves),25,3),dtype=np.float32)
    target=np.linspace(0,WINDOW,25)
    for i,(line,dist) in enumerate(zip(curves,distances)):
        cropped[i]=np.column_stack([np.interp(target,dist,v) for v in line.T])
    return cropped,valid


def nearest(cropped,good,rows):
    n=len(cropped)//2
    query=(rows//2)+(rows%2)*n
    data=cropped.reshape(2*n,-1)
    output=np.empty((len(rows),20),dtype=np.int32)
    assert (good[:n]|good[n:]).sum()>20
    for start in range(0,len(rows),128):
        stop=min(start+128,len(rows))
        d=cdist(data[query[start:stop]],data,metric="sqeuclidean")
        d[:,~good]=np.inf
        left,right=d[:,:n],d[:,n:]
        nearest_track=np.minimum(left,right)
        nearest_track[np.arange(stop-start),rows[start:stop]//2]=np.inf
        ix=np.argsort(nearest_track,axis=1,kind="stable")[:,:20]
        direction=np.take_along_axis(right,ix,1)<np.take_along_axis(left,ix,1)
        output[start:stop]=ix+direction*n
    assert not np.any(output%n==rows[:,None]//2) and good[output].all()
    return query.astype(np.int32),output


def prepare_one(run,sid,binding,record,track):
    dest=run/"inputs"/sid
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/"features.npz"
    marker=dest/"complete.json"
    if marker.exists():
        d=read(marker)
        assert d["binding"]==binding and d["subject"]==sid and d["sha256"]==digest(path)
        return d
    native,geometry,y,parcel,rows,amb=labels_and_geometry(sid,record,track)
    n=len(geometry)
    native=native.reshape(-1,3)
    ends=geometry[:,[0,-1]].reshape(-1,3)
    mni=af.RAW/sid/"MNINonLinear"
    refs=rows[np.linspace(0,len(rows)-1,min(len(rows),128),dtype=int)]
    err=af.validate_direct_warp(sid,native[refs],ends[refs],mni/"xfms/acpc_dc2standard.nii.gz",mni)
    counts=np.bincount(y[rows],minlength=2)
    good,bold,index,vertex,events=signals(sid,ends[rows])
    rows,index,vertex=rows[good],index[good],vertex[good]
    crops,valid=crop(np.concatenate((geometry,geometry[:,::-1])))
    good=valid[rows//2+(rows%2)*n]
    rows,index,vertex=rows[good],index[good],vertex[good]
    actual=np.bincount(y[rows],minlength=2)
    assert len(rows)>0,(sid,"empty frontal Language input")
    selected,inverse=np.unique(index,return_inverse=True)
    query,nei=nearest(crops,valid,rows)
    np.testing.assert_allclose(crops[query,0],ends[rows],atol=1e-5,rtol=0)
    tmp=dest/"features.tmp.npz"
    np.savez_compressed(tmp,crop=crops,query=query,neighbors=nei,labels=y[rows].astype(np.int64),
        bold=bold[selected],vertex_index=inverse.astype(np.int32),vertex=vertex,
        tract_index=rows//2,endpoint_index=rows%2,parcel=parcel[rows])
    tmp.replace(path)
    report=dict(subject=sid,binding=binding,sha256=digest(path),before=counts.tolist(),counts=actual.tolist(),
                ambiguous_two_frontal=amb,unique_bold_vertices=len(selected),fsl_reference_mm=err,events=events)
    save(marker,report)
    return report


def prepare(run,ids,folds,records,tracks,binding):
    passed,errors={},{}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures={pool.submit(prepare_one,run,s,binding,records[s],tracks[s]):s for s in ids}
        for f in as_completed(futures):
            sid=futures[f]
            try:
                passed[sid]=f.result()
            except Exception:
                errors[sid]=traceback.format_exc()
                save(run/"preparation_errors.json",errors)
                print(sid,errors[sid],flush=True)
            status(run,"preparing",verified=len(passed),failed=len(errors),total=200,last_subject=sid)
    if errors:
        raise RuntimeError("All 200 input records must pass")
    rows=np.array([passed[s]["counts"] for s in ids])
    for f in folds:
        assert min(rows[np.isin(ids,f["test_subjects"])].sum(0))>0
    save(run/"inputs_verified.json",dict(complete=True,binding=binding,subjects=passed,
         counts=rows.sum(0).tolist(),subjects_by_class=(rows>0).sum(0).tolist()))


class Pool:
    def __init__(self,torch,paths):
        chunks={k:[] for k in ("geom","query","near","y","bold","vertex","subject")}
        offset=vertices=0
        for i,path in enumerate(paths):
            with np.load(path,allow_pickle=False) as z:
                g=z["crop"]
                b=z["bold"]
                y=z["labels"]
                chunks["geom"].append(np.ascontiguousarray(g.transpose(0,2,1)/100.,dtype=np.float32))
                chunks["query"].append(z["query"]+offset)
                chunks["near"].append(z["neighbors"]+offset)
                chunks["y"].append(y)
                chunks["bold"].append(b)
                chunks["vertex"].append(z["vertex_index"]+vertices)
                chunks["subject"].append(np.full(len(y),i,dtype=np.int32))
                offset+=len(g)
                vertices+=len(b)
        for key,arrays in chunks.items():
            setattr(self,key,torch.from_numpy(np.concatenate(arrays)))
        self.torch=torch
        self.absolute=self.geom[self.query.long(),:,0]
        self.offset=self.geom[self.query.long(),:,-1]-self.absolute

    def geometry(self,rows):
        x=self.geom[self.query[rows].long()]
        n=self.geom[self.near[rows].long()]
        origin=x[:,:,:1]
        return x-origin,n-origin[:,None]

    def auxiliary(self,rows,logits,arm):
        end=self.offset[rows]
        coord=self.torch.cat((self.torch.zeros_like(end),end),dim=1)
        if arm=="zero_bold":
            bold=self.torch.zeros((len(rows),18))
        else:
            bold=self.bold[self.vertex[rows].long(),af.CONDITIONS.index(arm)]
        return logits[rows],coord,bold


def modules():
    import train_brainnetome as tr
    tr.setup_cpu()
    return tr,tr.torch


def preflight(run,records,tracks,binding):
    a=prepare_one(run,"3001",binding,records["3001"],tracks["3001"])
    tr,torch=modules()
    pool=Pool(torch,[run/"inputs/3001/features.npz"])
    rows=torch.cat([torch.where(pool.y==c)[0][:8] for c in (0,1)])
    assert len(rows)==16
    base=tr.original.Neighbor3DLogits(2,k=20)
    x,n=pool.geometry(rows)
    torch.nn.functional.cross_entropy(base(x,n),pool.y[rows]).backward()
    logits=torch.zeros((len(pool.y),2))
    with torch.no_grad():
        logits[rows]=base.eval()(x,n)
    with TemporaryDirectory(prefix="frontal_model_",dir=run) as scratch:
        p=Path(scratch)
        for arm in ("zero_bold","story","math"):
            net=tr.original.EndpointEvidence(base).eval()
            with torch.no_grad():
                torch.testing.assert_close(net.forward_cached(*pool.auxiliary(rows,logits,arm)),
                                           logits[rows],rtol=0,atol=0)
            tr.fit(p,p/"fold_test"/arm,net,lambda r:pool.auxiliary(r,logits,arm),
                   pool.y,rows,arm,1,42,binding)
    save(run/"preflight.json",dict(passed=True,binding=binding,case=a,
           geometry_backward=True,original_evidence_updates=["zero_bold","story","math"],gpus=0))


def coordinate_audit(run,folds,ids,pool):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score

    y=pool.y.numpy()
    s=pool.subject.numpy()
    results={}
    for name,x in (("absolute_frontal_endpoint",pool.absolute.numpy()),("local_segment_displacement",pool.offset.numpy())):
        rows=[]
        for f in folds:
            test=np.isin(np.asarray(ids)[s],f["test_subjects"])
            m=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=12,class_weight="balanced",random_state=73)
            prob=m.fit(x[~test],y[~test]).predict_proba(x[test])[:,1]
            rows.append(dict(accuracy=float(accuracy_score(y[test],prob>=.5)),
                             balanced_accuracy=float(balanced_accuracy_score(y[test],prob>=.5)),
                             auc=float(roc_auc_score(y[test],prob))))
        results[name]=rows
    save(run/"coordinate_audit.json",results)


def train(run,ids,folds,binding):
    tr,torch=modules()
    marker=read(run/"inputs_verified.json")
    assert marker["complete"] and marker["binding"]==binding and set(marker["subjects"])==set(ids)
    features=[run/"inputs"/s/"features.npz" for s in ids]
    for sid,p in zip(ids,features):
        assert marker["subjects"][sid]==read(p.with_name("complete.json"))
        assert digest(p)==marker["subjects"][sid]["sha256"]
    pool=Pool(torch,features)
    assert torch.bincount(pool.y,minlength=2).tolist()==marker["counts"]
    fold_map={sid:f["fold"] for f in folds for sid in f["test_subjects"]}
    fold_id=np.array([fold_map[ids[i]] for i in pool.subject.tolist()])
    if not (run/"coordinate_audit.json").is_file():
        status(run,"coordinate_audit")
        coordinate_audit(run,folds,ids,pool)
    results=[]
    identity=binding+"/"+digest(run/"inputs_verified.json")
    for f in folds:
        fold=f["fold"]
        train,test=(torch.from_numpy(np.flatnonzero(mask)) for mask in (fold_id!=fold,fold_id==fold))
        assert len(pool.subject[train].unique())==160 and len(pool.subject[test].unique())==40
        path=run/f"fold_{fold}"
        seed=42+fold
        torch.manual_seed(seed)
        status(run,"training",fold=fold,stage="dmri",train_rows=len(train),test_rows=len(test))
        base=tr.fit(run,path/"dmri",tr.original.Neighbor3DLogits(2,k=20),pool.geometry,
                    pool.y,train,"dmri",ARMS["dmri"],seed,identity+"/dmri")
        z=tr.inference(base,pool.geometry,torch.arange(len(pool.y)))
        probs=dict(dmri=z[test].softmax(1)[:,1].numpy())
        for arm in ("zero_bold","story","math"):
            torch.manual_seed(seed)
            status(run,"training",fold=fold,stage=arm,train_rows=len(train),test_rows=len(test))
            net=tr.fit(run,path/arm,tr.original.EndpointEvidence(base),
                       lambda rows:pool.auxiliary(rows,z,arm),pool.y,train,arm,ARMS[arm],seed,identity+"/"+arm)
            out=tr.inference(net.forward_cached,lambda rows:pool.auxiliary(rows,z,arm),test)
            probs[arm]=out.softmax(1)[:,1].numpy()
        labels,subjects=pool.y[test].numpy(),pool.subject[test].numpy()
        metrics={arm:tr.original.metric_record(labels,prob,subjects) for arm,prob in probs.items()}
        deltas={arm:{m:metrics[arm][m]-metrics["zero_bold"][m] for m in tr.METRICS} for arm in ("story","math")}
        target=path/"held_out.npz"
        tmp=path/"held_out.tmp.npz"
        np.savez_compressed(tmp,rows=test.numpy(),label=labels,subject=subjects,**probs)
        tmp.replace(target)
        results.append(dict(fold=fold,models=metrics,over_zero_bold=deltas))
        save(run/"comparison_summary.json",dict(complete=False,counts=marker["counts"],folds=results))
    save(run/"comparison_summary.json",dict(complete=True,counts=marker["counts"],folds=results,
         models={arm:tr.moments([f["models"][arm] for f in results]) for arm in ARMS},
         over_zero_bold={arm:tr.moments([f["over_zero_bold"][arm] for f in results]) for arm in ("story","math")}))
    save(run/"ALL_FRONTAL_AF_COMPLETE.json",dict(complete=True,subjects=200,folds=5,
         summary_sha256=digest(run/"comparison_summary.json"),finished=str(datetime.now())))
    status(run,"complete",folds=5)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--train",action="store_true")
    args=p.parse_args()
    run=args.run
    ids,folds,records,tracks,binding=inputs(run)
    if args.preflight:
        preflight(run,records,tracks,binding)
        return
    if args.train:
        train(run,ids,folds,binding)
        return
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(run/"preflight.json")["binding"]==binding
        if (run/"ALL_FRONTAL_AF_COMPLETE.json").exists():
            return
        save(run/"launch.json",dict(pid=os.getpid(),started=str(datetime.now()),gpus=0,workers=WORKERS))
        try:
            status(run,"preparing",verified=0,total=200)
            prepare(run,ids,folds,records,tracks,binding)
            subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--run",str(run),"--train"],check=True)
            assert read(run/"ALL_FRONTAL_AF_COMPLETE.json")["complete"]
        except Exception:
            status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main()
