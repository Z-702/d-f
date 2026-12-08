"""Subject-level native-ROI Language AP activation, task coupling and AF association."""
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
import fcntl
import json
from pathlib import Path
import sys
import traceback

import nibabel as nib
import numpy as np
from scipy.linalg import solve, toeplitz
from scipy.signal import fftconvolve
from scipy.stats import gamma, rankdata, t, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RESULT = Path("/data01/zixi/ISBI/result")
SOURCE = RESULT / "chcp_af_brainnetome200_all_eligible_20261120"
sys.path.insert(0, str(SOURCE/"code"))
from prepare_brainnetome import SHARED, PILOT, FRONTAL, TEMPORAL, af, digest, read, save, check_shared

RUN_NAME = "tfMRI_Language_AP"
REGIONS = ("broca_candidate", "posterior_temporal_candidate")
CONDITIONS = ("story", "math")
WORKERS = 2
UPSAMPLE = 8
MOTION_LIMIT = .5
MIN_CLEAN = .8
PRIMARY = ("broca_story_minus_math_psc", "temporal_story_minus_math_psc",
           "broca_seed_story_minus_math_ppi")
STRUCTURE = ("af_pair_fraction", "mean_native_length_mm")
CONFOUNDS = ("mean_relative_rms_mm", "retained_fraction", "broca_area_mm2", "temporal_area_mm2")


def paths(sid, record):
    raw = af.RAW/sid
    root = raw/"MNINonLinear"
    func = root/"Results"/RUN_NAME
    label_root = Path(record["native_volume"]).parent
    return dict(source_label=label_root/f"freesurfer_subjects/{sid}/label/lh.BN_Atlas.annot",
        annotation_audit=label_root/"annotation_audit.json",
        white=raw/f"T1w/{sid}/surf/lh.white",
        surface=root/f"Native/{sid}.L.midthickness.native.surf.gii",
        cortex_mask=root/f"Native/{sid}.L.roi.native.shape.gii",
        native_bold=func/(RUN_NAME+".L.native.func.gii"), header=func/(RUN_NAME+"_Atlas.dtseries.nii"),
        motion=func/"Movement_Regressors.txt", rms=func/"Movement_RelativeRMS.txt",
        story=func/"EVs/story.txt", math=func/"EVs/math.txt")


def vertex_areas(xyz, triangles):
    a,b,c = xyz[triangles].transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a),axis=1)/6.
    return np.bincount(triangles.ravel(),weights=np.repeat(area,3),minlength=len(xyz))


def native_signals(sid, source):
    annotation, _, names = nib.freesurfer.read_annot(str(source["source_label"]))
    audit = read(source["annotation_audit"])["lh"]
    parcellation = np.zeros(len(annotation),dtype=np.int16)
    official = {code for group in (FRONTAL,TEMPORAL) for code in group}
    found = set()
    for index,name in enumerate(names):
        rec = audit.get(name.decode())
        if rec and rec["lut_id"] in official:
            assert rec["embedded_index"] == index
            found.add(rec["lut_id"])
            parcellation[annotation==index]=rec["lut_id"]
    assert found == official, (sid,found,official)
    surf = nib.load(source["surface"])
    xyz,triangles = surf.agg_data("pointset"),surf.agg_data("triangle")
    white, white_triangles = nib.freesurfer.read_geometry(str(source["white"]))
    assert len(xyz) == len(white) == len(annotation) and np.array_equal(triangles,white_triangles)
    atlasroi = np.asarray(nib.load(source["cortex_mask"]).agg_data()).ravel()
    assert atlasroi.shape == annotation.shape and np.isfinite(atlasroi).all()
    area = vertex_areas(xyz.astype(np.float64),triangles)
    mask = (atlasroi > 0) & (area > 0)
    masks = [np.flatnonzero(np.isin(parcellation, group) & mask) for group in (FRONTAL,TEMPORAL)]
    assert min(map(len,masks)) >= 20 and np.intersect1d(*masks).size == 0
    image = nib.load(source["native_bold"])
    axis = nib.load(source["header"]).header.get_axis(0)
    tr = float(axis.step)
    assert image.meta.get("AnatomicalStructurePrimary") == "CortexLeft"
    assert len(image.darrays) in (320,321) and abs(tr-.71)<.001 and axis.start == 0
    assert all(a.data.shape == annotation.shape for a in image.darrays)
    roi_report, series = [], []
    for idx in masks:
        arr = np.stack([a.data[idx] for a in image.darrays]).astype(np.float64)
        good = np.isfinite(arr).all(0) & (arr.mean(0)>0) & (arr.std(0)>1e-8)
        idx,arr = idx[good],arr[:,good]
        assert len(idx) >= 20 and good.mean() >= .8, (sid,len(idx),good.mean())
        roi_report.append(dict(vertices=len(idx),area_mm2=float(area[idx].sum()),
             valid_fraction=float(good.mean()),parcels={int(k):int(v) for k,v in zip(*np.unique(parcellation[idx],return_counts=True))}))
        series.append(np.average(arr,axis=1,weights=area[idx]))
    bold = np.column_stack(series)
    percent = 100*(bold/bold.mean(0)-1.)
    assert np.isfinite(percent).all() and (percent.std(0)>1e-8).all()
    return percent, tr, roi_report


def task_design(n,tr,source):
    dt = tr/UPSAMPLE
    times = np.arange(n*UPSAMPLE)*dt
    columns,info = [],{}
    for name in CONDITIONS:
        events=np.loadtxt(source[name],ndmin=2)
        assert events.shape[1]==3 and len(events)>=2 and np.isfinite(events).all()
        assert np.all(events[:,:2]>=0) and np.all(events[:,0]<n*tr)
        on = np.zeros(len(times))
        for start,duration,amplitude in events:
            overlap=np.minimum(times+dt,start+duration)-np.maximum(times,start)
            on+=amplitude*np.clip(overlap/dt,0,1)
        columns.append(on)
        info[name]=dict(events=len(events),duration_seconds=float(events[:,1].sum()))
    boxes=np.column_stack(columns)
    hrt=np.arange(0,40,dt)
    hrf=gamma.pdf(hrt,6)-gamma.pdf(hrt,16)/6
    hrf *= dt / (hrf.sum()*dt)
    convolved=fftconvolve(boxes,hrf[:,None],axes=0)[:len(times):UPSAMPLE]
    derivative=np.gradient(convolved,axis=0)
    return boxes,hrf,convolved,derivative,info


def condition_number(design,clean):
    x = design[clean]
    norms = np.linalg.norm(x,axis=0)
    assert np.all(norms > 1e-10)
    s = np.linalg.svd(x/norms,compute_uv=False)
    assert s[-1] > 1e-7 and s[0]/s[-1] < 1e5
    return float(s[0]/s[-1])


def fit_ar1(design, y, clean):
    check = condition_number(design,clean)
    frames = np.flatnonzero(clean)
    initial = np.linalg.lstsq(design[frames],y[frames],rcond=None)[0]
    residual = y-design@initial
    before = frames[:-1][np.diff(frames)==1]
    rho = (residual[before]@residual[before+1])/max(residual[before]@residual[before],1e-10)
    rho = float(np.clip(rho,-.8,.8))
    gap=np.diff(frames)
    p=rho**gap
    w=np.sqrt(1-p*p)
    x=np.vstack((design[frames[0]],(design[frames[1:]]-p[:,None]*design[frames[:-1]])/w[:,None]))
    z=np.r_[y[frames[0]],(y[frames[1:]]-p*y[frames[:-1]])/w]
    b=np.linalg.lstsq(x,z,rcond=None)[0]
    return b,residual,dict(rho=rho,normalized_design_condition_number=check)


def ppi(seed,target,base,nuisance,boxes,hrf,clean):
    n=len(seed)
    seed_clean=seed-nuisance@np.linalg.lstsq(nuisance[clean],seed[clean],rcond=None)[0]
    target_clean=target-nuisance@np.linalg.lstsq(nuisance[clean],target[clean],rcond=None)[0]
    seed_z=seed_clean/seed_clean[clean].std()
    target_z=target_clean/target_clean[clean].std()
    kernel=np.zeros(n)
    coarse=hrf[::UPSAMPLE]*UPSAMPLE
    kernel[:min(n,len(coarse))]=coarse[:n]
    conv=toeplitz(kernel,np.zeros(n))
    second=np.diff(np.eye(n),n=2,axis=0)
    masked=conv[clean]
    regularizer=.1*(second.T@second)+.01*np.eye(n)
    neural=solve(masked.T@masked+regularizer,masked.T@seed_z[clean],assume_a="pos")
    neural-=neural.mean()
    up=np.interp(np.arange(n*UPSAMPLE)/UPSAMPLE,np.arange(n),neural)
    interaction=fftconvolve(up[:,None]*boxes,hrf[:,None],axes=0)[:n*UPSAMPLE:UPSAMPLE]
    design=np.column_stack((base,seed_z,interaction))
    beta,_,quality=fit_ar1(design,target_z,clean)
    return dict(story=float(beta[-2]),math=float(beta[-1]),story_minus_math=float(beta[-2]-beta[-1]),
                seed_main_effect=float(beta[-3]),**quality)


def activation_and_coupling(sid,source,trace,tr):
    n=len(trace)
    motion=np.loadtxt(source["motion"],ndmin=2)
    rms=np.loadtxt(source["rms"],ndmin=1)
    assert motion.shape[0]==len(rms)==n, (sid,n,motion.shape,len(rms))
    assert rms.shape==(n,) and np.isfinite(motion).all() and np.isfinite(rms).all() and np.all(rms>=0)
    clean=rms<=MOTION_LIMIT
    assert clean.mean()>=MIN_CLEAN, (sid,"motion retention",clean.mean())
    motion=motion-motion[clean].mean(0)
    motion=motion[:,motion[clean].std(0)>1e-8]
    motion/=motion[clean].std(0)
    n_dct=int(np.floor(2*n*tr/128))
    dct=np.cos(np.pi*(np.arange(n)[:,None]+.5)*np.arange(1,n_dct+1)/n)
    nuisance=np.column_stack((np.ones(n),np.linspace(-1,1,n),motion,dct))
    boxes,hrf,tasks,derivative,info=task_design(n,tr,source)
    for j,name in enumerate(CONDITIONS):
        active=boxes[::UPSAMPLE,j]>0
        info[name]["clean_task_frames"]=int(np.sum(clean & active))
        assert info[name]["clean_task_frames"] >= 20, (sid,name,info[name])
    base=np.column_stack((tasks,derivative,nuisance))
    act, residual=[], []
    for y in trace.T:
        beta,err,quality=fit_ar1(base,y,clean)
        act.append(dict(story=float(beta[0]),math=float(beta[1]),story_minus_math=float(beta[0]-beta[1]),**quality))
        residual.append(err[clean])
    corr=float(np.corrcoef(residual)[0,1])
    assert np.isfinite(corr)
    forward=ppi(trace[:,0],trace[:,1],base,nuisance,boxes,hrf,clean)
    reverse=ppi(trace[:,1],trace[:,0],base,nuisance,boxes,hrf,clean)
    return dict(broca_activation=act[0],temporal_activation=act[1],broca_seed_ppi=forward,
        temporal_seed_ppi=reverse,task_residual_r=corr,
        mean_relative_rms_mm=float(rms.mean()),retained_fraction=float(clean.mean()),
        frames=n,events=info), clean


def structure(item,record):
    sid=item["subject"]
    folder=Path(record["native_volume"]).parent
    if sid=="3001":
        path=folder/"AF_endpoint_assignment.npz"
        raw_key="brainnetome_native_volume_id"
    else:
        path=folder/"endpoint_assignments.npz"
        raw_key="native_volume_label"
        assert digest(path)==read(folder/"complete.json")["endpoint_sha256"]
    native=Path(item["track"])
    assert digest(native)==item["track_sha256"]
    from prepare_brainnetome import expansion, names_from_lut
    with np.load(path,allow_pickle=False) as z:
        assert np.array_equal(z["source_streamline"],np.arange(item["count"]))
        raw=z[raw_key]
    _,parcels=expansion.exp_view(raw,names_from_lut(PILOT),read(folder/"annotation_audit.json")["lh"])
    front=np.isin(parcels,FRONTAL)
    temp=np.isin(parcels,TEMPORAL)
    paired=(front[:,0]&temp[:,1])|(front[:,1]&temp[:,0])
    assert len(paired)==item["count"] and paired.any()
    n=int(paired.sum())
    assert n==record["coverage"]["profiles"]["core_frontotemporal"]["paired_streamlines"]
    lengths=[]
    for i,line in enumerate(nib.streamlines.load(str(native),lazy_load=True).streamlines):
        if paired[i]:
            lengths.append(np.linalg.norm(np.diff(line.astype(np.float64),axis=0),axis=1).sum())
    assert len(lengths)==n and np.all(np.isfinite(lengths)) and np.all(np.asarray(lengths)>0)
    return dict(left_af_count=len(paired),dual_roi_tracks=n,af_pair_fraction=n/len(paired),
        mean_native_length_mm=float(np.mean(lengths)),median_native_length_mm=float(np.median(lengths)),
        native_endpoint_cache_sha256=digest(path))


def subject(run,sid,item,record,binding):
    dest=run/"subjects"/sid
    dest.mkdir(parents=True,exist_ok=True)
    out=dest/"complete.json"
    if out.exists():
        result=read(out)
        assert result["binding"]==binding and result["subject"]==sid
        assert result["trace_sha256"]==digest(dest/"roi_timeseries.npz")
        return result
    source=paths(sid,record)
    missing=[str(p) for p in source.values() if not p.is_file() or p.stat().st_size==0]
    assert not missing,missing
    trace,tr,roi=native_signals(sid,source)
    fun,clean=activation_and_coupling(sid,source,trace,tr)
    anatomy=structure(item,record)
    path=dest/"roi_timeseries.npz"
    temp=dest/"roi_timeseries.tmp.npz"
    np.savez_compressed(temp,percent_signal=trace,tr=tr,clean=clean)
    temp.replace(path)
    result=dict(subject=sid,binding=binding,roi=roi,func=fun,structure=anatomy,
        trace_sha256=digest(path),inputs={k:af.sig(p) for k,p in source.items()})
    save(out,result)
    return result


def effect(data):
    x=np.asarray(data)
    assert len(x)>=2 and np.isfinite(x).all()
    mean,sd=float(x.mean()),float(x.std(ddof=1))
    half=float(t.ppf(.975,len(x)-1)*sd/np.sqrt(len(x)))
    test=ttest_1samp(x,0.)
    return dict(n=len(x),mean=mean,sd=sd,ci95=[mean-half,mean+half],p=float(test.pvalue),
                positive=int(np.count_nonzero(x>0)))


def holm(tests):
    order=sorted(tests,key=lambda k:tests[k]["p"])
    adjusted=0.
    for i,k in enumerate(order):
        adjusted=max(adjusted,min(1.,(len(order)-i)*tests[k]["p"]))
        tests[k]["p_holm"]=adjusted


def partial_rank(x,y,z):
    n=len(x)
    def standard(a):
        rank=rankdata(a,axis=0)
        return (rank-rank.mean(0))/np.maximum(rank.std(0),1e-10)
    nuisance=np.column_stack((np.ones(n),standard(z)))
    a,b=np.column_stack((standard(x),standard(y))).T
    da=a-nuisance@np.linalg.lstsq(nuisance,a,rcond=None)[0]
    db=b-nuisance@np.linalg.lstsq(nuisance,b,rcond=None)[0]
    r=float(np.corrcoef(da,db)[0,1])
    df=n-np.linalg.matrix_rank(nuisance)-1
    statistic=r*np.sqrt(df/max(1-r*r,1e-12))
    return dict(n=n,partial_spearman_r=r,p=float(2*t.sf(abs(statistic),df)))


def aggregate(run,records,ids,folds):
    names=list(PRIMARY)+["temporal_seed_story_minus_math_ppi","task_residual_fisher_z"]
    rows=[]
    for sid in ids:
        rec=records[sid]
        f,a,b=rec["func"],*rec["roi"]
        rows.append(dict(subject=sid,**rec["structure"],
            broca_story_minus_math_psc=f["broca_activation"]["story_minus_math"],
            temporal_story_minus_math_psc=f["temporal_activation"]["story_minus_math"],
            broca_seed_story_minus_math_ppi=f["broca_seed_ppi"]["story_minus_math"],
            temporal_seed_story_minus_math_ppi=f["temporal_seed_ppi"]["story_minus_math"],
            task_residual_fisher_z=float(np.arctanh(np.clip(f["task_residual_r"],-.999999,.999999))),
            broca_area_mm2=a["area_mm2"],temporal_area_mm2=b["area_mm2"],
            broca_vertices=a["vertices"],temporal_vertices=b["vertices"],
            mean_relative_rms_mm=f["mean_relative_rms_mm"],retained_fraction=f["retained_fraction"]))
    def col(k):
        return np.array([r[k] for r in rows])
    state={k:effect(col(k)) for k in names}
    holm({k:state[k] for k in PRIMARY})
    y=col(PRIMARY[2])
    z=np.column_stack([col(k) for k in CONFOUNDS])
    x=np.column_stack([col(k) for k in STRUCTURE])
    assoc={k:partial_rank(x[:,i],y,z) for i,k in enumerate(STRUCTURE)}
    holm(assoc)
    predict={}
    for name,features in (("nuisance_only",z),("nuisance_plus_AF",np.column_stack((z,x)))):
        oof=np.zeros(len(y))
        baseline=np.zeros(len(y))
        for fold in folds:
            train=np.isin(ids,fold["train_subjects"])
            test=np.isin(ids,fold["test_subjects"])
            assert train.sum()==160 and test.sum()==40
            model=make_pipeline(StandardScaler(),Ridge(alpha=1.))
            model.fit(features[train],y[train])
            oof[test]=model.predict(features[test])
            baseline[test]=np.mean(y[train])
        error=float(np.mean((y-oof)**2))
        predict[name]=dict(n=len(y),rmse=float(np.sqrt(error)),
            r2_vs_training_fold_mean=float(1-error/np.mean((y-baseline)**2)),
            pearson_r=float(np.corrcoef(y,oof)[0,1]))
        for row,value in zip(rows,oof):
            row[name+"_prediction"]=float(value)
    tmp=run/"subjects.tmp.csv"
    with tmp.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(run/"subjects.csv")
    counts=col("dual_roi_tracks")
    summary=dict(complete=True,subjects=len(ids),tests=state,structure_association=assoc,
         structure_heldout_prediction=predict,left_af_streamlines=int(col("left_af_count").sum()),
         dual_roi_streamlines=int(counts.sum()), paired_count_range=[int(counts.min()),int(counts.max())],
         paired_count_median=float(np.median(counts)),
         tasks={k:sorted({r["func"]["events"][k]["events"] for r in records.values()}) for k in CONDITIONS},
         median_retained_fraction=float(np.median(col("retained_fraction"))))
    save(run/"summary.json",summary)
    save(run/"ALL_LANGUAGE_COUPLING_COMPLETE.json",dict(complete=True,subjects=len(ids),
        summary_sha256=digest(run/"summary.json"),finished=str(datetime.now()),gpus=0))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    run=args.run
    run.mkdir(parents=True,exist_ok=True)
    lock=(run/"controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ids,folds,_=check_shared(SHARED)
    source=SOURCE/"input_manifest.json"
    manifest=read(source)
    proof=read(SOURCE/"ALL_200_BRAINNETOME_VERIFIED.json")
    assert proof["complete"] and proof["subjects"]==200 and proof["manifest_sha256"]==digest(source)
    assert manifest["complete"] and set(manifest["subjects"])==set(ids)
    protocol=SOURCE/"preparation_protocol.json"
    assert digest(protocol)==proof["preparation_protocol_sha256"]
    items={i["subject"]:i for i in read(protocol)["items"]}
    record=manifest["subjects"]
    config=dict(input_manifest_sha256=digest(source),folds_sha256=digest(SHARED/"folds.json"),
        code_sha256=digest(Path(__file__)),source_prep_code_sha256=digest(SOURCE/"code/prepare_brainnetome.py"),
        region_names=list(REGIONS),brainnetome_parcels=[list(FRONTAL),list(TEMPORAL)],
        task=RUN_NAME,primary_contrasts=list(PRIMARY),structure_features=list(STRUCTURE),
        structure_confounds=list(CONFOUNDS),motion_rms_limit_mm=MOTION_LIMIT,minimum_retention=MIN_CLEAN,
        ppi="TR-resolution ridge and curvature deconvolution, canonical double gamma, two condition interactions",
        subjects=ids,workers=WORKERS,gpus=0)
    cfg=run/"protocol.json"
    if cfg.exists():
        assert read(cfg)==config
    else:
        save(cfg,config)
    binding=digest(cfg)
    if args.preflight:
        result=subject(run,"3001",items["3001"],record["3001"],binding)
        save(run/"preflight.json",dict(passed=True,subject="3001",binding=binding,result=result))
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return
    assert read(run/"preflight.json")["binding"]==binding
    if (run/"ALL_LANGUAGE_COUPLING_COMPLETE.json").exists():
        print("Already complete",flush=True)
        return
    save(run/"launch.json",dict(pid=os.getpid(),started=str(datetime.now()),binding=binding,
        workers=WORKERS,gpus=0))
    records,errors={},{}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        pending={pool.submit(subject,run,s,items[s],record[s],binding):s for s in ids}
        for future in as_completed(pending):
            sid=pending[future]
            try:
                records[sid]=future.result()
            except Exception:
                errors[sid]=traceback.format_exc()
                save(run/"errors.json",errors)
                print(sid,errors[sid],flush=True)
            status=dict(phase="processing",complete=len(records),failed=len(errors),total=len(ids),
                        last_subject=sid,pid=os.getpid(),gpus=0,updated=str(datetime.now()))
            save(run/"status.json",status)
            print(status,flush=True)
    if errors:
        save(run/"status.json",dict(phase="blocked",complete=len(records),failed=len(errors),total=len(ids),gpus=0))
        raise RuntimeError("Some participant inputs need attention")
    aggregate(run,records,ids,folds)
    save(run/"status.json",dict(phase="complete",complete=len(records),failed=0,total=len(ids),gpus=0))


if __name__=="__main__":
    main()
