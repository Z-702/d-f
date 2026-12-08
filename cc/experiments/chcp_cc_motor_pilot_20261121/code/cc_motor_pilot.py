"""Track and audit actual M1–M1 and S1–S1 callosal fibers on CHCP."""
from cc_track import AF_RUN, BUNDLES, N_TRACKS, SHARED, af, check_shared, digest, read, save, track

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import traceback

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_brainnetome import motor_input, motor_residual

NAMES = ("M1_M1", "S1_S1")
M1 = ("A4hf","A4ul","A4t","A4tl","A4ll")
S1 = ("A1/2/3ulhf","A1/2/3tonIa","A2","A1/2/3tru","A1/2/3ll")
WORKERS = 6
AP = "tfMRI_Motor_AP"


def sample(folds):
    def key(s):
        return hashlib.sha256(("cc_motor_tracking_pilot_v1_"+s).encode()).hexdigest()
    sids=[s for fold in folds for s in sorted(
        (s for s in fold["test_subjects"] if s!="3001"),key=key)[:6]]
    assert len(sids)==len(set(sids))==30
    return sids


def cortical_labels(ann):
    mapping={}
    for hemi,h in enumerate("LR"):
        for category,areas in enumerate((M1,S1)):
            for area in areas:
                name=area+"_"+h
                label=ann[h.lower()+"h"][name]
                mapping[name]=(1+2*hemi+category,
                    1000*(1+hemi)+label["lut_id"], 1000*(3+hemi)+label["embedded_index"])
    assert len({x for _,a,b in mapping.values() for x in (a,b)})==2*len(mapping)
    return mapping


def endpoint_samples(folder,record,sid,mapping):
    im=nib.load(record["native_volume"])
    seg=np.asanyarray(im.dataobj)
    inv=np.linalg.inv(im.affine)
    category={code:item[0] for item in mapping.values() for code in item[1:]}
    area={code:name for name,item in mapping.items() for code in item[1:]}
    pairs,summary=[],{}
    for bundle in BUNDLES:
        path=folder/"tracts"/(bundle+".tck")
        lines=nib.streamlines.load(str(path),lazy_load=True).streamlines
        native=np.asarray([[line[0],line[-1]] for line in lines],dtype=np.float64)
        assert native.ndim==3 and native.shape[1:]==(2,3)
        vox=np.rint(nib.affines.apply_affine(inv,native)).astype(int)
        inside=np.all((vox>=0)&(vox<seg.shape),axis=2)
        raw=np.zeros(inside.shape,dtype=np.int32)
        raw[inside]=seg[tuple(vox[inside].T)]
        labels=np.zeros(raw.shape,dtype=np.uint8)
        for val,c in category.items():
            labels[raw==val]=c
        oriented=np.sort(labels,axis=1)
        valid=np.flatnonzero(((oriented==[1,3]).all(1))|((oriented==[2,4]).all(1)))
        swap=labels[valid,0]>=3
        ij=np.stack((swap,~swap),axis=1).astype(int)
        ends=native[valid[:,None],ij]
        codes=raw[valid[:,None],ij]
        classes=(oriented[valid,0]-1).astype(np.int64)
        names=np.asarray([[area[a],area[b]] for a,b in codes],dtype="U24").reshape(-1,2)
        sizes=np.bincount(classes,minlength=2).tolist()
        summary[bundle]=dict(tracked=len(native),endpoints_outside_grid=int((~inside).sum()),
          anatomy_counts=dict(zip(NAMES,sizes)),
          M1_S1_mixed=int(np.sum((oriented==[1,4]).all(1)|(oriented==[2,3]).all(1))),
          bilateral_upper_limbs=int(((names[:,0]=="A4ul_L")&(names[:,1]=="A4ul_R")).sum()),
          bilateral_lower_limbs=int(((names[:,0]=="A4ll_L")&(names[:,1]=="A4ll_R")).sum()))
        pairs.append(dict(source=valid,side=swap.astype(np.uint8),ends=ends,label=classes,native_codes=codes,
                          endpoint_parcels=names))
    return pairs,summary


def bold_lookup(sid, mni, archive, mapping, hemi, points, expected, motion, tr):
    region=hemi.lower()+"h"
    raw=af.RAW/sid
    surf=nib.load(mni/f"Native/{sid}.{hemi}.midthickness.native.surf.gii")
    xyz,triangles=surf.agg_data("pointset"),surf.agg_data("triangle")
    white,tri=nib.freesurfer.read_geometry(str(raw/f"T1w/{sid}/surf/{region}.white"))
    annotation,_,names=nib.freesurfer.read_annot(str(
        archive/f"freesurfer_subjects/{sid}/label/{region}.BN_Atlas.annot"))
    assert len(xyz)==len(white)==len(annotation) and np.array_equal(tri,triangles),(sid,hemi)
    roi=np.asarray(nib.load(mni/f"Native/{sid}.{hemi}.roi.native.shape.gii").agg_data()).ravel()
    assert len(roi)==len(xyz) and np.isfinite(roi).all()
    cortical=np.flatnonzero(roi>0)
    d,n=cKDTree(xyz[cortical]).query(points)
    vertices=cortical[n]
    vertex,index=np.unique(vertices,return_inverse=True)
    gii=nib.load(mni/f"Results/{AP}/{AP}.{hemi}.native.func.gii")
    assert len(gii.darrays)==288 and all(a.data.shape==(len(roi),) for a in gii.darrays)
    assert gii.meta.get("AnatomicalStructurePrimary") == ("CortexLeft" if hemi=="L" else "CortexRight")
    data=np.stack([a.data[vertex] for a in gii.darrays]).astype(np.float64)
    finite=np.isfinite(data).all(0)&(data.mean(0)>0)
    data[:,~finite]=0
    bold,valid=motor_residual(data,motion,tr)
    valid=(finite&valid)[index]&(d<=af.CORTEX_DISTANCE_MM)
    parcel=np.array([mapping.get(name.decode(),(0,0,0))[0] for name in names])
    aid=annotation[vertices]
    got=np.zeros(len(aid),dtype=parcel.dtype)
    keep=(aid>=0)&(aid<len(parcel))
    got[keep]=parcel[aid[keep]]
    return dict(valid=valid,distance=d,vertex=vertices,matching_atlas=got==expected,
                table=bold,table_vertices=vertex,row_to_table=index)


def motor_qc(sid,pairs,archive,mapping):
    mni=af.RAW/sid/"MNINonLinear"
    raw=np.concatenate([row["ends"] for row in pairs])
    assert len(raw)>0,(sid,"no cross-hemisphere homologous fibers")
    warp=af.BatchFslWarp(mni/"xfms/acpc_dc2standard.nii.gz", mni/"xfms/standard2acpc_dc.nii.gz")
    endpoint=raw.reshape(-1,3)
    mapped=warp.transform(endpoint)
    ref=np.linspace(0,len(endpoint)-1,min(len(endpoint),128),dtype=int)
    error=af.validate_direct_warp(sid,endpoint[ref],mapped[ref],mni/"xfms/acpc_dc2standard.nii.gz",mni)
    mapped=mapped.reshape(-1,2,3)
    fmri,movement=motor_input(sid)
    run=nib.load(fmri)
    ts=run.header.get_axis(0)
    assert run.shape[0]==288 and ts.start==0 and abs(ts.step-.71)<.001
    motion=np.loadtxt(movement,ndmin=2)
    label=np.concatenate([row["label"] for row in pairs])
    left,right=(bold_lookup(sid,mni,archive,mapping,h,mapped[:,j],label+1+2*j,motion,float(ts.step))
                for j,h in enumerate("LR"))
    return mapped,left,right,error


def obtain(run,sid,record,binding):
    folder=run/"subjects"/sid
    marker=folder/"complete.json"
    cache=folder/"eligible_fibers.npz"
    if marker.exists():
        rec=read(marker)
        assert rec["subject"]==sid and rec["binding"]==binding and digest(cache)==rec["cache_sha256"]
        return rec
    archive=Path(record["native_volume"]).parent
    annotation=read(archive/"annotation_audit.json")
    mapping=cortical_labels(annotation)
    tracks=track(run,sid)
    pairs,summary=endpoint_samples(folder,record,sid,mapping)
    assert all(summary[k]["tracked"]==tracks["bundles"][k]["count"] for k in BUNDLES)
    xyz,left,right,error=motor_qc(sid,pairs,archive,mapping)
    good=left["valid"]&right["valid"]
    same=left["matching_atlas"]&right["matching_atlas"]
    arrays={}
    offset=0
    for i,bundle in enumerate(BUNDLES):
        r=pairs[i]
        m=slice(offset,offset+len(r["label"]))
        offset+=len(r["label"])
        valid=good[m]
        vals={}
        for outcome,c in zip(NAMES,(0,1)):
            use=valid&(r["label"]==c)
            v=np.column_stack((left["vertex"][m][use],right["vertex"][m][use]))
            vals[outcome]=dict(usable=int(use.sum()),both_BOLD_vertices_same_atlas_group=int(np.sum(use&same[m])),
                 left_vertices=len(np.unique(v[:,0])),right_vertices=len(np.unique(v[:,1])),
                 distinct_vertex_pairs=len(np.unique(v,axis=0)))
        arrays[bundle+"_ends_mni"]=xyz[m][valid].astype(np.float32)
        arrays[bundle+"_label"]=r["label"][valid]
        arrays[bundle+"_track_index"]=r["source"][valid]
        arrays[bundle+"_native_left_endpoint_index"]=r["side"][valid]
        arrays[bundle+"_native_volume_codes"]=r["native_codes"][valid]
        arrays[bundle+"_parcels"]=r["endpoint_parcels"][valid]
        for h,d in zip("LR",(left,right)):
            arrays[bundle+"_"+h+"_vertex"]=d["vertex"][m][valid]
            arrays[bundle+"_"+h+"_bold_index"]=d["row_to_table"][m][valid]
        summary[bundle]["BOLD_QC"]=vals
    for h,d in zip("LR",(left,right)):
        arrays[h+"_BOLD"]=d["table"]
        arrays[h+"_vertices"]=d["table_vertices"]
    tmp=folder/"eligible_fibers.tmp.npz"
    np.savez_compressed(tmp,**arrays)
    tmp.replace(cache)
    rec=dict(subject=sid,bundles=summary,binding=binding,gpus=0,
             fsl_validation_max_mm=error,cache_sha256=digest(cache))
    save(marker,rec)
    return rec


def minmax(v):
    return [int(min(v)),int(max(v))]


def coverage(records,bundles):
    result={}
    eligible={}
    for name in NAMES:
        raw=[sum(r["bundles"][b]["anatomy_counts"][name] for b in bundles) for r in records]
        q=[sum(r["bundles"][b]["BOLD_QC"][name]["usable"] for b in bundles) for r in records]
        matching=[sum(r["bundles"][b]["BOLD_QC"][name]["both_BOLD_vertices_same_atlas_group"]
                      for b in bundles) for r in records]
        vertices=[max(r["bundles"][b]["BOLD_QC"][name]["distinct_vertex_pairs"] for b in bundles) for r in records]
        eligible[name]=np.array(q)
        result[name]=dict(anatomical=int(sum(raw)),BOLD_eligible=int(sum(q)),median_per_subject=float(np.median(q)),
             range_per_subject=minmax(q),atlas_concordant_BOLD_pairs=int(sum(matching)),
             per_subject_median_distinct_vertex_pairs=float(np.median(vertices)))
    least=np.minimum(*eligible.values())
    result["subjects_with_both"]={str(n):int((least>=n).sum()) for n in (1,20,64)}
    return result


def geometric_audit(run,sids,folds,bundles):
    parts=[]
    for subject_index,sid in enumerate(sids):
        with np.load(run/"subjects"/sid/"eligible_fibers.npz",allow_pickle=False) as z:
            for b in bundles:
                y=z[b+"_label"]
                parts.append((z[b+"_ends_mni"].reshape(-1,6),y,np.full(len(y),subject_index),np.full(len(y),BUNDLES.index(b))))
    x,y,who,source=map(np.concatenate,zip(*parts))
    results={"folds":[]}
    for fold in folds:
        idx=[i for i,sid in enumerate(sids) if sid in set(fold["test_subjects"])]
        test=np.isin(who,idx)
        train=~test
        if len(np.unique(y[test]))<2 or len(np.unique(y[train]))<2:
            results["folds"].append(dict(fold=fold["fold"],eligible=False))
            continue
        tests={}
        delta=x[:,3:]-x[:,:3]
        candidates=dict(endpoint_xyz=make_pipeline(StandardScaler(),LogisticRegression(
                        max_iter=500,class_weight="balanced")),relative_displacement=make_pipeline(
                        StandardScaler(),LogisticRegression(max_iter=500,class_weight="balanced")),
                        endpoint_xyz_nonlinear=HistGradientBoostingClassifier(
                        max_iter=80,max_leaf_nodes=12,class_weight="balanced",random_state=73))
        for name,model in candidates.items():
            features=delta if name=="relative_displacement" else x
            model.fit(features[train],y[train])
            p=model.predict_proba(features[test])[:,1]
            tests[name]=dict(accuracy=float(accuracy_score(y[test],p>=.5)),
                             balanced_accuracy=float(balanced_accuracy_score(y[test],p>=.5)),
                             auc=float(roc_auc_score(y[test],p)))
        if len(bundles)==2:
            tests["TractSeg_bundle_only"]=dict(accuracy=float(accuracy_score(y[test],source[test])),
                        balanced_accuracy=float(balanced_accuracy_score(y[test],source[test])),
                        auc=float(roc_auc_score(y[test],source[test])))
        results["folds"].append(dict(fold=fold["fold"],eligible=True,tests=tests,
            test_subjects=len(idx),test_rows=int(test.sum()),test_class_counts=np.bincount(y[test],minlength=2).tolist()))
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    run=args.run
    lock=(run/"controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ids,folds,_=check_shared(SHARED)
    manifest=AF_RUN/"input_manifest.json"
    verified=read(AF_RUN/"ALL_200_BRAINNETOME_VERIFIED.json")
    assert verified["complete"] and digest(manifest)==verified["manifest_sha256"]
    source=read(manifest)["subjects"]
    assert set(ids)==set(source)
    sids=sample(folds)
    config=dict(subjects=sids,separate_reference="3001",source_sha256=digest(manifest),
        folds_sha256=digest(SHARED/"folds.json"),M1=list(M1),S1=list(S1),bundles=list(BUNDLES),
        tracks_per_bundle=N_TRACKS,cortex_max_distance_mm=af.CORTEX_DISTANCE_MM,
        code_sha256={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name("cc_track.py"))},
        sample_rule="six fixed hash-selected subjects per shared held-out fold",cpu_workers=WORKERS,gpus=0)
    protocol=run/"protocol.json"
    if protocol.exists():
        assert read(protocol)==config
    else:
        save(protocol,config)
    binding=digest(protocol)
    if args.preflight:
        case=obtain(run,"3001",source["3001"],binding)
        save(run/"preflight.json",dict(passed=True,result=case))
        print(json.dumps(case,ensure_ascii=False),flush=True)
        return
    assert read(run/"preflight.json")["result"]["binding"]==binding
    save(run/"launch.json",dict(pid=os.getpid(),started=str(datetime.now()),gpus=0,workers=WORKERS))
    if (run/"ALL_CC_PILOT_COMPLETE.json").exists():
        return
    passed,errors={},{}
    options={"combined":BUNDLES,**{k:(k,) for k in BUNDLES}}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures={pool.submit(obtain,run,s,source[s],binding):s for s in sids}
        for f in as_completed(futures):
            sid=futures[f]
            try:
                passed[sid]=f.result()
            except Exception:
                errors[sid]=traceback.format_exc()
                save(run/"errors.json",errors)
                print(sid,errors[sid],flush=True)
            state=dict(phase="processing",usable=len(passed),failed=len(errors),total=len(sids),
                       last_subject=sid,gpus=0,pid=os.getpid(),updated=str(datetime.now()))
            save(run/"status.json",state)
            print(state,flush=True)
            if passed:
                save(run/"interim_coverage.json",dict(n=len(passed),
                     groups={k:coverage(list(passed.values()),v) for k,v in options.items()}))
    if errors:
        save(run/"status.json",dict(phase="blocked",usable=len(passed),failed=len(errors),total=len(sids),gpus=0))
        raise RuntimeError("A pilot subject failed")
    save(run/"status.json",dict(phase="coordinates_audit",usable=len(passed),failed=0,total=len(sids),gpus=0))
    save(run/"summary.json",dict(complete=True,subjects=sids,
         reference_3001=read(run/"preflight.json")["result"]["bundles"],
         coverage={k:coverage(list(passed.values()),v) for k,v in options.items()},
         geometric_audit={k:geometric_audit(run,sids,folds,v) for k,v in options.items()}))
    save(run/"ALL_CC_PILOT_COMPLETE.json",dict(complete=True,subjects=len(passed),
         summary_sha256=digest(run/"summary.json"),finished=str(datetime.now())))
    save(run/"status.json",dict(phase="complete",usable=len(passed),failed=0,total=len(sids),gpus=0))


if __name__=="__main__":
    main()
