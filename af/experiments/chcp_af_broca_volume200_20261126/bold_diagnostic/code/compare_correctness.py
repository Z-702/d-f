"""Compare geometry errors with independent held-out frontal BOLD predictions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from compare_bold import FRAMES, LEFT, SOURCE, hash_, infer, read, save


def subject_data(record):
    path=SOURCE/"inputs"/record["subject"]/"features.npz"
    assert hash_(path)==record["sha256"]
    with np.load(path,allow_pickle=False) as z:
        track=z["source_streamline"]
        side=z["frontal_side"]
        xyz=z["geometry"][track,side*24]
        y=z["label"]
        profile=z["bold"][:,0]
    files=list(record["bold_sources"])
    cifti=nib.load(next(p for p in files if p.endswith(".dtseries.nii")))
    brain=cifti.header.get_axis(1)
    available=brain.vertex[brain.name==LEFT]
    mesh=nib.load(next(p for p in files if p.endswith(".L.midthickness.32k_fs_LR.surf.gii")))
    assert len(mesh.agg_data("pointset"))==brain.nvertices[LEFT]
    d,index=cKDTree(mesh.agg_data("pointset")[available]).query(xyz)
    assert d.max()<=4.00001
    _,first,vertex=np.unique(index,return_inverse=True,return_index=True)
    feature=profile[first]
    assert np.array_equal(feature[vertex],profile)
    has=np.zeros((len(first),2),bool)
    has[vertex,y]=True
    return y,vertex,feature,has,track


def overlap(y,d,b,e,mask,score):
    d_ok,b_ok,e_ok=[x==y for x in (d,b,e)]
    out=dict(rows=int(mask.sum()),both_correct=int((mask&d_ok&b_ok).sum()),
             dmri_only_correct=int((mask&d_ok&~b_ok).sum()),
             bold_only_correct=int((mask&~d_ok&b_ok).sum()),
             both_wrong=int((mask&~d_ok&~b_ok).sum()),
             evidence_correct_when_dmri_wrong_bold_correct=int((mask&~d_ok&b_ok&e_ok).sum()),
             evidence_correct_when_both_wrong=int((mask&~d_ok&~b_ok&e_ok).sum()))
    out["bold_accuracy"]=float(b_ok[mask].mean())
    out["bold_auc"]=float(roc_auc_score(y[mask],score[mask])) if np.unique(y[mask]).size==2 else None
    return out


def predict(plan,cases,modes=("waveform","contrast_only")):
    ids=plan["subjects"]
    count=np.array([len(c[0]) for c in cases])
    end=np.r_[0,count.cumsum()]
    y=np.concatenate([c[0] for c in cases])
    dm=np.full(len(y),-1,np.int8)
    ev=dm.copy()
    scores={k:np.full(len(y),np.nan) for k in modes}
    clean=np.concatenate([(~c[3].all(1))[c[1]] for c in cases])
    for f in plan["folds"]:
        with np.load(SOURCE/f"fold_{f['fold']}"/"held_out.npz",allow_pickle=False) as data:
            r,s,truth,dp,ep=(data[k] for k in ("rows","subject","label","dmri","evidence"))
        assert np.array_equal(truth,y[r]) and np.all(dm[r]<0)
        assert set(ids[i] for i in np.unique(s))==set(f["test_subjects"])
        assert np.array_equal(s,np.searchsorted(end[1:],r,side="right"))
        dm[r]=dp>=.5
        ev[r]=ep>=.5
        x,z,weights=[],[],[]
        for j in (ids.index(k) for k in f["train_subjects"]):
            _,_,feature,has,_=cases[j]
            mask=has.sum(1)==1
            labels=has[mask].argmax(1)
            x.append(feature[mask])
            z.append(labels)
            weights.append(1./np.bincount(labels,minlength=2)[labels])
        x,z,w=np.concatenate(x),np.concatenate(z),np.concatenate(weights)
        w=w/w.mean()
        for mode in scores:
            def input_for(profile):
                if mode=="waveform":
                    return profile
                two=profile.reshape(-1,2,FRAMES).mean(2)
                return (two[:,0]-two[:,1])[:,None]
            scaler=StandardScaler().fit(input_for(x),sample_weight=w)
            model=LogisticRegression(C=1.,max_iter=500).fit(scaler.transform(input_for(x)),z,sample_weight=w)
            for j in np.unique(s):
                _,vertex,feature,_,_=cases[j]
                pp=model.predict_proba(scaler.transform(input_for(feature)))[:,1]
                scores[mode][end[j]:end[j+1]]=pp[vertex]
    assert (dm>=0).all() and (ev>=0).all() and all(np.isfinite(v).all() for v in scores.values())
    return end,y,dm,ev,scores,clean


def main():
    out=Path.cwd()
    plan=read(SOURCE/"protocol.json")
    proof=read(SOURCE/"inputs_verified.json")
    assert proof["complete"] and proof["binding"]==hash_(SOURCE/"protocol.json")
    assert read(SOURCE/"ALL_5_FOLDS_COMPLETE.json")["summary_sha256"]==hash_(SOURCE/"comparison_summary.json")
    ids=plan["subjects"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        cases=list(pool.map(subject_data,(proof["subjects"][s] for s in ids)))
    end,y,dm,ev,scores,clean=predict(plan,cases)
    result={}
    for k,p in scores.items():
        b=p>=.5
        result[k]={name:overlap(y,dm,b,ev,mask,p) for name,mask in
                   (("all",np.ones(len(y),bool)),("unambiguous",clean),("non_Broca",y==0),("Broca",y==1))}
    # Give each represented vertex one contribution within each subject/class/error cell.
    per_subject=[]
    for j,(labels,vertex,profile,has,_) in enumerate(cases):
        d_ok=dm[end[j]:end[j+1]]==labels
        keep=~has.all(1)[vertex]
        x=profile.reshape(-1,2,FRAMES).mean(2)
        contrast=x[:,0]-x[:,1]
        cells={}
        for c in (0,1):
            for correct in (True,False):
                idx=np.unique(vertex[(labels==c)&(d_ok==correct)&keep])
                cells[f"{c}_{correct}"]=float(contrast[idx].mean(dtype=np.float64)) if len(idx) else None
        per_subject.append(cells)
    tests={}
    for name,a,b in (("non_Broca_wrong_minus_correct","0_False","0_True"),
                     ("Broca_wrong_minus_correct","1_False","1_True"),
                     ("class_gap_when_both_correct_groups_present","1_True","0_True"),
                     ("class_gap_when_both_error_groups_present","1_False","0_False")):
        paired=np.array([[row[a],row[b]] for row in per_subject if row[a] is not None and row[b] is not None])
        tests[name]=dict(group_a_mean=float(paired[:,0].mean()),group_b_mean=float(paired[:,1].mean()),
                         **infer(paired[:,0]-paired[:,1]))
    adjustment=0.
    for i,k in enumerate(sorted(tests,key=lambda k:tests[k]["p"])):
        adjustment=min(1.,max(adjustment,(len(tests)-i)*tests[k]["p"]))
        tests[k]["p_holm"]=adjustment
    paired=np.array([[row["1_True"]-row["0_True"],row["1_False"]-row["0_False"]] for row in per_subject
                      if all(v is not None for v in row.values())])
    gap= dict(correct=float(paired[:,0].mean()),wrong=float(paired[:,1].mean()),
              **infer(paired[:,1]-paired[:,0]))
    output=dict(subjects=len(ids),rows=len(y),method="subject-held-out frontal BOLD logistic; training deduplicated by cortical vertex; equal weight per subject and class",
                tests=tests,same_subject_class_gap_wrong_minus_correct=gap,correctness=result)
    save(out/"dmri_bold_correctness.json",output)
    print(output,flush=True)


if __name__=="__main__":
    main()
