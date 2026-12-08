"""Diagnose why the original bounded Evidence correction leaves BOLD-agreeing errors."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from compare_bold import FRAMES, SOURCE, hash_, infer, read, save
from compare_correctness import predict,subject_data

OLD=SOURCE.parent/"chcp_af_broca_volume20_20261126"
CAP=4.


def boundaries(cases,ids,proof):
    g=[]
    for subject,case in zip(ids,cases):
        tau,_,_,_,rows=case
        rec=proof["subjects"][subject]
        root=OLD if rec["volume_reused"] else SOURCE/"volume"
        path=root/"subjects"/subject/"mapping_pairs.npz"
        assert hash_(path)==rec["mapping_pair_sha256"]
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(z["volume_label"][rows],tau)
            assert (z["volume_side"][rows]>=0).all()
            side=z["surface_side"][rows]
            same=(side<0)|(side==z["volume_side"][rows])
            geo=z["frontal_distance_to_roi_edge_mm"][rows]
            surface=z["surface_label"][rows]
        g.append((np.where(same,geo,np.nan),surface))
    return tuple(np.concatenate(v) for v in zip(*g))


def describe(x,mask):
    vals=x[mask&np.isfinite(x)]
    if not len(vals):
        return None
    return dict(n=len(vals),mean=float(vals.mean()),
                p25_p50_p75=np.percentile(vals,[25,50,75]).tolist())


def bins(mask,ok,x,edges):
    out=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        use=mask&(x>=lo)&(x<hi)
        n=int(use.sum())
        hit=int((use&ok).sum())
        out.append(dict(lo=lo,hi=hi,n=n,rescued=hit,rate=hit/n if n else None))
    return out


def main():
    path=Path.cwd()
    plan=read(SOURCE/"protocol.json")
    proof=read(SOURCE/"inputs_verified.json")
    ids=plan["subjects"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        cases=list(pool.map(subject_data,(proof["subjects"][s] for s in ids)))
    end,y,dm,ev,b,clean=predict(plan,cases,modes=("waveform",))
    bold=b["waveform"]
    rescue=(ev==y)
    eligible=(dm!=y)&((bold>=.5)==y)
    assert int(eligible.sum())==18768 and int((eligible&rescue).sum())==2939
    dprob=np.full(len(y),np.nan)
    eprob=np.full(len(y),np.nan)
    for fold in plan["folds"]:
        with np.load(SOURCE/f"fold_{fold['fold']}"/"held_out.npz",allow_pickle=False) as row:
            dprob[row["rows"]]=row["dmri"]
            eprob[row["rows"]]=row["evidence"]
    assert np.isfinite(dprob).all() and np.isfinite(eprob).all()
    dconf=np.maximum(dprob,1-dprob)
    bconf=np.where(y==1,bold,1-bold)
    sign=2*y-1
    e_margin=sign*logit(eprob.clip(1e-12,1-1e-12))
    d_margin=sign*logit(dprob.clip(1e-12,1-1e-12))
    delta=e_margin-d_margin
    impossible=eligible&(dconf>=expit(CAP))
    assert not (impossible&rescue).any()
    assert np.max(np.abs(delta[eligible&~impossible]))<=4.005
    missed=eligible&~rescue
    wrong_direction=missed&~impossible&(delta<=0.)
    insufficient=missed&~impossible&(delta>0.)
    assert (wrong_direction|insufficient|impossible).sum()==missed.sum()

    geo,surface=boundaries(cases,ids,proof)
    s=np.repeat(np.arange(len(ids)),np.diff(end))
    story=[]
    vertex=[]
    cell_offset=0
    for _,v,features,_,_ in cases:
        averaged=features.reshape(-1,2,FRAMES).mean(2)
        story.append((averaged[:,0]-averaged[:,1])[v])
        vertex.append(v+cell_offset)
        cell_offset+=len(features)
    contrast=np.concatenate(story)
    vertex=np.concatenate(vertex)
    fields=dict(dmri_confidence=dconf,bold_true_class_score=bconf,endpoint_boundary_geodesic_mm=geo,
                story_minus_math=contrast)
    report={}
    for key,class_mask in (("all",np.ones(len(y),bool)),("Broca",y==1),("non_Broca",y==0)):
        report[key]={}
        for state,chosen in (("rescued",rescue),("unrescued",~rescue)):
            mask=eligible&class_mask&chosen
            vertices=np.unique(vertex[mask],return_index=True)[1]
            distinct=np.flatnonzero(mask)[vertices]
            only_vertex=np.zeros(len(y),bool)
            only_vertex[distinct]=True
            border=mask&np.isfinite(geo)
            subset=mask&(surface>=0)
            report[key][state]=dict(n=int(mask.sum()),subjects_with_any=len(np.unique(s[mask])),
                near_boundary_2mm=int((border&(geo<=2)).sum()),boundary_n=int(border.sum()),
                agreement_count=int((subset&(surface==y)).sum()),agreement_denominator=int(subset.sum()),
                **{k:describe(x,only_vertex if k=="story_minus_math" else mask) for k,x in fields.items()})
    # Paired subject contrast within each label, after vertex deduplication.
    within={}
    for c in (0,1):
        for key,x in fields.items():
            diff=[]
            for j in range(len(ids)):
                row=slice(end[j],end[j+1])
                values=[]
                for flag in (True,False):
                    mask=eligible[row]&(rescue[row]==flag)&(y[row]==c)&np.isfinite(x[row])
                    candid=np.flatnonzero(mask)
                    if key=="story_minus_math":
                        candid=candid[np.unique(vertex[row][candid],return_index=True)[1]]
                    values.append(np.mean(x[row][candid]) if len(candid) else np.nan)
                if np.isfinite(values).all():
                    diff.append(values[0]-values[1])
            within[f"{c}_{key}"]=infer(np.asarray(diff))
    by_subj=np.bincount(s[eligible],minlength=len(ids))
    misses=np.bincount(s[missed],minlength=len(ids))
    local=dict(candidates=len(by_subj[by_subj>0]),subjects_any_missed=int((misses>0).sum()),
               top_10_subjects_missed_fraction=float(np.sort(misses)[-10:].sum()/misses.sum()),
               top_10_subjects_eligible_fraction=float(np.sort(by_subj)[-10:].sum()/by_subj.sum()))
    confidence_edges=[.5,.6,.7,.8,.9,.95,float(expit(CAP)),1.00001]
    boundary_edges=[0,2.000001,5.000001,1e6]
    scoped=(("all",eligible),("eligible_and_clean_BOLD_vertex",eligible&clean))
    joint=[]
    for a,b in zip(confidence_edges[:-1],confidence_edges[1:]):
        ix=eligible&(dconf>=a)&(dconf<b)
        joint.append(dict(lo=a,hi=b,boundaries=bins(ix,rescue,geo,boundary_edges)))
    out=dict(eligible=int(eligible.sum()),rescued=int((eligible&rescue).sum()),by_label=report,
             paired_subject_differences_rescued_minus_unrescued=within,
             miss_mechanism=dict(over_theoretical_cap=int(impossible.sum()),
                                 under_cap_wrong_direction_or_zero=int(wrong_direction.sum()),
                                 under_cap_right_direction_but_insufficient=int(insufficient.sum())),
             by_dmri_confidence={key:bins(mask,rescue,dconf,confidence_edges) for key,mask in scoped},
             by_endpoint_boundary=bins(eligible,rescue,geo,boundary_edges),confidence_and_boundary=joint,
             under_cap_positive_margin_correction=describe(delta,insufficient),
             subjects=local)
    save(path/"rescue_diagnostic.json",out)
    print(out,flush=True)


if __name__=="__main__":
    main()
