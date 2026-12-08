"""Compare the stored frontal-end Story and Math profiles at the subject level."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

import hashlib
import json

SOURCE=Path("/data01/zixi/ISBI/result/chcp_af_broca_volume200_20261126")
LABELS=("non-Broca","Broca")
CONDITIONS=("Story","Math")
LEFT="CIFTI_STRUCTURE_CORTEX_LEFT"
FRAMES=18


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)


def hash_(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def case(rec):
    sid=rec["subject"]
    source=SOURCE/"inputs"/sid/"features.npz"
    assert hash_(source)==rec["sha256"]
    with np.load(source,allow_pickle=False) as z:
        geo,tr,side,y,series=(z[x] for x in ("geometry","source_streamline","frontal_side","label","bold"))
    head=geo[tr,side*24]
    x=series[:,0,:].reshape(-1,2,FRAMES)
    assert np.isfinite(x).all()
    assert np.bincount(y,minlength=2).tolist()==rec["counts"]
    files=list(rec["bold_sources"])
    path=next(p for p in files if p.endswith(".dtseries.nii"))
    mesh=next(p for p in files if p.endswith(".L.midthickness.32k_fs_LR.surf.gii"))
    ci=nib.load(path)
    brain=ci.header.get_axis(1)
    assert abs(ci.header.get_axis(0).step-.71)<.001
    actual=brain.vertex[brain.name==LEFT]
    xyz=nib.load(mesh).agg_data("pointset")
    assert len(xyz)==brain.nvertices[LEFT] and len(np.unique(actual))==len(actual)
    distance,index=cKDTree(xyz[actual]).query(head)
    assert np.max(distance)<=4.00001
    vertex=actual[index]
    uniq,start,restore=np.unique(vertex,return_index=True,return_inverse=True)
    profile=x[start]
    assert np.array_equal(profile[restore],x)
    occupied=np.zeros((len(uniq),2),bool)
    occupied[restore,y]=True
    shared=occupied.all(1)
    groups={}
    for name,usable in (("unambiguous_vertices",~shared),("all_vertices",np.ones(len(uniq),bool))):
        mask=occupied & usable[:,None]
        counts=mask.sum(0)
        assert counts.min()>0
        means=np.stack([profile[v].mean(0,dtype=np.float64) for v in mask.T])
        groups[name]=dict(vertices=counts.tolist(),profile=means.tolist())
    return dict(subject=sid,rows=len(y),shared_vertices=int(shared.sum()),vertices=int(len(uniq)),
                mixed_vertex_rows=int(shared[restore].sum()),groups=groups)


def infer(d):
    n=len(d)
    mu=np.mean(d)
    sd=np.std(d,ddof=1)
    se=sd/np.sqrt(n)
    width=stats.t.ppf(.975,n-1)*se
    return dict(mean=float(mu),ci95=[float(mu-width),float(mu+width)],paired_dz=float(mu/sd),
                p=float(stats.ttest_1samp(d,0).pvalue),n_subjects=n,
                subjects_positive=int((d>0).sum()))


def compare(records, name):
    data=np.asarray([r["groups"][name]["profile"] for r in records])
    means=data.mean(-1)
    effect=means[:,1]-means[:,0]
    diff={"Story_Broca_minus_non":infer(effect[:,0]),"Math_Broca_minus_non":infer(effect[:,1]),
          "Story_minus_Math_Broca_minus_non":infer(effect[:,0]-effect[:,1])}
    # Holm correction across the three prespecified between-label contrasts.
    order=sorted(diff,key=lambda k:diff[k]["p"])
    adjusted=0.
    for i,k in enumerate(order):
        adjusted=min(1.,max(adjusted,(len(order)-i)*diff[k]["p"]))
        diff[k]["p_holm"]=adjusted
    vertices=np.asarray([r["groups"][name]["vertices"] for r in records])
    halfwidth=stats.t.ppf(.975,len(data)-1)*data.std(0,ddof=1)/np.sqrt(len(data))
    return dict(vertices=vertices.sum(0).tolist(),median_vertices_per_subject=np.median(vertices,axis=0).tolist(),
                average_over_frames=means.mean(0).tolist(),contrasts=diff,
                curve_mean=data.mean(0).tolist(),curve_ci95_halfwidth=halfwidth.tolist())


def plot(out, primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a=np.asarray(primary["curve_mean"])
    err=np.asarray(primary["curve_ci95_halfwidth"])
    t=np.arange(4,22)*.71
    fig,axes=plt.subplots(1,2,figsize=(10,4.35),sharey=True)
    for i,ax in enumerate(axes):
        for k,color in ((0,"#9b491b"),(1,"#2266a5")):
            ax.plot(t,a[k,i],color=color,label=LABELS[k],linewidth=2)
            ax.fill_between(t,a[k,i]-err[k,i],a[k,i]+err[k,i],color=color,alpha=.15,linewidth=0)
        ax.axhline(0,color=".7",linewidth=.7)
        ax.set_title(CONDITIONS[i])
        ax.set_xlabel("Seconds after event onset")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Standardized BOLD (residual SD)")
    handles,labels=axes[1].get_legend_handles_labels()
    fig.suptitle("Frontal endpoint BOLD in the AF classifier",fontsize=14,y=.96)
    fig.legend(handles,labels,loc="lower center",frameon=False,ncol=2,bbox_to_anchor=(.5,.025))
    fig.subplots_adjust(left=.105,right=.98,bottom=.24,top=.84,wspace=.18)
    fig.savefig(out/"story_math_profiles.png",dpi=180)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",required=True,type=Path)
    out=ap.parse_args().out.resolve()
    run=read(SOURCE/"protocol.json")
    proof=read(SOURCE/"inputs_verified.json")
    assert proof["complete"] and set(run["subjects"])==set(proof["subjects"]) and len(run["subjects"])==200
    assert proof["binding"]==hash_(SOURCE/"protocol.json")
    with ProcessPoolExecutor(max_workers=6) as pool:
        records=list(pool.map(case,(proof["subjects"][s] for s in run["subjects"])))
    m={k:compare(records,k) for k in ("unambiguous_vertices","all_vertices")}
    summary=dict(subjects=len(records),fibers=sum(r["rows"] for r in records),labels=LABELS,
                 conditions=CONDITIONS,frames=FRAMES,rows_at_mixed_vertices=sum(r["mixed_vertex_rows"] for r in records),
                 mixed_vertices=sum(r["shared_vertices"] for r in records),
                 model_input="Language AP frontal endpoint; event-average standardized by residual SD",
                 subject_weighting="one equal-weight mean per unique left cortical vertex, then per paired subject",
                 comparisons=m,source_manifest_sha256=hash_(SOURCE/"inputs_verified.json"))
    plot(out,m["unambiguous_vertices"])
    save(out/"subjects.json",records)
    save(out/"summary.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="comparisons"}))
    for name,d in m.items():
        print(name,d["vertices"],d["average_over_frames"],d["contrasts"],flush=True)


if __name__=="__main__":
    main()
