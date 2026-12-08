"""Render native-RAS white-matter passage QC at two viewpoints."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import nibabel as nib
import numpy as np

from near_broca import MAIN_TRIM, RADII, TRIMS, Neighborhood, aligned_surfaces, digest


def plot_subject(run,sid,track,radius):
    folder=run/"subjects"/sid
    with np.load(folder/"candidate_fibers.npz",allow_pickle=False) as data:
        positive=data["source_streamline"][(data["roi_group"]==1) & ~data["near_roi_boundary"]]
        hard=data["source_streamline"][data["near_broca_negative"][:,TRIMS.index(MAIN_TRIM),RADII.index(radius)]]
    rng=np.random.default_rng(20261126+int(sid))
    positive=np.sort(rng.choice(positive,size=min(26,len(positive)),replace=False))
    hard=np.sort(rng.choice(hard,size=min(26,len(hard)),replace=False))
    wanted=set(positive.tolist())|set(hard.tolist())
    curves={i:line for i,line in enumerate(nib.streamlines.load(str(track),lazy_load=True).streamlines) if i in wanted}
    assert set(curves)==wanted
    fs,orig,white,pial,face,cortex,broca,_,outward,_,_=aligned_surfaces(sid)
    neighborhood=Neighborhood(fs,orig,white,cortex,broca,outward)
    volume,dist=neighborhood.voxels_for_plot()
    volume=volume[dist<=radius]
    patch=face[broca[face].all(axis=1)]
    fig=plt.figure(figsize=(12.6,6.8),facecolor="white")
    for j,(elev,azim) in enumerate(((15,180),(26,134)),1):
        ax=fig.add_subplot(1,2,j,projection="3d")
        ax.add_collection3d(Poly3DCollection(pial[patch], facecolor="#7035ab", alpha=.20,linewidths=0))
        ax.add_collection3d(Poly3DCollection(white[patch],facecolor="#7035ab",alpha=.12,linewidths=0))
        plot_voxels=volume[::max(1,len(volume)//7000)]
        ax.scatter(*plot_voxels.T,s=3.5,c="#17a878",alpha=.23,depthshade=False,linewidths=0)
        for group,color in ((positive,"#2875b4"),(hard,"#c64b23")):
            ax.add_collection3d(Line3DCollection([curves[x] for x in group], colors=color,linewidths=.85,alpha=.68))
        if j==1:
            relevant=[pial[broca],volume]+list(curves.values())
            points=np.concatenate(relevant)
            lo,hi=np.percentile(points,[0,100],axis=0)+np.array([[-2]*3,[2]*3])
            ax.set_title("Full AF trajectories",fontsize=12,pad=5)
        else:
            lo,hi=np.percentile(np.concatenate((pial[broca],volume)),[0,100],axis=0)+np.array([[-6]*3,[6]*3])
            ax.set_title("Broca white matter, oblique view",fontsize=12,pad=5)
        if j == 2:
            # Matplotlib 3.7 does not clip 3D line collections at axis limits.
            # Replace the full tracks by contiguous local spans before rendering.
            for collection in list(ax.collections)[-2:]:
                collection.remove()
            for group,color in ((positive,"#2875b4"),(hard,"#c64b23")):
                parts=[]
                for i in group:
                    curve=curves[i]
                    inside=((curve>=lo)&(curve<=hi)).all(1)
                    edges=np.flatnonzero(np.diff(np.r_[False,inside,False]))
                    parts.extend(curve[a:b] for a,b in zip(edges[::2],edges[1::2]) if b-a>=2)
                ax.add_collection3d(Line3DCollection(parts,colors=color,linewidths=1.,alpha=.8))
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]),
               xlabel="R (mm)",ylabel="A (mm)",zlabel="S (mm)")
        ax.set_box_aspect(hi-lo)
        ax.set_proj_type("ortho")
        ax.view_init(elev=elev,azim=azim)
        ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=.015,right=.966,top=.89,bottom=.13,wspace=.04)
    fig.suptitle(f"CHCP {sid}  |  Near-Broca AF white-matter passage  |  {radius} mm",fontsize=16,y=.97)
    fig.legend(handles=[
        Patch(facecolor="#7035ab", alpha=.4, label="Broca cortical ROI"),
        Line2D([],[],marker="o",color="#17a878",markersize=6,linestyle="None",label="Qualified white-matter voxels"),
        Line2D([],[],color="#2875b4",label=f"Broca-positive (n={len(positive)})"),
        Line2D([],[],color="#c64b23",label=f"Near-Broca negative (n={len(hard)})"),
    ],loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.028),fontsize=10)
    path=run/f"qc_{sid}.png"
    fig.savefig(path,dpi=160)
    plt.close(fig)
    return dict(subject=sid,file=path.name,radius_mm=radius,positive_ids=positive.tolist(),
                near_negative_ids=hard.tolist(),white_matter_voxels=len(volume),sha256=digest(path))


def render(run,cases,items):
    def count(case):
        return next(v["near_broca_negative"] for v in case["counts"]
                    if v["trim_mm"]==MAIN_TRIM and v["radius_mm"]==5 and not v["buffered"])
    hard_count=[count(case) for case in cases]
    center=np.median(hard_count)
    other=min((case for case in cases if case["subject"]!="3001"),
              key=lambda case:(abs(count(case)-center),case["subject"]))
    selected=[next(case for case in cases if case["subject"]=="3001"),other]
    figures=[]
    for case in selected:
        sid=case["subject"]
        radius=5 if count(case)>0 else 8
        figures.append(plot_subject(run,sid,Path(items[sid]["track"]),radius))
    return figures
