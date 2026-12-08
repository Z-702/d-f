from pathlib import Path
from collections import Counter
import hashlib,json,nibabel as n,numpy as np
from nibabel.freesurfer import read_annot,read_label,read_geometry
from scipy.spatial import cKDTree
r=Path("/data01/zixi/ISBI/result/chcp_joint200_20261119")
raw=Path("/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip")
m=json.loads((r/"joint_manifest.json").read_text())["subjects"]
folds=json.loads((r/"folds.json").read_text())
def key(s): return hashlib.sha256(("native_af_probe_v1_"+s).encode()).hexdigest()
ids=[s for f in folds for s in sorted(f["test_subjects"],key=key)[:(3 if f["fold"] in [1,2] else 2)]]
out={}
for s in ids:
 p=raw/s
 lab=p/"T1w"/s/"label"
 gid=n.load(str(p/"T1w/Native"/(s+".L.white.native.surf.gii")))
 white=gid.agg_data("pointset")
 native_tri=gid.agg_data("triangle")
 fs_xyz,fs_tri=read_geometry(str(p/"T1w"/s/"surf/lh.white"))
 assert len(white)==len(fs_xyz)
 # Connectivity retains the vertex index map (winding can differ).
 assert np.array_equal(np.sort(native_tri,axis=1),np.sort(fs_tri,axis=1))
 cortex=read_label(str(lab/"lh.cortex.label")).astype(int)
 d,names=(lambda v:(v[0],[k.decode() for k in v[2]]))(read_annot(str(lab/"lh.aparc.a2009s.annot")))
 q,dk=(lambda v:(v[0],[k.decode() for k in v[2]]))(read_annot(str(lab/"lh.aparc.annot")))
 f=Path(m[s]["af"]).resolve().parent/"tracts/AF_left.tck"
 tck=n.streamlines.load(str(f),lazy_load=True)
 end=np.asarray([t for line in tck.streamlines for t in (line[0],line[-1])])
 vox=n.load(str(p/"T1w/Diffusion/nodif_brain_mask.nii.gz"))
 pts=n.affines.apply_affine(np.linalg.inv(vox.affine),end)
 assert np.mean(((pts>=0)&(pts<np.asarray(vox.shape))).all(1))>.99
 dist,idx=cKDTree(white[cortex]).query(end)
 v=cortex[idx]
 hg=d==names.index("G_temp_sup-G_T_transv")
 assert hg.any()
 # Feasibility mask only. Use native Heschl centroid to clip broad temporal parcels.
 pt=d==names.index("G_temp_sup-Plan_tempo")
 post=pt | ((white[:,1] <= np.mean(white[hg,1])) & np.isin(d,[names.index(k) for k in ("G_temp_sup-Lateral","S_temporal_sup","G_temporal_middle")]))
 masks={
  "IFG_DK":np.isin(q,[dk.index("parsopercularis"),dk.index("parstriangularis")]),
  "IFG_BA44_45":np.isin(np.arange(len(white)),np.r_[read_label(str(lab/"lh.BA44.label")),read_label(str(lab/"lh.BA45.label"))]),
  "Planum_temporale":pt,"Posterior_temporal_broad_pilot":post}
 assert all(len(mask)==len(white) and mask.any() for mask in masks.values())
 hits={}
 for name,mask in masks.items():
  hits[name]={}
  for mm in (3,4):
   sel=(dist<=mm)&mask[v]
   hits[name][str(mm)]=[int(sel.sum()),len(np.unique(v[sel]))]
 near=dist<=3
 frontal=(near & masks["IFG_BA44_45"][v]).reshape(-1,2)
 narrow=(near & pt[v]).reshape(-1,2)
 broad=(near & post[v]).reshape(-1,2)
 connect=lambda roi:int(((frontal[:,0]&roi[:,1])|(frontal[:,1]&roi[:,0])).sum())
 out[s]=dict(tracked=int(tck.header["count"]),hits=hits,paired_tracts={"PT":connect(narrow),"posterior_broad":connect(broad)})
 print(s,out[s],flush=True)
summary={}
for name in out[ids[0]]["hits"]:
 arr=np.array([out[s]["hits"][name]["3"] for s in ids])
 summary[name]=dict(nonzero_subjects=int(np.sum(arr[:,0]>0)),median_endpoints=float(np.median(arr[:,0])),
      range_endpoints=[int(arr[:,0].min()),int(arr[:,0].max())],median_unique_vertices=float(np.median(arr[:,1])),
      min_unique_vertices=int(arr[:,1].min()))
print("summary",json.dumps(dict(n=len(ids),probe=summary),indent=2))

print("paired_summary", {k: [int(np.min(x)),float(np.median(x)),int(np.max(x)),int(np.sum(x>0))] for k in ("PT","posterior_broad") for x in [np.array([v["paired_tracts"][k] for v in out.values()])]})
pa=[]
for sid in m:
 d=raw/sid/"MNINonLinear/Results/tfMRI_Language_PA"
 needed=["tfMRI_Language_PA_Atlas.dtseries.nii","Movement_Regressors.txt","EVs/math.txt","EVs/story.txt"]
 if all((d/f).is_file() and (d/f).stat().st_size for f in needed):pa.append(sid)
print("PA file-complete",len(pa),"pilot", len(set(pa)&set(ids)))
