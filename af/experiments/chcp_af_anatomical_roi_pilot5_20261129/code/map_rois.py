"""Five-person bilateral anatomical AF endpoint check. Only structural inputs are read."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")

import fcntl
from itertools import combinations
from pathlib import Path
import sys
from time import sleep
import traceback
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from track_right import ROOT, SUBJECTS, digest, read, save

RAW = Path("/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip")
TRACKS = ROOT / "chcp_af_brainnetome200_all_eligible_20261120/preparation_protocol.json"
BN = ROOT / "chcp_af_brainnetome_pilot_20261119"
LUT = BN / "atlas/BN_Atlas_210_LUT.txt"
FSL = Path("/data01/software/fsl/data")
JXML = FSL / "atlases/Juelich.xml"
JPROB = FSL / "atlases/Juelich/Juelich-prob-2mm.nii.gz"
FRONTAL = ("parsopercularis", "parstriangularis", "parsorbitalis", "precentral",
           "rostralmiddlefrontal", "caudalmiddlefrontal", "superiorfrontal")
TEMPORAL = ("superiortemporal", "middletemporal", "inferiortemporal", "bankssts",
            "transversetemporal", "fusiform", "temporalpole")
BROCA_DK = ("parsopercularis", "parstriangularis")
BROCA_BN = ("A44d", "A45c", "A45r", "A44op")
VARIANTS = ("DK", "Julich_BA44_45_plus_DK_pSTG", "BN", "BN_pMTG_extension", "BN_wm3mm")
CLASSES = ("neither_target", "broca_only", "pstg_only", "both_targets")


def surf(path):
    g = nib.load(path)
    return g.agg_data("pointset"), g.agg_data("triangle")


def annot(path):
    values, _, names = nib.freesurfer.read_annot(str(path))
    return values, [n.decode() for n in names]


def dice(a,b):
    n = a.sum()+b.sum()
    return float(2*(a&b).sum()/n) if n else None


def match_pairs(labels, masks):
    pairs = {}
    for a,b in combinations(labels,2):
        x,y = labels[a],labels[b]
        use = masks & (x>=0) & (y>=0)
        pairs[a+"__"+b] = dict(n=int(use.sum()),
           same=int((use & (x==y)).sum()),
           by_class_dice={k:dice(use&(x==i),use&(y==i)) for i,k in enumerate(CLASSES)})
    return pairs


def label(front, back, valid, domain):
    # State -1 marks a distance failure. State -2 marks a mapped pair outside
    # the predeclared frontal–temporal compartments, including ambiguous orientation.
    result = np.full(len(valid),-1,dtype=np.int8)
    result[valid] = -2
    use = valid & domain
    result[use] = front[use].astype(np.int8) + 2*back[use].astype(np.int8)
    return result


def load_julich():
    im = nib.load(JPROB)
    standard = nib.load(FSL/"standard/MNI152_T1_2mm.nii.gz")
    assert im.shape[:3] == standard.shape and np.allclose(im.affine,standard.affine)
    labels = {n.text:int(n.attrib["index"]) for n in ET.parse(JXML).findall(".//label")}
    maps = {h:[np.asarray(im.dataobj[...,labels[f"GM Broca's area BA{k} {h}"]], np.float32)
               for k in (44,45)] for h in ("L","R")}
    assert all(m.max()<=100 and m.max()>=50 for ms in maps.values() for m in ms)
    return im.affine, maps


def ai_masks(sid, h, j_affine, j_maps, bn_folder):
    t1 = RAW/sid/"T1w"
    fs = t1/sid
    hemi = h.lower()+"h"
    w, triangles = surf(t1/"Native"/f"{sid}.{h}.white.native.surf.gii")
    mni, mf = surf(RAW/sid/"MNINonLinear/Native"/f"{sid}.{h}.midthickness.native.surf.gii")
    fn, ff = nib.freesurfer.read_geometry(str(fs/"surf"/f"{hemi}.white"))
    im = nib.load(fs/"mri/orig.mgz")
    native = nib.affines.apply_affine(im.affine@np.linalg.inv(im.header.get_vox2ras_tkr()),fn)
    fs_error = np.linalg.norm(native-w,axis=1).max()
    assert fs_error<.01 and len(w)==len(mni) and np.isfinite(mni).all()
    assert np.array_equal(np.sort(triangles,axis=1),np.sort(ff,axis=1))
    assert np.array_equal(np.sort(triangles,axis=1),np.sort(mf,axis=1))
    cx = np.zeros(len(w),bool)
    cx[nib.freesurfer.read_label(str(fs/"label"/f"{hemi}.cortex.label"))] = True
    dk, dn = annot(fs/"label"/f"{hemi}.aparc.annot")
    bn, bnames = annot(bn_folder/"freesurfer_subjects"/sid/"label"/f"{hemi}.BN_Atlas.annot")
    assert len(dk)==len(bn)==len(w)
    def in_dk(names):
        return cx & np.isin(dk,[dn.index(k) for k in names])
    def in_bn(names):
        return cx & np.isin(bn,[bnames.index(k+"_"+h) for k in names])
    cutoff = float(np.quantile(w[in_dk(("transversetemporal",)),1],.05))
    post = w[:,1]<=cutoff
    dk_pstg = in_dk(("superiortemporal",)) & post
    coords = nib.affines.apply_affine(np.linalg.inv(j_affine),mni).T
    j = np.stack([map_coordinates(m,coords,order=1) for m in j_maps],axis=1)
    roi = dict(dk_broca=in_dk(BROCA_DK), dk_pstg=dk_pstg,
               julich_broca=cx & (j.max(axis=1)>=25),
               bn_broca=in_bn(BROCA_BN), bn_pstg=in_bn(("A22c",)),
               bn_extend=in_bn(("A21c","A37dl")))
    assert all(m.any() for m in roi.values()),(sid,h,{k:int(v.sum()) for k,v in roi.items()})
    return w,cx,in_dk(FRONTAL),in_dk(TEMPORAL),roi,j,cutoff,float(fs_error),bnames


def sample_volume(bn_folder, ep):
    im = nib.load(bn_folder/"BN_Atlas_wmparc_3mm_in_diffusion.nii.gz")
    data = np.asanyarray(im.dataobj)
    ijk = np.floor(nib.affines.apply_affine(np.linalg.inv(im.affine),ep)+.5).astype(int)
    inside = ((ijk>=0)&(ijk<np.asarray(data.shape))).all(-1)
    assert inside.mean()>.99
    values = np.zeros(ep.shape[:2], dtype=np.int32)
    values[inside] = data[tuple(ijk[inside].T)]
    return values


def run_case(run, sid, h, track, proof, atlas, lut):
    out = run/"subjects"/sid/h
    out.mkdir(parents=True,exist_ok=True)
    track_sha = proof["track_sha256" if h=="L" else "sha256"]
    assert digest(track)==track_sha
    bn_folder = BN if sid=="3001" else BN/"expansion12_20261119/subjects"/sid
    w,cx,f,t,roi,j,cutoff,error,bnames = ai_masks(sid,h,atlas[0],atlas[1][h],bn_folder)
    seq = nib.streamlines.load(str(track),lazy_load=True)
    ep = np.asarray([[line[0],line[-1]] for line in seq.streamlines])
    assert ep.shape==(proof["count"],2,3) and np.isfinite(ep).all()
    vert = np.flatnonzero(cx)
    dist,idx = cKDTree(w[vert]).query(ep)
    v = vert[idx]
    direct = f[v[:,0]] & t[v[:,1]]
    reverse = f[v[:,1]] & t[v[:,0]]
    domain = direct | reverse
    row = np.arange(len(ep))
    front_side = reverse.astype(int)
    frontal,temporal = v[row,front_side],v[row,1-front_side]
    volume = sample_volume(bn_folder,ep)
    offset = (1000,3000) if h=="L" else (2000,4000)
    def vhit(side,names):
        full = [name+"_"+h for name in names]
        values = [offset[0]+lut[name] for name in full]+[offset[1]+bnames.index(name) for name in full]
        return np.isin(volume[row,side],values)
    masks = [(roi["dk_broca"][frontal],roi["dk_pstg"][temporal]),
             (roi["julich_broca"][frontal],roi["dk_pstg"][temporal]),
             (roi["bn_broca"][frontal],roi["bn_pstg"][temporal]),
             (roi["bn_broca"][frontal],(roi["bn_pstg"]|roi["bn_extend"])[temporal]),
             (vhit(front_side,BROCA_BN),vhit(1-front_side,("A22c",)))]
    acceptable = {}
    primary = None
    for mm in (2,3,5):
        valid = (dist<=mm).all(1)
        types = {k:label(a,b,valid,domain) for k,(a,b) in zip(VARIANTS,masks)}
        if mm==3:
            primary=types
        acceptable[str(mm)] = dict(unmapped=int((~valid).sum()),
                    mapped_outside_frontal_temporal=int((valid&~domain).sum()),
                    valid_frontal_temporal=int((valid&domain).sum()),
                    counts={k:np.bincount(x[x>=0],minlength=4).tolist() for k,x in types.items()},
                    agreement=match_pairs(types,valid&domain))
    # Histology threshold sensitivity uses the same assigned frontal endpoints and the same posterior ROI.
    valid = (dist<=3).all(1)
    sensitivity = {str(p): int((valid&domain&(j[frontal].max(axis=1)>=p)).sum()) for p in (10,25,50)}
    np.savez_compressed(out/"endpoint_assignments.npz",source_streamline=row,endpoint_xyz=ep,
                        surface_vertex=v,endpoint_distance_mm=dist,frontal_side=np.where(domain,front_side,-1),
                        frontal_temporal=domain,julich_probability=j[v],**primary)
    np.savez_compressed(out/"native_rois.npz",vertices=w,cortex=cx,frontal_compartment=f,
                        temporal_compartment=t,julich_BA44=j[:,0],julich_BA45=j[:,1],**roi)
    record = dict(subject=sid,hemisphere=h,tracked=len(ep),surface_scanner_max_error_mm=error,
                  anterior_posterior_DK_cutoff_mm=cutoff,roi_vertices={k:int(m.sum()) for k,m in roi.items()},
                  broca_roi_dice={a+"__"+b:dice(roi[a],roi[b]) for a,b in
                                 combinations(("dk_broca","julich_broca","bn_broca"),2)},
                  pstg_roi_dice=dice(roi["dk_pstg"],roi["bn_pstg"]),
                  julich_front_endpoint_threshold_counts=sensitivity,thresholds=acceptable,
                  track_sha256=track_sha,endpoint_sha256=digest(out/"endpoint_assignments.npz"),
                  roi_sha256=digest(out/"native_rois.npz"))
    save(out/"summary.json",record)
    print(sid,h,record["thresholds"]["3"]["counts"],flush=True)
    return record


def main(run):
    with (run/"mapping.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"ALL_PILOT_COMPLETE.json").exists():
            return
        left = {item["subject"]:item for item in read(TRACKS)["items"] if item["subject"] in SUBJECTS}
        assert set(left)==set(SUBJECTS)
        atlas = load_julich()
        lut = {name:int(k) for k,name,*_ in (s.split() for s in LUT.read_text().splitlines() if s.strip())}
        report = []
        plan = dict(subjects=list(SUBJECTS),gpus=0,methods=list(VARIANTS),classes=list(CLASSES),
            source="unchanged verified left AF; right AF tracked with existing MSMT-CSD peaks and TractSeg",
            anatomy="closest valid ipsilateral native white-surface vertex. Fixed frontal and temporal compartments.",
            dk_pstg="DK STG posterior to 5th percentile of ipsilateral transverse temporal native ACPC Y."
                    " Exploratory anatomical landmark rule.",
            julich="FSL histological BA44/45 maximum probability >=25% sampled on native-topology MNI midthickness;"
                   " use the same DK posterior ROI to isolate the frontal atlas change.",
            volume="Compare BN surface to existing BN WM3mm volume with the same surface eligible rows and orientation.",
            label_inputs="T1, structural surfaces, atlas maps and diffusion tractography only",
            hashes={str(p):digest(p) for p in (JXML,JPROB,LUT,TRACKS,Path(__file__))})
        cfg=run/"protocol.json"
        if cfg.exists():
            assert read(cfg)==plan
        else:
            save(cfg,plan)
        for sid in SUBJECTS:
            p=left[sid]
            report.append(run_case(run,sid,"L",Path(p["track"]),p,atlas,lut))
        save(run/"status.json",dict(phase="waiting_for_right_tracking",mapped_cases=len(report),gpus=0))
        for sid in SUBJECTS:
            while not (run/"tracking"/sid/"complete.json").exists():
                if (run/"RIGHT_TRACKS_FAILED.json").exists():
                    raise RuntimeError(read(run/"RIGHT_TRACKS_FAILED.json")["error"])
                sleep(10)
            p=read(run/"tracking"/sid/"complete.json")
            report.append(run_case(run,sid,"R",Path(p["track"]),p,atlas,lut))
            save(run/"status.json",dict(phase="mapping",mapped_cases=len(report),gpus=0))
        assert len(report)==10 and sum(x["tracked"] for x in report)==60000
        out=run/"summary.json"
        save(out,dict(complete=True,records=report))
        save(run/"ALL_PILOT_COMPLETE.json",dict(complete=True,summary_sha256=digest(out)))
        save(run/"status.json",dict(phase="complete",mapped_cases=len(report),gpus=0))


if __name__=="__main__":
    run = Path(sys.argv[1]).resolve()
    try:
        main(run)
    except Exception:
        save(run/"status.json",dict(phase="failed",error=traceback.format_exc()))
        raise
