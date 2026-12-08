"""CPU-only native Brainnetome AF endpoint labeling of CHCP 3001."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

SID = "3001"
BASE = Path("/data01/zixi/ISBI/result/chcp144_msmt_wm3mm_20261103")
SHARED = BASE.parent / "chcp_joint200_20261119"
FS = Path("/data01/software/freesurfer")
sys.path.insert(0, str(BASE / "code"))
from chcp144_msmt_pipeline import spatial_check, read_endpoints, DATA

TARGETS = {1: ("A44d_L", "A45r_L", "A44op_L"), 2: ("A22c_L",)}
TABLE_IDS = {"A44d_L": 29, "A45r_L": 35, "A44op_L": 37, "A22c_L": 75}
NAMES = {"0": "unassigned", "1": "Broca_related", "2": "Wernicke_related"}


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def invoke(command, pilot):
    args = [str(FS / "bin" / command[0]), *map(str, command[1:])]
    env = dict(os.environ, SUBJECTS_DIR=str(pilot / "freesurfer_subjects"),
        SUBJECT=SID, FREESURFER_HOME=str(FS), OMP_NUM_THREADS="1",
        FSLOUTPUTTYPE="NIFTI_GZ")
    with (pilot / "freesurfer.log").open("ab", buffering=0) as f:
        print(datetime.now(), " ".join(args), flush=True)
        f.write(("\n" + " ".join(args) + "\n").encode())
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)


def atlas_subject(pilot, atlas):
    subject = pilot / "freesurfer_subjects" / SID
    raw = DATA / SID / "T1w" / SID
    label = subject / "label"
    label.mkdir(parents=True, exist_ok=True)
    for folder in ("mri","surf"):
        link = subject / folder
        if not link.exists():
            link.symlink_to(raw / folder, target_is_directory=True)
        assert link.resolve() == (raw / folder).resolve()
    for hemi in ("lh","rh"):
        link = label / (hemi + ".cortex.label")
        if not link.exists():
            link.symlink_to(raw / "label" / link.name)
        annotation = label / (hemi + ".BN_Atlas.annot")
        invoke(["mris_ca_label", "-l", link, SID, hemi, "sphere.reg",
                atlas / (hemi+".BN_Atlas.gcs"), annotation], pilot)
    official_lut = atlas / "BN_Atlas_210_LUT.txt"
    official = {}
    for line in official_lut.read_text().splitlines():
        tokens = line.split("#",1)[0].split()
        if tokens and tokens[0].isdigit():
            i, name = int(tokens[0]), tokens[1]
            assert name not in official
            official[name] = (i, [int(x) for x in tokens[2:6]])
    assert {k: official[k][0] for k in TABLE_IDS} == TABLE_IDS
    anns = {}
    for hemi in ("lh","rh"):
        path = label / (hemi + ".BN_Atlas.annot")
        values, colors, names = nib.freesurfer.read_annot(str(path))
        names = [s.decode() for s in names]
        assert len(values) == len(nib.freesurfer.read_geometry(str(subject/"surf"/(hemi+".white")))[0])
        matches = {name:dict(embedded_index=i,lut_id=official[name][0],
                   vertices=int(np.sum(values == i)))
                   for i,name in enumerate(names) if name in official and i < len(colors)
                   and list(colors[i,:3]) == official[name][1][:3]}
        anns[hemi] = matches
    for name in sum(TARGETS.values(),()):
        assert name in anns["lh"] and anns["lh"][name]["vertices"]>0, (name, list(anns["lh"]))
    save(pilot/"annotation_audit.json", anns)
    return subject, anns, official_lut


def make_volumes(pilot, subject, lut):
    paths = [pilot/"BN_Atlas_cortex.mgz", pilot/"BN_Atlas_wmparc_3mm.mgz",
             pilot/"BN_Atlas_wmparc_3mm_in_diffusion.nii.gz"]
    cortex, wm, target = paths
    invoke(["mri_aparc2aseg","--s",SID,"--annot","BN_Atlas","--annot-table",lut,"--o",cortex],pilot)
    args=["mri_surf2volseg","--i",cortex,"--o",wm,"--label-wm","--wmparc-dmax","3","--threads","2"]
    for hemi, offset in [("lh",3000),("rh",4000)]:
        label, surf=subject/"label", subject/"surf"
        args.extend(["--"+hemi+"-annot",label/(hemi+".BN_Atlas.annot"),str(offset),
                     "--"+hemi+"-cortex-mask",label/(hemi+".cortex.label"),
                     "--"+hemi+"-white",surf/(hemi+".white"),
                     "--"+hemi+"-pial",surf/(hemi+".pial")])
    invoke(args,pilot)
    ref=DATA/SID/"T1w/Diffusion/nodif_brain_mask.nii.gz"
    invoke(["mri_vol2vol","--mov",wm,"--targ",ref,"--regheader","--nearest","--precision","int",
            "--reg-final",pilot/"source_target_bound.register.dat","--o",target],pilot)
    c,w,m,t = [nib.load(str(p)) for p in [*paths,ref]]
    old,new,mapped = [np.asanyarray(im.dataobj) for im in (c,w,m)]
    cortical=(old>=1000)&(old<3000)
    assert np.array_equal(old[cortical],new[cortical])
    assert not np.any((new!=old)&~np.isin(old,[2,41,77]))
    assert m.shape==t.shape and np.allclose(m.affine,t.affine)
    ijk=np.indices(m.shape).reshape(3,-1).T
    origin=np.floor(nib.affines.apply_affine(np.linalg.inv(w.affine)@m.affine,ijk)+.5).astype(int)
    inside=((origin>=0)&(origin<np.array(w.shape))).all(1)
    want=np.zeros(len(ijk),np.int32)
    want[inside]=new[tuple(origin[inside].T)]
    assert np.array_equal(want.reshape(m.shape),mapped)
    surface=np.concatenate([nib.freesurfer.read_geometry(str(subject/"surf"/(h+"."+s)))[0]
                            for h in ("lh","rh") for s in ("white","pial")])
    wm_vox=np.argwhere((new>=3000)&(new<5000))
    dist=cKDTree(surface).query(nib.affines.apply_affine(w.header.get_vox2ras_tkr(),wm_vox),workers=2)[0]
    assert 0<len(dist) and dist.max()<=3.001
    return m,mapped,dict(independent_mapping_differences=0,cortical_voxels_unchanged=True,
        newly_labeled_wm_voxels=len(dist),max_wm_surface_distance_mm=float(dist.max()))


def label_af(pilot, mapper_image, raw_volume, ctab):
    masks = np.zeros(mapper_image.shape,np.uint8)
    details = {}
    for category,names in TARGETS.items():
        for name in names:
            record=ctab[name]
            cortical_id=1000+record["lut_id"]
            wm_id=3000+record["embedded_index"]
            selected=np.isin(raw_volume,[cortical_id,wm_id])
            assert np.any(raw_volume==cortical_id) and np.any(raw_volume==wm_id), (name,cortical_id,wm_id)
            assert not np.any(masks[selected])
            masks[selected]=category
            details[name]=dict(record,cortical_volume_id=cortical_id,wm_volume_id=wm_id,
                               cortex_voxels=int(np.sum(raw_volume==cortical_id)),
                               wm_voxels=int(np.sum(raw_volume==wm_id)))
    dest=pilot/"BN_language_wm_3mm_in_diffusion.nii.gz"
    nib.save(nib.Nifti1Image(masks,mapper_image.affine),str(dest))
    manifest=read(SHARED/"joint_manifest.json")["subjects"][SID]
    tck=Path(manifest["af"]).resolve().parent/"tracts/AF_left.tck"
    a,b=read_endpoints(tck)
    xyz=np.stack([a,b],axis=1)
    ijk=np.rint(nib.affines.apply_affine(np.linalg.inv(mapper_image.affine),xyz.reshape(-1,3))).astype(int)
    inside=((ijk>=0)&(ijk<np.array(masks.shape))).all(1)
    assert inside.all()
    labels=masks[tuple(ijk.T)].reshape(-1,2)
    values=raw_volume[tuple(ijk.T)].reshape(-1,2)
    for name,record in details.items():
        record["endpoint_hits"]=int(np.isin(values,[record["cortical_volume_id"],record["wm_volume_id"]]).sum())
    paired=(labels[:,0]>0)&(labels[:,1]>0)&(labels[:,0]!=labels[:,1])
    np.save(pilot/"AF_endpoint_labels.npy",labels,allow_pickle=False)
    np.savez_compressed(pilot/"AF_endpoint_assignment.npz",source_streamline=np.arange(len(labels)),
        xyz_native=xyz,label=labels,brainnetome_native_volume_id=values,paired=paired)
    endpoints=np.bincount(labels.ravel(),minlength=3).tolist()
    assert endpoints[1]>0 and endpoints[2]>0 and paired.any()
    return tck,labels,paired,dict(trajectories=len(labels), endpoint_counts=dict(zip(NAMES.values(),endpoints)),
        paired_tracts=int(paired.sum()),atlas_targets=details)


def vtk(path, curves, source_ids, labels):
    points=np.concatenate(curves)
    with path.open("w") as f:
        f.write("# vtk DataFile Version 3.0\nCHCP 3001 AF Brainnetome native RAS mm\nASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {len(points)} float\n")
        np.savetxt(f,points,fmt="%.5f")
        f.write(f"LINES {len(curves)} {len(points)+len(curves)}\n")
        start=0
        for c in curves:
            f.write(str(len(c))+" "+" ".join(str(j) for j in range(start,start+len(c)))+"\n")
            start+=len(c)
        f.write(f"POINT_DATA {len(points)}\nSCALARS Brainnetome_endpoint_class int 1\nLOOKUP_TABLE default\n")
        tags=np.zeros(len(points),int)
        offsets=np.r_[0,np.cumsum([len(c) for c in curves])]
        tags[offsets[:-1]],tags[offsets[1:]-1]=labels[:,0],labels[:,1]
        np.savetxt(f,tags,fmt="%d")
        f.write(f"CELL_DATA {len(curves)}\n")
        for name,value in [("streamline_id",source_ids),("start_label",labels[:,0]),("end_label",labels[:,1])]:
            f.write(f"SCALARS {name} int 1\nLOOKUP_TABLE default\n")
            np.savetxt(f,value,fmt="%d")


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--run",type=Path,required=True)
    p=arg.parse_args().run
    p.mkdir(parents=True,exist_ok=True)
    lock=(p/"pilot.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (p/"PILOT_COMPLETE.json").exists():
        print("Pilot already complete.",flush=True)
        return
    atlas=p/"atlas"
    spatial=spatial_check(SID)
    subject,annotations,lut=atlas_subject(p,atlas)
    im,vol,warp=make_volumes(p,subject,lut)
    tck,labels,paired,stats=label_af(p,im,vol,annotations["lh"])
    curves=list(nib.streamlines.load(str(tck),lazy_load=True).streamlines)
    assert len(curves)==len(labels)
    output=[]
    for name,keep in [("AF_left_Brainnetome_all.vtk",np.ones(len(curves),bool)),
                      ("AF_left_Broca_Wernicke_pairs.vtk",paired)]:
        ids=np.flatnonzero(keep)
        vtk(p/name,[curves[i] for i in ids],ids,labels[ids])
        output.append(dict(file=name,lines=len(ids),sha256=sha(p/name)))
    summary=dict(complete=True,subject=SID,annotation_source="Brainnetome official FreeSurfer bundle",
        actual_label_definition="Left anatomical candidates in individual FreeSurfer and native diffusion space",
        source_AF_tck=str(tck.resolve()), source_AF_tck_sha256=sha(tck), scanner_RAS=spatial,
        label_classes=NAMES, output_VTK=output, **stats, **warp)
    save(p/"PILOT_COMPLETE.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
