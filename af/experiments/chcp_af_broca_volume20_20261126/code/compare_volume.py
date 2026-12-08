"""Apply the CST WM3mm volume pipeline to the existing twenty-subject AF endpoint pilot."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

RESULT = Path("/data01/zixi/ISBI/result")
CST = RESULT / "chcp144_msmt_wm3mm_20261103/code"
PILOT = RESULT / "chcp_af_freesurfer_broca_pilot_20261126"
FS = Path("/data01/software/freesurfer")
sys.path[:0] = [str(PILOT/"code"),str(CST)]
from broca_pilot import RAW, TRACKS, cortical_rois, digest, geodesic, read, save
import legacy_endpoint_mapper as mapper
import chcp144_msmt_pipeline as cst

WORKERS = 10
STATUS_CODES = [-2,-1,0,1]
STATUS_NAMES = ["ambiguous", "unlabelled", "non_broca", "broca"]
PARCELS = ["parsopercularis","parstriangularis","parsorbitalis","adjacent_precentral"]


def execute(command, log, subject_dir):
    tool,*args = list(map(str,command))
    # The subject cache is private to this experiment; all raw inputs are read-only links.
    env = dict(os.environ,FREESURFER_HOME=str(FS),SUBJECTS_DIR=str(subject_dir),
               FSFAST_HOME=str(FS/"fsfast"),MNI_DIR=str(FS/"mni"),OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1" if tool=="mri_aparc2aseg" else "4",
               PATH=str(FS/"bin")+":"+os.environ.get("PATH",""))
    with log.open("a") as handle:
        print(tool,*args,file=handle,flush=True)
        subprocess.run([str(FS/"bin"/tool),*args],env=env,check=True,stdout=handle,stderr=subprocess.STDOUT)


def view(run, sid, surface_groups):
    raw=RAW/sid/"T1w"/sid
    subject=run/"freesurfer_subjects"/sid
    label=subject/"label"
    label.mkdir(parents=True,exist_ok=True)
    for f in ("mri","surf"):
        dest=subject/f
        if not dest.exists():
            dest.symlink_to(raw/f,target_is_directory=True)
    tables=[]
    for h in ("lh","rh"):
        original,ctab,names=nib.freesurfer.read_annot(str(raw/"label"/f"{h}.aparc.annot"))
        names=[n.decode() for n in names]
        assert "precentral" in names and "adjacent_precentral" not in names
        new_color=np.array([1,2,3,0,0])
        assert not (ctab[:,:3]==new_color[:3]).all(axis=1).any()
        table=np.vstack((ctab,new_color))
        new_names=[*names,"adjacent_precentral"]
        if h=="lh":
            # Preserve DK labels. Split only the pilot's predeclared section of precentral.
            band=surface_groups==3
            assert band.any() and np.all(original[band]==names.index("precentral"))
            original[band]=len(names)
        path=label/f"{h}.broca_pilot.annot"
        nib.freesurfer.write_annot(str(path),original,table,[n.encode() for n in new_names])
        checked,colors,checked_names=nib.freesurfer.read_annot(str(path))
        assert np.array_equal(checked,original)
        assert checked_names==[n.encode() for n in new_names]
        cortex=label/f"{h}.cortex.label"
        if not cortex.exists():
            cortex.symlink_to(raw/"label"/cortex.name)
        tables.append((new_names,colors))
    names, colors=tables[0]
    assert names==tables[1][0] and np.array_equal(colors,tables[1][1])
    lut=subject/"aparc.broca_pilot.ctab"
    lut.write_text("".join(f"{i} {name} {' '.join(str(v) for v in colors[i,:4])}\n"
                           for i,name in enumerate(names)))
    return subject, lut, {name:names.index(name) for name in PARCELS}


def make_volume(run, folder, sid, groups, reuse_existing=False):
    subject,lut,ids=view(run,sid,groups)
    root=subject.parent
    log=folder/"freesurfer.log"
    cortex,wm,mapped=(folder/name for name in ("broca_cortex.mgz","broca_wm_3mm.mgz",
                                                 "broca_wm_3mm_in_diffusion.nii.gz"))
    ref=RAW/sid/"T1w/Diffusion/nodif_brain_mask.nii.gz"
    args=["mri_surf2volseg","--i",cortex,"--o",wm,"--label-wm","--wmparc-dmax",3,"--threads",4]
    for h,offset in (("lh",3000),("rh",4000)):
        args.extend(["--"+h+"-annot",subject/"label"/f"{h}.broca_pilot.annot",offset,
                     "--"+h+"-cortex-mask",subject/"label"/f"{h}.cortex.label",
                     "--"+h+"-white",subject/"surf"/f"{h}.white",
                     "--"+h+"-pial",subject/"surf"/f"{h}.pial"])
    if reuse_existing:
        assert sid=="3001" and "mri_vol2vol done" in log.read_text()
        assert all(p.is_file() for p in (cortex,wm,mapped,folder/"broca_wm_3mm.nii.gz"))
    else:
        execute(["mri_aparc2aseg","--s",sid,"--annot","broca_pilot","--annot-table",lut,"--o",cortex],log,root)
        execute(args,log,root)
        execute(["mri_convert",wm,folder/"broca_wm_3mm.nii.gz"],log,root)
        execute(["mri_vol2vol","--mov",wm,"--targ",ref,"--regheader","--nearest","--precision","int",
                 "--reg-final",folder/"source_target_bound.register.dat","--o",mapped],log,root)
    before,after,target,reference=[nib.load(p) for p in (cortex,wm,mapped,ref)]
    old,new,data=(np.asanyarray(im.dataobj) for im in (before,after,target))
    assert np.allclose(before.affine,after.affine) and np.array_equal(old.shape,new.shape)
    assert target.shape==reference.shape and np.allclose(target.affine,reference.affine)
    modified=new!=old
    assert not (modified & ~np.isin(old,[2,41,77])).any()
    # FreeSurfer uses 5001/5002 for deep WM outside the parcel extension.
    assert np.all((new[modified]>=3000)&(new[modified]<5000) | np.isin(new[modified],[5001,5002]))
    ijk=np.indices(target.shape).reshape(3,-1).T
    native=np.floor(nib.affines.apply_affine(np.linalg.inv(after.affine)@target.affine,ijk)+.5).astype(int)
    inside=((native>=0)&(native<np.asarray(after.shape))).all(1)
    expected=np.zeros(len(ijk),np.int32)
    expected[inside]=new[tuple(native[inside].T)]
    assert np.array_equal(expected.reshape(target.shape),data)
    white_pial=np.concatenate([nib.freesurfer.read_geometry(str(subject/"surf"/f"{h}.{s}"))[0]
                               for h in ("lh","rh") for s in ("white","pial")])
    wm_ijk=np.argwhere((new>=3000)&(new<5000))
    distances=cKDTree(white_pial).query(nib.affines.apply_affine(after.header.get_vox2ras_tkr(),wm_ijk),
                                       distance_upper_bound=3.001,workers=2)[0]
    assert len(distances)>0 and np.isfinite(distances).all()
    parcels={}
    for name,i in ids.items():
        counts=[int((mat==val).sum()) for mat,val in ((old,1000+i),(new,3000+i),(data,1000+i),(data,3000+i))]
        assert min(counts)>0,(sid,name,i,counts)
        parcels[name]=counts
    return target,data,ids,dict(independent_voxel_mismatches=0,cortical_voxels_changed=0,
                                max_wm_distance_mm=float(distances.max()),parcel_voxels=parcels,
                                unassigned_deep_wm_voxels=int(np.isin(new,[5001,5002]).sum()),
                                diffusion_voxel_mm=list(map(float,target.header.get_zooms())),
                                native_volume_sha256=digest(wm),diffusion_volume_sha256=digest(mapped))


def assess(surface, volume, same_frontal, boundary, surface_buffer):
    cross=np.zeros((4,4),int)
    np.add.at(cross,(surface+2,volume+2),1)
    jointly=(surface>=0)&(volume>=0)
    mismatch=jointly & (surface!=volume)
    agreed=jointly & (surface==volume)
    agree_side=jointly&same_frontal
    uncovered=(surface>=0)&(volume<0)
    vol_only=(surface<0)&(volume>=0)
    scores=dict(confusion=cross.tolist(),jointly_labelled=int(jointly.sum()),jointly_agreed=int(agreed.sum()),
                jointly_disagreed=int(mismatch.sum()),jointly_same_frontal_end=int(agree_side.sum()),
                same_frontal_end_disagreed=int((agree_side&mismatch).sum()),surface_only=int(uncovered.sum()),
                volume_only=int(vol_only.sum()),surface_labelled=int((surface>=0).sum()),volume_labelled=int((volume>=0).sum()),
                majority_boundary_flags={})
    for name, mask in (("agreement",agreed),("class_disagreement",mismatch),("surface_only",uncovered),
                       ("volume_only",vol_only)):
        value=boundary[mask&np.isfinite(boundary)]
        scores["majority_boundary_flags"][name]=dict(n=int(mask.sum()),
              counted_at_most_2mm=int((value<=2).sum()), n_measured=len(value),
              geodesic_mm_p25_p50_p75=np.percentile(value,[25,50,75]).tolist() if len(value) else None,
              within_original_2mm_surface_roi_rule=int((surface_buffer&mask).sum()))
    return scores


def subject_case(run, item, previous, reuse_existing=False):
    sid=item["subject"]
    folder=run/"subjects"/sid
    folder.mkdir(parents=True,exist_ok=True)
    track=Path(item["track"])
    assert digest(track)==item["track_sha256"]==previous["track_sha256"]
    spatial=cst.spatial_check(sid)
    raw=RAW/sid/"T1w"
    fs=raw/sid
    surf=nib.load(raw/"Native"/f"{sid}.L.white.native.surf.gii")
    white,faces=surf.agg_data("pointset"),surf.agg_data("triangle")
    annot=fs/"label/lh.aparc.annot"
    dk,_,names=nib.freesurfer.read_annot(str(annot))
    assert digest(annot)==previous["annotation_sha256"]
    seen=np.zeros(len(white),bool)
    seen[nib.freesurfer.read_label(str(fs/"label/lh.cortex.label"))]=True
    groups,_=cortical_rois(white,faces,dk,[n.decode() for n in names],seen)
    starts,ends=cst.read_endpoints(track)
    endpoints=np.stack((starts,ends),axis=1)
    assert len(endpoints)==previous["tracked"]
    cx=np.flatnonzero(seen)
    distance,idx=cKDTree(white[cx]).query(endpoints)
    vertices=cx[idx]
    surface_end=np.where(distance<=3,groups[vertices],0)
    prior=PILOT/"subjects"/sid/"frontal_assignments.npz"
    assert digest(prior)==previous["assignment_sha256"]
    with np.load(prior,allow_pickle=False) as z:
        p,s,g=z["source_streamline"],z["frontal_side"],z["roi_group"]
        assert np.array_equal(surface_end[p,s],g) and np.array_equal(vertices[p,s],z["frontal_vertex"])
        assert np.allclose(distance[p,s],z["frontal_distance_mm"],atol=1e-5)
        assert np.array_equal(np.flatnonzero((surface_end>0).sum(1)==1),p)
        surface_y=np.full(len(ends),-1,np.int8)
        surface_y[p]=g==1
        surface_side=np.full(len(ends),-1,np.int8)
        surface_side[p]=s
        buffered=np.zeros(len(ends),bool)
        buffered[p]=z["near_roi_boundary"]
    surface_y[(surface_end>0).sum(1)==2]=-2
    image,data,ids,qc=make_volume(run,folder,sid,groups,reuse_existing)
    class_map={key+ids[name]:("broca" if name in PARCELS[:2] else "non_broca")
               for name in PARCELS for key in (1000,3000)}
    mapper.LABEL_VALUES=class_map
    mapper.LABEL_IDS={"non_broca":0,"broca":1}
    labels=mapper.classify_streamlines(starts,ends,image,data)
    assert labels["start_inside"].all() and labels["end_inside"].all()
    vol_y=labels["labels"]
    vol_raw=np.column_stack((labels["start_values"],labels["end_values"]))
    vol_roi=np.zeros_like(vol_raw,np.int8)
    for i,name in enumerate(PARCELS,start=1):
        vol_roi[np.isin(vol_raw,[1000+ids[name],3000+ids[name]])]=i
    num=(vol_roi>0).sum(1)
    vol_side=np.where(num==1,vol_roi.argmax(1),-1)
    one=vol_side>=0
    assert np.array_equal(vol_y[one],(vol_roi[one,vol_side[one]]<=2).astype(int))
    equivalent=vol_y.copy()
    equivalent[(num==2)&(vol_y>=0)]=-2
    # Measure geodesic proximity to a boundary of any candidate ROI on the same cortex.
    edges=np.concatenate([faces[:,a] for a in ([0,1],[0,2],[1,2])])
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    edges=edges[seen[edges].all(1)]
    seed=np.unique(edges[groups[edges[:,0]]!=groups[edges[:,1]]])
    lens=np.linalg.norm(white[edges[:,0]]-white[edges[:,1]],axis=1)
    distance_to_border=geodesic(edges,lens,seed,len(white),np.inf)
    side=np.where(surface_side>=0,surface_side,vol_side)
    geo=np.full(len(starts),np.nan)
    selected=side>=0
    geo[selected]=distance_to_border[vertices[selected,side[selected]]]
    primary=assess(surface_y,vol_y,vol_side==surface_side,geo,buffered)
    fair=assess(surface_y,equivalent,vol_side==surface_side,geo,buffered)
    np.savez_compressed(folder/"mapping_pairs.npz",source_streamline=np.arange(len(ends)),
                        surface_label=surface_y,surface_roi=surface_end,surface_side=surface_side,
                        volume_label=vol_y,volume_single_end_label=equivalent,volume_side=vol_side,
                        volume_roi=vol_roi,volume_endpoint_values=vol_raw,
                        frontal_distance_to_roi_edge_mm=geo.astype(np.float32),
                        frontal_surface_boundary_buffer=buffered)
    pair=dict(subject=sid,tracks=len(ends),legacy_rule=primary,fair_single_end_rule=fair,
              volume_double_same_class=int(((num==2)&(vol_y>=0)).sum()),
              volume_group_frequencies=np.bincount(vol_roi.ravel(),minlength=5)[1:].tolist(),
              volume_qa=qc,scanner_ras=spatial,pairs_sha256=digest(folder/"mapping_pairs.npz"))
    save(folder/"summary.json",pair)
    print(sid,primary["surface_labelled"],primary["volume_labelled"],primary["jointly_disagreed"],flush=True)
    return pair


def aggregate(records, rule):
    cross=np.sum([x[rule]["confusion"] for x in records],axis=0)
    b=cross[2:,2:]
    return dict(confusion=cross.tolist(),surface_non_broca=int(cross[2].sum()),surface_broca=int(cross[3].sum()),
                volume_non_broca=int(cross[:,2].sum()),volume_broca=int(cross[:,3].sum()),
                jointly_labelled=int(b.sum()),jointly_agreed=int(np.trace(b)),
                agreement=float(np.trace(b)/b.sum()),jointly_disagreed=int(b.sum()-np.trace(b)),
                surface_only=int(cross[2:,:2].sum()),volume_only=int(cross[:2,2:].sum()),
                incidence_by_boundary={
                    key:{field:sum(r[rule]["majority_boundary_flags"][key][field] for r in records)
                         for field in ("n","counted_at_most_2mm","n_measured","within_original_2mm_surface_roi_rule")}
                    for key in ("agreement","class_disagreement","surface_only","volume_only")})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--reuse-first-volume",action="store_true")
    args=parser.parse_args()
    run=args.run.resolve()
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"PILOT_COMPLETE.json").exists():
            return
        source=PILOT/"summary.json"
        assert read(PILOT/"PILOT_COMPLETE.json")["summary_sha256"]==digest(source)
        records={r["subject"]:r for r in read(source)["records"]}
        assert len(records)==20 and "3001" in records
        items={r["subject"]:r for r in read(TRACKS/"preparation_protocol.json")["items"]}
        save(run/"protocol.json",dict(subjects=list(records),gpus=0,source_sha256=digest(source),
                                      cst_code={p.name:digest(p) for p in (Path(cst.__file__),Path(mapper.__file__))},
                                      classes=STATUS_NAMES,code_sha256=digest(Path(__file__)),
                                      precentral_band_surface_mm=10,
                                      wm_dmax_mm=3,reuse_first_volume=args.reuse_first_volume,
                                      freesurfer=(FS/"build-stamp.txt").read_text().strip()))
        outputs={"3001":subject_case(run,items["3001"],records["3001"],args.reuse_first_volume)}
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            pending={pool.submit(subject_case,run,items[s],record):s for s,record in records.items() if s!="3001"}
            for job in as_completed(pending):
                output=job.result()
                outputs[output["subject"]]=output
        ordered=[outputs[s] for s in records]
        path=run/"summary.json"
        save(path,dict(complete=True,n=20,tracks=sum(r["tracks"] for r in ordered),labels=STATUS_NAMES,
                       legacy_rule=aggregate(ordered,"legacy_rule"),
                       fair_single_end_rule=aggregate(ordered,"fair_single_end_rule"),records=ordered))
        with (run/"subject_counts.csv").open("w",newline="") as handle:
            w=csv.writer(handle)
            w.writerow(["subject","surface_non_broca","surface_broca","volume_non_broca","volume_broca",
                        "both_labelled","different_class","surface_only","volume_only"])
            for r in ordered:
                q=r["legacy_rule"]
                c=np.asarray(q["confusion"])
                w.writerow([r["subject"],*c.sum(1)[2:],*c.sum(0)[2:],q["jointly_labelled"],
                            q["jointly_disagreed"],q["surface_only"],q["volume_only"]])
        save(run/"PILOT_COMPLETE.json",dict(complete=True,summary_sha256=digest(path)))


if __name__=="__main__":
    main()
