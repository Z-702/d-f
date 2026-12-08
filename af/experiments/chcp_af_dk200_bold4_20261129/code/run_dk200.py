"""Create bilateral DK AF labels, then run a four-class BOLD-only benchmark."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1")

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
from pathlib import Path
import subprocess
import sys
import traceback

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path("/data01/zixi/ISBI/result")
PILOT = ROOT / "chcp_af_anatomical_roi_pilot5_20261129"
VOLUME = ROOT / "chcp_af_broca_volume200_20261126"
sys.path.insert(0, str(PILOT/"code"))
from map_rois import RAW, TRACKS, FRONTAL, TEMPORAL, BROCA_DK, CLASSES, surf, annot, label
from track_right import ORIGINAL, TRACK, MR, digest, read, save

WORKERS = 4
HEMIS = ("L", "R")
SCHEDULE = 20


def status(run, phase, **fields):
    message = dict(phase=phase,pid=os.getpid(),gpus=0,updated=str(datetime.now()),**fields)
    save(run/"status.json",message)
    print(message,flush=True)


def configure(run):
    base = read(VOLUME/"protocol.json")
    structural = {x["subject"]:x for x in read(TRACKS)["items"]}
    previous = read(PILOT/"RIGHT_TRACKS_COMPLETE.json")
    reused = {x["subject"]:x for x in previous["subjects"]}
    ids, folds = base["subjects"], base["folds"]
    assert len(ids)==len(set(ids))==200 and set(ids)==set(structural)
    assert sorted(s for f in folds for s in f["test_subjects"])==sorted(ids)
    for f in folds:
        t,v = set(f["train_subjects"]),set(f["test_subjects"])
        assert len(t)==160 and len(v)==40 and not t&v and t|v==set(ids)
    for sid in ids:
        work = ORIGINAL/sid
        paths = [work/"msmt_fod/peaks.nii.gz",work/"tractseg/TOM/AF_right.nii.gz",
                 work/"tractseg/endings_segmentations/AF_right_b.nii.gz",
                 work/"tractseg/endings_segmentations/AF_right_e.nii.gz",
                 work/"tractseg/bundle_segmentations/AF_right.nii.gz",Path(structural[sid]["track"])]
        t1 = RAW/sid/"T1w"
        for h in HEMIS:
            hemi = h.lower()+"h"
            paths.extend([t1/"Native"/f"{sid}.{h}.white.native.surf.gii",t1/sid/"label"/f"{hemi}.aparc.annot",
                          t1/sid/"label"/f"{hemi}.cortex.label",t1/sid/"surf"/f"{hemi}.white"])
        paths.append(t1/sid/"mri/orig.mgz")
        missing = [str(p) for p in paths if not p.is_file() or not p.stat().st_size]
        if missing:
            raise FileNotFoundError(missing)
    files = (Path(__file__),Path(__file__).with_name("dk_bold.py"),TRACKS,VOLUME/"protocol.json",
             PILOT/"protocol.json",PILOT/"RIGHT_TRACKS_COMPLETE.json",PILOT/"code/map_rois.py")
    plan = dict(subjects=ids,folds=folds,classes=list(CLASSES),hemispheres=list(HEMIS),
        atlas="participant-specific Desikan–Killiany aparc, 3 mm native white-surface match",
        posterior="DK superior temporal vertices posterior to fifth percentile RAS-Y on ipsilateral transverse temporal parcel",
        labels="only structural inputs; same frontal/temporal compartments and label codes as the bilateral five-person pilot",
        tracking="reuse all verified left AF and five verified right AF; track remaining right AF with existing MSMT-CSD/TractSeg",
        bold="Language AP, ordered frontal and temporal traces, each Story18 followed by Math18;"
             " matched within 4 mm to valid ipsilateral CIFTI cortical vertex",
        classifier="four-class BOLD-only, shared 1D-CNN with 256 features per end, ordered concatenation",
        training="separate left and right results on locked subject fivefold, class-weighted CE, fixed final epoch",
        workers=WORKERS,epochs=SCHEDULE,gpus=0,source_hashes={str(p):digest(p) for p in files})
    p = run/"protocol.json"
    if p.exists():
        assert read(p)==plan
    else:
        save(p,plan)
    return plan, structural, reused, digest(p)


def right_track(run, sid, reused):
    if reused:
        f = Path(reused["track"])
        assert digest(f)==reused["sha256"]
        return reused
    folder = run/"tracking"/sid
    folder.mkdir(parents=True,exist_ok=True)
    mark, track = folder/"complete.json", folder/"tracts/AF_right.tck"
    if mark.exists():
        stamp = read(mark)
        assert digest(track)==stamp["sha256"]
        return stamp
    original = ORIGINAL/sid
    peaks = original/"msmt_fod/peaks.nii.gz"
    for name in ("TOM","endings_segmentations","bundle_segmentations"):
        dest = folder/name
        target = original/"tractseg"/name
        if not dest.exists():
            dest.symlink_to(target,target_is_directory=True)
        assert dest.resolve()==target.resolve()
    seed = 20261118+int(sid)
    env = dict(os.environ,PATH=MR+":"+os.environ["PATH"],MRTRIX_RNG_SEED=str(seed))
    cmd = [str(TRACK),"-i",str(peaks),"-o",str(folder),"--tracking_dir","tracts",
           "--bundles","AF_right","--nr_fibers","6000","--tracking_format","tck","--nr_cpus","2"]
    with (folder/"tracking.log").open("ab",buffering=0) as log:
        subprocess.run(cmd,env=env,cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
    n = int(nib.streamlines.load(str(track),lazy_load=True).header["count"])
    assert 0<n<=6000
    stamp = dict(subject=sid,track=str(track),count=n,sha256=digest(track),seed=seed)
    save(mark,stamp)
    return stamp


def dk_side(run,sid,h,track,stamp,binding):
    folder = run/"anatomy"/sid/h
    folder.mkdir(parents=True,exist_ok=True)
    done, output = folder/"complete.json",folder/"labels.npz"
    if done.exists():
        rec = read(done)
        assert rec["binding"]==binding and digest(output)==rec["sha256"]
        return rec
    t1 = RAW/sid/"T1w"
    fs = t1/sid
    hemi = h.lower()+"h"
    paths = [t1/"Native"/f"{sid}.{h}.white.native.surf.gii", fs/"surf"/(hemi+".white"),
             fs/"mri/orig.mgz",fs/"label"/(hemi+".aparc.annot"),fs/"label"/(hemi+".cortex.label")]
    white, faces = surf(paths[0])
    tk, top = nib.freesurfer.read_geometry(str(paths[1]))
    image = nib.load(paths[2])
    xyz = nib.affines.apply_affine(image.affine@np.linalg.inv(image.header.get_vox2ras_tkr()),tk)
    error = np.linalg.norm(xyz-white,axis=1).max()
    assert error<.01 and np.array_equal(np.sort(top,axis=1),np.sort(faces,axis=1))
    dk,names = annot(paths[3])
    assert len(dk)==len(white)
    cortex = np.zeros(len(dk),bool)
    cortex[nib.freesurfer.read_label(str(paths[4]))] = True
    def parcels(names_to_use):
        return cortex & np.isin(dk,[names.index(p) for p in names_to_use])
    front, back = parcels(FRONTAL), parcels(TEMPORAL)
    cutoff = float(np.quantile(white[parcels(("transversetemporal",)),1],.05))
    pstg = parcels(("superiortemporal",)) & (white[:,1]<=cutoff)
    broca = parcels(BROCA_DK)
    sha = stamp["track_sha256" if h=="L" else "sha256"]
    assert digest(track)==sha
    lines = nib.streamlines.load(str(track),lazy_load=True)
    endpoints = np.asarray([[line[0],line[-1]] for line in lines.streamlines])
    assert endpoints.shape==(stamp["count"],2,3) and np.isfinite(endpoints).all()
    vertices = np.flatnonzero(cortex)
    distance,i = cKDTree(white[vertices]).query(endpoints)
    v = vertices[i]
    first = front[v[:,0]] & back[v[:,1]]
    second = front[v[:,1]] & back[v[:,0]]
    assert not (first&second).any()
    valid = (distance<=3).all(1)
    orient = second.astype(np.int8)
    row = np.arange(len(v))
    y = label(broca[v[row,orient]],pstg[v[row,1-orient]],valid,first|second)
    tmp = output.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,source_streamline=row,endpoint_xyz=endpoints,endpoint_distance_mm=distance,
        vertex=v,frontal_side=np.where(first|second,orient,-1),label=y)
    tmp.replace(output)
    rec = dict(subject=sid,side=h,binding=binding,track=str(track),track_sha256=sha,tracked=len(y),
        counts=np.bincount(y[y>=0],minlength=4).tolist(),distance_failure=int((y==-1).sum()),
        other_compartment=int((y==-2).sum()),fs_error_mm=float(error),pstg_cutoff_mm=cutoff,
        anatomical_source_sha256={str(p):digest(p) for p in paths},sha256=digest(output))
    assert sum(rec["counts"])+rec["distance_failure"]+rec["other_compartment"]==len(y)
    save(done,rec)
    return rec


def anatomy_case(run,sid,left,reused,binding):
    right = right_track(run,sid,reused)
    return {"L":dk_side(run,sid,"L",Path(left["track"]),left,binding),
            "R":dk_side(run,sid,"R",Path(right["track"]),right,binding)}


def anatomy(run,plan,structural,reused,binding):
    marker = run/"ANATOMY_200_COMPLETE.json"
    if marker.exists():
        x = read(marker)
        assert x["binding"]==binding and x["complete"] and set(x["records"])==set(plan["subjects"])
        for sid,sides in x["records"].items():
            assert set(sides)==set(HEMIS)
            for h,r in sides.items():
                assert digest(run/"anatomy"/sid/h/"labels.npz")==r["sha256"]
        return x
    status(run,"anatomy_preflight")
    case = anatomy_case(run,"3001",structural["3001"],reused["3001"],binding)
    for h in HEMIS:
        with np.load(PILOT/"subjects"/"3001"/h/"endpoint_assignments.npz") as old, np.load(
                  run/"anatomy"/"3001"/h/"labels.npz") as new:
            np.testing.assert_array_equal(old["DK"],new["label"])
            np.testing.assert_array_equal(old["endpoint_xyz"],new["endpoint_xyz"])
    save(run/"anatomy_preflight.json",dict(passed=True,subject="3001",records=case))
    records={"3001":case}
    status(run,"anatomy",completed_subjects=1,total=200)
    with ProcessPoolExecutor(max_workers=WORKERS) as workers:
        jobs = {workers.submit(anatomy_case,run,s,structural[s],reused.get(s),binding):s
                for s in plan["subjects"] if s!="3001"}
        for job in as_completed(jobs):
            sid = jobs[job]
            records[sid] = job.result()
            status(run,"anatomy",completed_subjects=len(records),total=200,last_subject=sid)
    x = dict(complete=True,binding=binding,records=records,subjects=len(records),
             counts={h:np.sum([x[h]["counts"] for x in records.values()],axis=0).tolist() for h in HEMIS})
    assert x["subjects"]==200
    save(marker,x)
    return x


def main(run):
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"ALL_5_FOLDS_COMPLETE.json").exists():
            assert read(run/"ALL_5_FOLDS_COMPLETE.json")["summary_sha256"]==digest(run/"comparison_summary.json")
            return
        try:
            status(run,"audit")
            plan,structural,reused,binding = configure(run)
            proof = anatomy(run,plan,structural,reused,binding)
            assert (run/"ANATOMY_200_COMPLETE.json").is_file() and proof["subjects"]==200
            import dk_bold
            dk_bold.run_pipeline(run,plan,proof,binding,status)
            status(run,"complete",subjects=200,folds_per_side=5)
        except Exception:
            status(run,"failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
