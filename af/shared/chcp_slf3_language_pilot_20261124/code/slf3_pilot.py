"""Screen left SLF III termination in three individual Brainnetome SMG parcels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import traceback

ROOT = Path("/data01/zixi/ISBI/result")
sys.path[:0] = [str(ROOT / "chcp_cc_motor_pilot_20261121/code"),
                str(ROOT / "chcp_af_ifg_functional_localizer_20261124/code")]
import cc_track
import ifg_localizer as func
from ifg_localizer import AF_RUN, SHARED, af, check_shared, cortical_axes, digest, fmri_files, read, read_bold, save, task_design

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

BUNDLE = "SLF_III_left"
PARCELS = ("A40rv_L", "A40rd_L", "A40c_L")
cc_track.BUNDLES = (BUNDLE,)
WORKERS = 4


def status(run, phase, **values):
    payload = dict(phase=phase, pid=os.getpid(), gpus=0, updated=str(datetime.now()), **values)
    save(run / "status.json", payload)
    print(payload, flush=True)


def configure(run):
    ids, folds, _ = check_shared(SHARED)
    source = AF_RUN / "input_manifest.json"
    proof = read(AF_RUN / "ALL_200_BRAINNETOME_VERIFIED.json")
    assert proof["complete"] and proof["manifest_sha256"] == digest(source)
    manifest = read(source)["subjects"]
    assert set(ids) == set(manifest)
    def order(sid):
        return hashlib.sha256(("slf3_smg_pilot_20261124_" + sid).encode()).hexdigest()
    sample = ["3001", *(sid for f in folds for sid in
                        sorted((s for s in f["test_subjects"] if s != "3001"), key=order)[:2])]
    assert len(sample) == len(set(sample)) == 11
    plan = dict(subjects=sample, bundle=BUNDLE, parcels=list(PARCELS),
                tracks_per_subject=cc_track.N_TRACKS, max_white_mm=3.,
                label_policy="one native 3mm Brainnetome SMG endpoint per track",
                ap_analysis="unique 32k cortical endpoint vertices; Story and Math HRF GLM in percent signal change",
                input_source=str(source), input_sha256=digest(source),
                code_sha256={str(p):digest(p) for p in (Path(__file__).resolve(), Path(cc_track.__file__).resolve(),
                                                       Path(func.__file__).resolve())}, gpus=0)
    path = run / "protocol.json"
    if path.exists():
        assert read(path) == plan
    else:
        save(path, plan)
    return plan, digest(path), manifest


def atlas_classes(path, endpoints):
    im = nib.load(path)
    volume = np.asanyarray(im.dataobj)
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(im.affine), endpoints)).astype(int)
    inside = ((ijk >= 0) & (ijk < np.array(im.shape))).all(2)
    vals = np.zeros(inside.shape, dtype=int)
    vals[inside] = volume[tuple(ijk[inside].T)]
    annot = read(Path(path).parent / "annotation_audit.json")["lh"]
    out = np.full(vals.shape, -1, dtype=np.int8)
    ids = {}
    for i, name in enumerate(PARCELS):
        a = annot[name]
        ids[name] = a["lut_id"]
        out[np.isin(vals, (1000 + a["lut_id"], 3000 + a["embedded_index"]))] = i
    return out, ids


def effects(raw, files, tr):
    n = len(raw)
    motion = np.loadtxt(files["motion"], ndmin=2)
    rms = np.loadtxt(files["rms"], ndmin=1)
    clean = rms <= func.MOTION_LIMIT
    assert len(motion) == len(rms) == n and clean.mean() >= func.MIN_CLEAN
    motion = motion-motion[clean].mean(0)
    scale = motion[clean].std(0)
    motion = motion[:,scale > 1e-8]/scale[scale > 1e-8]
    boxes, _, task, derivative, _ = task_design(n,tr,files)
    assert (((boxes[::func.UPSAMPLE] > 0) & clean[:,None]).sum(0) >= 20).all()
    k = np.arange(1, int(np.floor(2*n*tr/128))+1)
    dct = np.cos(np.pi*(np.arange(n)[:,None]+.5)*k/n)
    x = np.column_stack((task, derivative, np.ones(n), np.linspace(-1,1,n), motion, dct))[clean]
    y = 100*(raw[clean]/raw[clean].mean(0)-1)
    beta = np.linalg.lstsq(x,y,rcond=None)[0][:2].T
    assert np.isfinite(beta).all()
    return beta


def case(run, sid, binding, record):
    folder = run / "subjects" / sid
    folder.mkdir(parents=True, exist_ok=True)
    marker, feature = folder / "complete.json", folder / "screen.npz"
    if marker.exists():
        old = read(marker)
        assert old["binding"] == binding and old["features_sha256"] == digest(feature)
        return old
    track = cc_track.track(run, sid)
    tck = folder / "tracts" / (BUNDLE + ".tck")
    curves = nib.streamlines.load(tck, lazy_load=True).streamlines
    ends = np.asarray([[c[0], c[-1]] for c in curves])
    assert ends.shape == (track["bundles"][BUNDLE]["count"],2,3)
    category, ids = atlas_classes(record["native_volume"], ends)
    hit = category >= 0
    row, side = np.nonzero(hit & (hit.sum(1)[:, None] == 1))
    parcels = category[row, side]
    raw_counts = np.bincount(parcels, minlength=3).tolist()
    files = fmri_files(sid, "AP")
    native = af.RAW / sid / "T1w/fsaverage_LR32k"
    xyz = [nib.load(native / f"{sid}.{h}.white.32k_fs_LR.surf.gii").agg_data("pointset") for h in "LR"]
    ci = nib.load(files["bold"])
    lookup, tr = cortical_axes(ci, xyz)
    world, cols = np.concatenate(xyz), np.concatenate(lookup)
    represented = np.flatnonzero(cols >= 0)
    dist, index = cKDTree(world[represented]).query(ends[row])
    vertex = represented[index]
    geometric = (dist <= 3.).all(1) & (vertex[np.arange(len(row)),side] < len(xyz[0]))
    row, side, parcels, vertex, dist = (a[geometric] for a in (row, side, parcels, vertex, dist))
    dual = vertex[np.arange(len(row))[:,None], np.stack((side,1-side),axis=1)]
    sampled, index = np.unique(dual, return_inverse=True)
    index = index.reshape(-1,2)
    bold, finite = read_bold(ci, cols[sampled])
    profile, valid, _ = af.condition_profiles(bold, np.loadtxt(files["motion"],ndmin=2),
                                              [files[k] for k in af.CONDITIONS], tr)
    good = finite & valid
    keep = good[index].all(1)
    row, side, parcels, dual, index, dist = (a[keep] for a in (row,side,parcels,dual,index,dist))
    beta = np.zeros((len(sampled),2))
    beta[good] = effects(bold[:,good],files,tr)
    report = {}
    for i, key in enumerate(PARCELS):
        use = parcels == i
        v = np.unique(index[use,0])
        b = beta[v]
        report[key] = dict(vertices=len(v), story_psc=float(b[:,0].mean()) if len(v) else None,
                           math_psc=float(b[:,1].mean()) if len(v) else None,
                           story_minus_math_psc=float((b[:,0]-b[:,1]).mean()) if len(v) else None)
    mni = af.RAW / sid / "MNINonLinear"
    flat = ends[row].reshape(-1,3)
    mapped, err = flat, None
    if len(flat):
        warp = af.BatchFslWarp(mni/"xfms/acpc_dc2standard.nii.gz", mni/"xfms/standard2acpc_dc.nii.gz")
        mapped = warp.transform(flat)
        ix = np.linspace(0,len(flat)-1,min(len(flat),128),dtype=int)
        err = af.validate_direct_warp(sid,flat[ix],mapped[ix],mni/"xfms/acpc_dc2standard.nii.gz",mni)
    np.savez_compressed(feature, index=row, target_side=side, classes=parcels, vertices=dual,
                        distance=dist, mni=mapped.reshape(-1,2,3), bold=profile[index], task_beta=beta[index])
    value = dict(subject=sid,binding=binding,tracks=len(ends),parcel_ids=ids,anatomic_counts=raw_counts,
                 dual_bold_counts=np.bincount(parcels,minlength=3).tolist(),ambiguous=int((hit.sum(1)==2).sum()),
                 fsl_reference_max_mm=err,psc=report,features_sha256=digest(feature))
    save(marker,value)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args=parser.parse_args()
    run=args.run.resolve()
    run.mkdir(parents=True,exist_ok=True)
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan,binding,manifest=configure(run)
        if (run/"ALL_SCREENING_COMPLETE.json").exists():
            return
        save(run/"launch.json",dict(pid=os.getpid(),started=str(datetime.now()),binding=binding,gpus=0))
        ids=plan["subjects"]
        status(run,"preflight",subject="3001",total=len(ids))
        done={"3001":case(run,"3001",binding,manifest["3001"])}
        save(run/"preflight.json",done["3001"])
        failed={}
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            jobs={pool.submit(case,run,sid,binding,manifest[sid]):sid for sid in ids if sid!="3001"}
            for f in as_completed(jobs):
                sid=jobs[f]
                try: done[sid]=f.result()
                except Exception: failed[sid]=traceback.format_exc()
                status(run,"screening",verified=len(done),failed=len(failed),total=len(ids),last_subject=sid)
        counts=np.array([v["dual_bold_counts"] for v in done.values()])
        means={key:{k:float(np.mean(vals)) if vals else None
                    for k in ("story_psc","math_psc","story_minus_math_psc")
                    for vals in [[d["psc"][key][k] for d in done.values() if d["psc"][key][k] is not None]]}
               for key in PARCELS}
        result=dict(complete=not failed,records=done,errors=failed,parcels=list(PARCELS),totals=counts.sum(0).tolist(),
                    subjects_with_rows=(counts>0).sum(0).tolist(),all3=int((counts>0).all(1).sum()),mean_psc=means)
        save(run/"summary.json",result)
        if not failed:
            save(run/"ALL_SCREENING_COMPLETE.json",dict(complete=True,summary_sha256=digest(run/"summary.json")))
        status(run,"complete" if not failed else "completed_with_errors", verified=len(done), failures=len(failed))


if __name__=="__main__":
    main()
