"""Measure expanded native Brainnetome ROI coverage across a fixed CHCP pilot."""
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import traceback

import nibabel as nib
import numpy as np

import pilot_3001 as native
from expand_3001 import GROUPS, PROFILES, FRONTAL, count_pairs, names_from_lut

PILOT = native.BASE.parent / "chcp_af_brainnetome_pilot_20261119"


def exp_view(raw, lut, ann):
    assert raw.ndim == 2 and raw.shape[1] == 2
    lookup = {}
    for id_, name in lut.items():
        if not id_ or not name.endswith("_L") or name not in ann:
            continue
        index = ann[name]["embedded_index"]
        assert ann[name]["lut_id"] == id_
        for key in (1000+id_, 3000+index):
            assert key not in lookup
            lookup[key] = id_
    known = sum(GROUPS.values(), ())
    assert set(known) <= set(lookup.values())
    parcel = np.zeros_like(raw, dtype=np.int16)
    for value, id_ in lookup.items():
        parcel[raw == value] = id_
    groups = {}
    for i, (group, ids) in enumerate(GROUPS.items()):
        other = i >= 2
        groups[group] = dict(endpoints=int(np.isin(parcel,ids).sum()),
            paired_with_frontal_core=int(count_pairs(parcel,FRONTAL,ids).sum()) if other else None,
            parcels={lut[id_]:dict(id=id_, endpoints=int((parcel==id_).sum()),
                paired_with_frontal_core=int(count_pairs(parcel,FRONTAL,(id_,)).sum()) if other else None)
                for id_ in ids})
    profiles = {key:dict(frontal_endpoints=int(np.isin(parcel,front).sum()),
                        other_endpoints=int(np.isin(parcel,back).sum()),
                        paired_streamlines=int(count_pairs(parcel,front,back).sum()))
                for key,(front,back) in PROFILES.items()}
    return dict(tracks=len(raw), groups=groups, profiles=profiles), parcel


def pilot_ids():
    folds = native.read(native.SHARED/"folds.json")
    def key(sid):
        return hashlib.sha256(("native_af_probe_v1_"+sid).encode()).hexdigest()
    selected = [s for f in folds for s in sorted(f["test_subjects"],key=key)[:(3 if f["fold"] in (1,2) else 2)]]
    assert len(selected) == len(set(selected)) == 12 and "3001" not in selected
    return selected


def process(work, item, protocol_sha):
    root=Path(work)
    sid=item["subject"]
    folder=root/"subjects"/sid
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/"complete.json"
    if done.exists():
        rec=native.read(done)
        assert rec["protocol_sha256"] == protocol_sha
        assert rec["endpoint_sha256"] == native.sha(folder/"endpoint_assignments.npz")
        return rec
    native.SID=sid
    track=Path(item["track"])
    assert item["track_sha256"] == native.sha(track)
    source=native.spatial_check(sid)
    subject,ann,official = native.atlas_subject(folder,PILOT/"atlas")
    grid,volume,verified = native.make_volumes(folder,subject,official)
    xyz=np.stack(native.read_endpoints(track),axis=1)
    ijk=np.rint(nib.affines.apply_affine(np.linalg.inv(grid.affine),xyz.reshape(-1,3))).astype(int)
    assert np.all((ijk>=0)&(ijk<np.array(grid.shape)))
    raw=volume[tuple(ijk.T)].reshape(-1,2)
    measures,parcels=exp_view(raw,names_from_lut(PILOT),ann["lh"])
    npz=folder/"endpoint_assignments.npz"
    tmp=folder/"endpoint_assignments.tmp"
    with tmp.open("wb") as f:
        np.savez_compressed(f,source_streamline=np.arange(len(raw)),xyz_native=xyz,
                native_volume_label=raw,brainnetome_parcel_id=parcels)
    tmp.replace(npz)
    result=dict(subject=sid,passed=True,gpus=0,protocol_sha256=protocol_sha,
        endpoint_sha256=native.sha(npz), scanner_RAS=source, volume_qc=verified, **measures)
    native.save(done,result)
    return result


def aggregate(rows):
    result={}
    for key in PROFILES:
        values=[row["profiles"][key] for row in rows]
        m=np.array([[x[k] for k in ("frontal_endpoints","other_endpoints","paired_streamlines")] for x in values])
        result[key]=dict(total_pairs=int(m[:,2].sum()), median_pairs=float(np.median(m[:,2])),
             range_pairs=[int(m[:,2].min()),int(m[:,2].max())],
             subjects_with_pairs=int(sum(m[:,2]>0)), subjects_with_64_pairs=int(sum(m[:,2]>=64)),
             subjects_with_64_endpoints_per_class=int(sum(np.min(m[:,:2],axis=1)>=64)))
    return result


def existing_3001():
    info=native.read(PILOT/"PILOT_COMPLETE.json")
    assert info["complete"] and info["subject"]=="3001"
    with np.load(PILOT/"AF_endpoint_assignment.npz") as d:
        raw=d["brainnetome_native_volume_id"]
    ann=native.read(PILOT/"annotation_audit.json")["lh"]
    measures,parcels=exp_view(raw,names_from_lut(PILOT),ann)
    assert measures["profiles"]["original"]["paired_streamlines"]==info["paired_tracts"]==101
    assert measures["profiles"]["core_frontotemporal"]["paired_streamlines"]==1146
    assert measures["profiles"]["core_plus_pSTS_and_auditory"]["paired_streamlines"]==1375
    return dict(subject="3001",passed=True,**measures)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--preflight",action="store_true")
    args=ap.parse_args()
    root=args.run
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/"controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ids=pilot_ids()
    joint=native.read(native.SHARED/"joint_manifest.json")
    assert joint["complete"] and len(joint["subjects"])==200
    sources=[]
    for sid in ids:
        folder=Path(joint["subjects"][sid]["af"]).resolve().parent
        track=folder/"tracts/AF_left.tck"
        proof=native.read(folder/"tracking_complete.json")
        assert native.sha(track)==proof["sha256"]
        sources.append(dict(subject=sid,track=str(track),track_sha256=proof["sha256"]))
    atlas=native.read(PILOT/"atlas/source_manifest.json")
    for file in ("lh.BN_Atlas.gcs","rh.BN_Atlas.gcs","BN_Atlas_210_LUT.txt"):
        assert native.sha(PILOT/"atlas"/file)==atlas["files"][file]["sha256"]
    pre=existing_3001()
    if args.preflight:
        meta=dict(passed=True,subject_3001=pre["profiles"],pilot_subjects=ids,gpus=0)
        native.save(root/"preflight.json",meta)
        print(json.dumps(meta),flush=True)
        return
    assert native.read(root/"preflight.json")["passed"]
    if (root/"PILOT_COMPLETE.json").exists():
        print("Completed pilot already exists.",flush=True)
        return
    plan=dict(subjects=sources, group_ids={k:list(v) for k,v in GROUPS.items()},
        profile_ids={k:[list(x) for x in v] for k,v in PROFILES.items()},
        atlas_zip_sha256=atlas["zip_sha256"], WM_max_mm=3, cpu_workers=2, gpus=0,
        source_code_sha256={f.name:native.sha(f) for f in [Path(__file__),Path(native.__file__),Path(__file__).with_name("expand_3001.py")]})
    plan_file=root/"protocol.json"
    if plan_file.exists():
        assert native.read(plan_file)==plan
    else:
        native.save(plan_file,plan)
    binding=native.sha(plan_file)
    passed,failed={},{}
    native.save(root/"status.json",dict(phase="running",completed=0,failed=0,total=len(ids),pid=os.getpid(),gpus=0))
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(process,str(root),item,binding):item["subject"] for item in sources}
        for f in as_completed(futures):
            sid=futures[f]
            try:
                passed[sid]=f.result()
                print(datetime.now(),sid,"verified",passed[sid]["profiles"]["core_frontotemporal"],flush=True)
            except Exception:
                failed[sid]=traceback.format_exc()
                print(datetime.now(),sid,"failed",failed[sid],flush=True)
                native.save(root/"errors.json",failed)
            native.save(root/"status.json",dict(phase="running",completed=len(passed),failed=len(failed),
                         total=len(ids),last_subject=sid,pid=os.getpid(),gpus=0))
            if passed:
                native.save(root/"summary.json",dict(finished=False,attempted=len(passed)+len(failed),
                     verified=len(passed),planned_subjects=ids,failed=failed,subject_3001_reference=pre,
                     by_subject=passed,aggregate=aggregate(list(passed.values()))))
    report=dict(finished=True,fully_covered=len(passed)==len(ids),attempted=len(passed)+len(failed),
        verified=len(passed),planned_subjects=ids,failed=failed,subject_3001_reference=pre,
        by_subject=passed,aggregate=aggregate(list(passed.values())) if passed else {})
    native.save(root/"summary.json",report)
    native.save(root/"PILOT_COMPLETE.json",dict(complete=report["fully_covered"],attempted=len(ids),
        verified=len(passed),failed=len(failed),summary_sha256=native.sha(root/"summary.json"),
        finished=str(datetime.now()),gpus=0))
    native.save(root/"status.json",dict(phase="complete" if report["fully_covered"] else "complete_with_failures",
        completed=len(passed),failed=len(failed),total=len(ids),gpus=0))


if __name__=="__main__":
    main()
