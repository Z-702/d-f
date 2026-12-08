"""Build and publish an audited subject intersection of AF and CST features."""
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback

import nibabel as nib
import numpy as np
from sklearn.model_selection import KFold

import prepare_af as af


RESULTS = af.BASE.parent
OLD_AF = RESULTS / "chcp200_af_language_evidence_20261118"
OLD_CST_OPS = RESULTS.parent / "operations/chcp200_expand_20261109"
sys.path.insert(0, str(OLD_CST_OPS / "code"))
import expand_cohort as cst

TARGET = 200
FS_RETRY = {"3076", "3112", "3243"}


def read(path):
    return json.loads(path.read_text())


def link(path, target):
    if path.is_symlink():
        assert path.resolve() == target.resolve()
    else:
        assert not path.exists()
        path.symlink_to(target.resolve(), target_is_directory=target.is_dir())


def direct_check_existing(sid, old):
    folder = OLD_AF / "subjects" / sid
    feat = folder / "features.npz"
    assert old["features_sha256"] == af.digest(feat)
    for path, size, time_ns in old["inputs"]:
        stat = Path(path).stat()
        assert stat.st_size == size and stat.st_mtime_ns == time_ns
    tck = folder / "tracts/AF_left.tck"
    assert read(folder / "tracking_complete.json")["sha256"] == af.digest(tck)
    with np.load(feat) as z:
        xyz, ids, ends, label = (z[key] for key in ("xyz", "source_streamline", "endpoint_index", "label"))
        assert z["condition_signal"].shape == (len(label), 2, af.FRAMES)
        assert np.isfinite(z["condition_signal"]).all()
        assert np.isfinite(xyz).all() and np.bincount(label, minlength=2).tolist() == [64, 64]
    wanted = set(ids.tolist())
    fibers = {}
    for i, curve in enumerate(nib.streamlines.load(str(tck), lazy_load=True).streamlines):
        if i in wanted:
            fibers[i] = af.resample(curve)
    native = np.stack([fibers[i][::1 if end == 0 else -1] for i, end in zip(ids, ends)])
    mni = af.RAW / sid / "MNINonLinear"
    error = af.validate_direct_warp(sid, native[:, [0, 12, 24]].reshape(-1, 3),
        xyz[:, [0, 12, 24]].reshape(-1, 3), mni / "xfms/acpc_dc2standard.nii.gz", mni)
    return dict(old, input_path=str(feat), direct_roundtrip_points=len(label) * 3,
                fsl_direct_roundtrip_max_error_mm=error, reused_features=True)


def cst_verify(run, sid, old_cst_subjects):
    cst.OPS = run
    previous = OLD_CST_OPS / "verified" / (sid + ".json")
    marker = run / "verified" / (sid + ".json")
    if sid in old_cst_subjects and previous.is_file() and not marker.exists():
        shutil.copyfile(previous, marker)
    return cst.verify(sid, 288)


def process_subject(run_value, sid, old, old_cst_subjects, binding):
    run = Path(run_value)
    if old and old["usable"]:
        af_record = direct_check_existing(sid, old)
        return dict(subject=sid, usable=True, af=af_record, cst=cst_verify(run,sid,old_cst_subjects))

    if sid not in old_cst_subjects:
        pipeline = cst.pipeline()
        if sid in FS_RETRY:
            # The FreeSurfer label algorithm and inputs are unchanged.
            original_run = pipeline.run

            def serial_aparc(cmd, log, extra_env=None):
                extra = dict(extra_env or {})
                if Path(cmd[0]).name == "mri_aparc2aseg":
                    extra["OMP_NUM_THREADS"] = "1"
                return original_run(cmd, log, extra)

            pipeline.run = serial_aparc
        prep = pipeline.process(sid)
        if not prep["success"]:
            return dict(subject=sid, usable=False, reason="CST_preprocessing_failed", details=prep)
    cst_record = cst_verify(run, sid, old_cst_subjects)
    folder = run / "subjects" / sid
    folder.mkdir(parents=True, exist_ok=True)
    if old:
        prev_tck = OLD_AF / "subjects" / sid / "tracts/AF_left.tck"
        if prev_tck.exists():
            (folder / "tracts").mkdir(exist_ok=True)
            link(folder / "tracts/AF_left.tck", prev_tck)
            previous = read(prev_tck.parent.parent / "tracking_complete.json")
            assert af.digest(prev_tck) == previous["sha256"]
            af.save(folder / "tracking_complete.json", previous)
    af_record = af.subject(run_value, sid, binding)
    if not af_record["usable"]:
        return af_record
    if not all(af_record["selected_endpoint_counts"]):
        return dict(subject=sid, usable=False, reason="AF_class_missing", details=af_record)
    af_record.update(input_path=str(folder / "features.npz"), reused_features=False)
    return dict(subject=sid, usable=True, af=af_record, cst=cst_record)


def candidates(old_subjects, old_af):
    first = [s for s in old_subjects if old_af[s]["usable"]]
    repair = [s for s in old_subjects if not old_af[s]["usable"] and not af.language_input(s)[-1]]
    assert len(first) == 187
    auditor = cst.DOWNLOADS / "cohort_qc"
    additional = []
    for p in sorted(af.RAW.iterdir()):
        sid = p.name
        if not sid.isdigit() or sid in old_subjects or af.language_input(sid)[-1]:
            continue
        qc = auditor / (sid + ".json")
        if qc.is_file():
            d = read(qc)
            if not all(d["passed"].get(k) for k in ["T1w","dMRI","Space","Motor_AP","Motor_EV"]):
                continue
            if d.get("current_motor_pipeline_issues"):
                continue
        else:
            folder = p / "MNINonLinear/Results/tfMRI_Motor_AP"
            files = [p/"T1w/Diffusion/data.nii.gz",p/"T1w/Diffusion/bvecs",p/"T1w/Diffusion/bvals",
                     p/"T1w"/sid/"surf/lh.white",folder/"tfMRI_Motor_AP.nii.gz",folder/"Movement_Regressors.txt"]
            if not all(f.is_file() and f.stat().st_size for f in files):
                continue
        additional.append(sid)
    additional.sort(key=lambda sid:(sid in FS_RETRY,sid))
    return first,repair,additional


def publish(run, accepted, records, old_subjects, old_af):
    assert len(accepted) == len(set(accepted)) == TARGET
    ids = sorted(accepted)
    cst_dir = run / "cst/h5"
    af_dir = run / "af/subjects"
    cst_dir.mkdir(parents=True, exist_ok=True)
    af_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for sid in ids:
        row = records[sid]
        h5 = Path(row["cst"]["signature"]["path"])
        af_path = Path(row["af"]["input_path"])
        cst_out = cst_dir / (sid + "_gm_cst_mni_fmri_ap.h5")
        af_out = af_dir / sid
        assert h5.is_file() and af_path.is_file()
        assert af.digest(af_path) == row["af"]["features_sha256"]
        link(cst_out, h5)
        link(af_out, af_path.parent)
        assert (af_out / "features.npz").resolve() == af_path.resolve()
        manifest[sid] = dict(cst=str(cst_out), af=str(af_out/"features.npz"),
            cst_rows=row["cst"]["rows"], cst_sha256=row["cst"]["sha256"],
            af_rows=sum(row["af"]["selected_endpoint_counts"]), af_sha256=row["af"]["features_sha256"],
            af_direct_roundtrip_max_error_mm=row["af"]["fsl_direct_roundtrip_max_error_mm"])
    folds = []
    for n, (tr, te) in enumerate(KFold(5,shuffle=True,random_state=42).split(ids), 1):
        folds.append(dict(fold=n, train_subjects=[ids[i] for i in tr], test_subjects=[ids[i] for i in te]))
    assert Counter(s for f in folds for s in f["test_subjects"]) == Counter(ids)
    for fold in folds:
        assert len(fold["train_subjects"])==160 and len(fold["test_subjects"])==40
        assert not set(fold["train_subjects"]) & set(fold["test_subjects"])
    af.save(run/"joint_manifest.json", dict(complete=True, subjects=manifest))
    af.save(run/"folds.json", folds)
    (run/"subjects200.tmp").write_text("\n".join(ids)+"\n")
    (run/"subjects200.tmp").replace(run/"subjects200.txt")
    proof = dict(complete=True, subjects=TARGET, new_subjects=[s for s in ids if s not in old_subjects],
        recovered_previous_AF=[s for s in ids if s in old_af and not old_af[s]["usable"]],
        manifest_sha256=af.digest(run/"joint_manifest.json"), folds_sha256=af.digest(run/"folds.json"),
        af_rows=sum(row["af_rows"] for row in manifest.values()), gpus=0, finished=str(datetime.now()))
    af.save(run/"ALL_200_JOINT_VERIFIED.json", proof)
    return proof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    for name in ("verified","audit"):
        (run/name).mkdir(exist_ok=True)
    lock = (run/"controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cst_lock = (af.BASE/"pipeline.lock").open("a")
    fcntl.flock(cst_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (run/"ALL_200_JOINT_VERIFIED.json").exists():
        print("Already complete.",flush=True)
        return
    old_cst = (cst.HUB/"subjects200.txt").read_text().split()
    old_af = read(OLD_AF/"input_manifest.json")["subjects"]
    assert len(old_cst)==len(set(old_cst))==200 and set(old_cst)==set(old_af)
    atlas_hash = af.digest(run/"allParcels_language_SN220.nii")
    assert atlas_hash == "81541a717c47f38b44c79825ab9620be1569333692c9ec34b63d41855eecd055"
    binding = hashlib.sha256((af.digest(Path(af.__file__)) + atlas_hash).encode()).hexdigest()
    first, repair, additional = candidates(old_cst, old_af)
    if args.preflight:
        for sid in ("3001", "3011"):
            rec = process_subject(str(run), sid, old_af[sid], set(old_cst), binding)
            assert rec["usable"],rec
            af.save(run/"audit"/(sid+".json"),rec)
            print(sid, rec["af"]["fsl_direct_roundtrip_max_error_mm"], flush=True)
        af.save(run/"preflight.json",dict(passed=True,passed_subjects=["3001","3011"],
            previous_AF_candidates=len(first),roundtrip_recheck_candidates=repair,new_candidates=additional))
        return
    assert read(run/"preflight.json")["passed"]
    queue = first+repair+additional
    recs = {}
    accepted = []
    af.save(run/"candidate_plan.json", dict(previous_joint=first, fsl_recheck=repair,
        new_subjects=additional, target=TARGET, reference="FSL independent direct roundtrip <=0.001 mm",
        AF="same left AF atlas, Language AP and feature processing as the 187-person experiment",
        CST="unmodified adaptive Motor AP pipeline with single-thread retry for mri_aparc2aseg only"))
    for batch in (first+repair, additional):
        # For new CST work, stop queuing as soon as enough candidates have passed.
        chunk_size = 40 if batch is not additional else 2
        for start in range(0,len(batch),chunk_size):
            if len(accepted) == TARGET:
                break
            with ProcessPoolExecutor(max_workers=2) as pool:
                futures={}
                for sid in batch[start:start+chunk_size]:
                    out=run/"audit"/(sid+".json")
                    if out.exists() and read(out)["usable"]:
                        recs[sid]=read(out)
                    else:
                        futures[pool.submit(process_subject,str(run),sid,old_af.get(sid),set(old_cst),binding)]=sid
                for f in as_completed(futures):
                    sid=futures[f]
                    try:
                        recs[sid]=f.result()
                    except Exception:
                        recs[sid]=dict(subject=sid,usable=False,reason="pipeline_exception",error=traceback.format_exc())
                    af.save(run/"audit"/(sid+".json"),recs[sid])
                    print(datetime.now(),sid,recs[sid]["usable"],recs[sid].get("reason","both_verified"),flush=True)
            accepted=[s for s in queue if s in recs and recs[s]["usable"]][:TARGET]
            af.save(run/"status.json",dict(phase="validating",attempted=len(recs),usable=len(accepted),
                failures=Counter(r["reason"] for r in recs.values() if not r["usable"]),gpus=0,pid=os.getpid()))
    if len(accepted)==TARGET:
        state=publish(run,accepted,recs,old_cst,old_af)
        state.update(phase="complete",usable=TARGET)
    else:
        state=dict(phase="short_of_target", complete=False, usable=len(accepted), missing=TARGET-len(accepted),
            accepted_subjects=accepted, failures=Counter(r["reason"] for r in recs.values() if not r["usable"]),gpus=0)
    af.save(run/"status.json",state)
    print(json.dumps(state,indent=2),flush=True)


if __name__=="__main__":
    main()
