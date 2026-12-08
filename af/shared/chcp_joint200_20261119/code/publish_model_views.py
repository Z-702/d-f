"""Verify the shared cohort and expose model-facing manifests for both tasks."""
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1")

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import time


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check_shared(run):
    marker = read(run / "ALL_200_JOINT_VERIFIED.json")
    assert marker["complete"] and marker["subjects"] == 200
    manifest_path = run / "joint_manifest.json"
    assert marker["manifest_sha256"] == digest(manifest_path)
    manifest = read(manifest_path)["subjects"]
    ids = (run / "subjects200.txt").read_text().split()
    folds_path = run / "folds.json"
    folds = read(folds_path)
    assert marker["folds_sha256"] == digest(folds_path)
    assert len(ids) == len(set(ids)) == len(manifest) == 200 and set(ids) == set(manifest)
    assert [f["fold"] for f in folds] == list(range(1, 6))
    assert Counter(s for f in folds for s in f["test_subjects"]) == Counter(ids)
    for f in folds:
        train, test = set(f["train_subjects"]), set(f["test_subjects"])
        assert len(train) == 160 and len(test) == 40 and train.isdisjoint(test)
        assert train | test == set(ids)
    return ids, folds, manifest


def publish(run):
    ids, folds, manifest = check_shared(run)
    cst_records = []
    af_records = {}
    for sid in ids:
        entry = manifest[sid]
        verified = read(run / "audit" / (sid + ".json"))
        assert verified["subject"] == sid and verified["usable"]
        cst = verified["cst"]
        af = verified["af"]
        h5 = Path(entry["cst"])
        assert h5.resolve() == Path(cst["signature"]["path"]).resolve()
        stat = h5.stat()
        assert stat.st_size == cst["signature"]["size"] and stat.st_mtime_ns == cst["signature"]["mtime_ns"]
        assert cst["sha256"] == entry["cst_sha256"] and cst["timepoints"] == 288
        cst_records.append(cst)
        feature = Path(entry["af"])
        assert feature.resolve() == Path(af["input_path"]).resolve()
        assert digest(feature) == af["features_sha256"] == entry["af_sha256"]
        af_records[sid] = dict(af, feature_path=str(feature))
    for mode in ["cst", "af"]:
        (run / mode / "subjects200.txt").write_text("\n".join(ids) + "\n")
        save(run / mode / "folds.json", folds)
    cst_dir = run / "cst"
    cst_path = cst_dir / "input_manifest200.json"
    save(cst_path, dict(subjects=len(ids), records=cst_records,
                        shared_folds_sha256=digest(run / "folds.json")))
    save(cst_dir / "ALL_200_VERIFIED.json", dict(complete=True, subjects=ids,
         input_manifest_sha256=digest(cst_path)))
    af_dir = run / "af"
    save(af_dir / "input_manifest.json", dict(complete=True, subject_count=len(ids),
         shared_folds_sha256=digest(run / "folds.json"), subjects=af_records,
         condition_order=["math","story"], label_names=["LH_IFG","LH_PostTemp"]))
    save(run/"MODEL_VIEWS_READY.json", dict(complete=True, subjects=len(ids), shared_folds_sha256=digest(run/"folds.json"),
        cst_manifest_sha256=digest(cst_path), af_manifest_sha256=digest(af_dir/"input_manifest.json")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--coordinator-pid", type=int)
    args = p.parse_args()
    run = args.run
    lock = (run/"model_views.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    done = run/"ALL_200_JOINT_VERIFIED.json"
    while args.coordinator_pid and not done.exists():
        cmdline = Path(f"/proc/{args.coordinator_pid}/cmdline")
        if not cmdline.exists() or b"joint_cohort.py" not in cmdline.read_bytes():
            if not done.exists():
                print("Cohort has not reached 200 verified subjects; see status.json.", flush=True)
                return
        time.sleep(20)
    publish(run)
    print("Both model views verified against the same 200 subject IDs and five folds.",flush=True)


if __name__=="__main__":
    main()
