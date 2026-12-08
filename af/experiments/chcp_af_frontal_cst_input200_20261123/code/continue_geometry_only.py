"""Retire the Broca Motor comparison and complete its shared dMRI backbones."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import traceback

import frontal_cst_input as cst
from frontal_cst_input import bilateral, digest, read, save

import numpy as np

RUN = cst.ROOT / "chcp_af_frontal_cst_input200_20261123"
RECORD = "MOTOR_ATTEMPT_REMOVED.json"


def cleanup_candidates():
    paths = [RUN / "comparison_summary.json"]
    for fold in range(1, 6):
        directory = RUN / cst.GROUP / f"fold_{fold}"
        paths.extend(directory / name for name in ("metrics.json", "held_out_predictions.npz"))
        for arm in ("motor_evidence", "zero_bold"):
            folder = directory / arm
            if folder.exists():
                assert folder.is_dir() and not folder.is_symlink()
                paths.extend(sorted(folder.iterdir()))
    selected = []
    for path in paths:
        if path.exists() or path.is_symlink():
            assert not path.is_symlink() and path.is_file()
            assert RUN in path.resolve().parents
            selected.append(path)
    return selected


def clean(previous_launch, binding):
    marker = RUN / RECORD
    if marker.is_file():
        current = read(marker)
        assert current["protocol_sha256"] == binding
    else:
        current = dict(state="planned", protocol_sha256=binding, original_launch=previous_launch,
                       requested_scope="Broca Motor AP and its matched 288-frame zero-BOLD comparison",
                       artifacts=[dict(path=str(p.relative_to(RUN)), bytes=p.stat().st_size, sha256=digest(p))
                                  for p in cleanup_candidates()])
        save(marker, current)
    for item in current["artifacts"]:
        path = RUN / item["path"]
        if path.exists():
            assert path in cleanup_candidates() and digest(path) == item["sha256"]
            path.unlink()
    assert not cleanup_candidates()
    current.update(state="complete", completed=str(datetime.now()),
                   deleted_files=len(current["artifacts"]),
                   deleted_bytes=sum(p["bytes"] for p in current["artifacts"]))
    save(marker, current)


class GeometryPool(cst.Pool):
    def __init__(self, torch, subjects):
        geometry, neighbors, labels, owners = [], [], [], []
        offset = 0
        for subject, sid in enumerate(subjects):
            with np.load(RUN / "inputs" / sid / "features.npz", allow_pickle=False) as data:
                xyz = np.ascontiguousarray(data["geometry"].transpose(0, 2, 1) / 100, dtype=np.float32)
                geometry.append(xyz)
                neighbors.append(data["neighbors"] + offset)
                labels.append(data["labels"])
                owners.append(np.full(len(xyz), subject, dtype=np.int32))
                offset += len(xyz)
        self.geometry = torch.from_numpy(np.concatenate(geometry))
        self.neighbors = torch.from_numpy(np.concatenate(neighbors))
        self.labels = torch.from_numpy(np.concatenate(labels))
        self.subject = np.concatenate(owners)


def geometry_only(config, binding, proof):
    trainer, torch = bilateral.torch_modules()
    subjects = config["subjects"]
    for sid in subjects:
        assert digest(RUN / "inputs" / sid / "features.npz") == proof["records"][sid]["sha256"]
    pool = GeometryPool(torch, subjects)
    assert torch.bincount(pool.labels, minlength=2).tolist() == proof["counts"]
    completed = []
    for fold in config["folds"]:
        f = fold["fold"]
        folder = RUN / cst.GROUP / f"fold_{f}" / "dmri"
        train_subjects = [subjects.index(sid) for sid in fold["train_subjects"]]
        rows = np.flatnonzero(np.isin(pool.subject, train_subjects))
        assert len(set(pool.subject[rows])) == 160
        bilateral.status(RUN, "geometry_only", fold=f, stage="dmri", training_rows=len(rows))
        torch.manual_seed(42 + f)
        trainer.fit(RUN, folder, trainer.original.Neighbor3DLogits(2, k=20),
                    lambda b: pool.dMRI(b, False), pool.labels, rows, "dmri", 30, 42 + f, binding)
        completed.append(dict(fold=f, weights_sha256=read(folder / "complete.json")["weights_sha256"]))
    save(RUN / "ALL_5_GEOMETRY_COMPLETE.json", dict(complete=True, folds=completed))
    bilateral.status(RUN, "complete", task="geometry_only", completed_folds=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    config, binding, _, _ = cst.configure(RUN)
    manifest = RUN / "inputs_verified.json"
    proof = read(manifest)
    assert proof["complete"] and proof["binding"] == binding
    train_binding = binding + "/" + digest(manifest) + "/" + cst.GROUP + "/dmri"
    if args.audit:
        for path in cleanup_candidates():
            print(path.relative_to(RUN), path.stat().st_size)
        for fold in config["folds"]:
            folder = RUN / cst.GROUP / f"fold_{fold['fold']}" / "dmri"
            p = folder / "complete.json"
            if p.exists():
                details = read(p)
                assert details["binding"] == train_binding and digest(folder / "weights.pt") == details["weights_sha256"]
                print("preserve", p.relative_to(RUN))
        return
    with (RUN / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read(RUN / "launch.json")
        save(RUN / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()), gpus=0,
                                      role="geometry_only", protocol_sha256=binding,
                                      original_launch=prior.get("original_launch", prior)))
        try:
            clean(prior.get("original_launch", prior), binding)
            geometry_only(config, train_binding, proof)
        except Exception:
            bilateral.status(RUN, "failed", task="geometry_only", traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
