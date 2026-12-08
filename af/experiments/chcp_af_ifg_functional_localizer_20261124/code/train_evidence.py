"""Test the original gated Evidence model on independently localized IFG endpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import ifg_localizer as pilot
from ifg_localizer import AF_RUN, ROOT, digest, read, save, status

sys.path.insert(0, str(ROOT / "chcp_af_frontal_language_cst_input200_20261123/code"))
import frontal_language as previous
from frontal_language import bilateral
from prepare_brainnetome import oriented_neighbor_indices

import numpy as np

ARMS = ("zero_bold", "ap_bold_only", "ap_evidence")
WORKERS = 4


def configure(run):
    source = run.parent
    summary = read(source / "summary.json")
    proof = read(source / "ALL_PILOT_COMPLETE.json")
    assert summary["complete"] and proof["complete"] and proof["summary_sha256"] == digest(source / "summary.json")
    protocol = read(source / "protocol.json")
    plan = dict(subjects=[s for s in protocol["subjects"] if s not in protocol["missing"] and
                         s not in summary["duplicates"] and s not in summary["excluded_qc"] and
                         s not in summary["excluded_without_both_classes"]],
                folds=protocol["folds"], labels=protocol["pa_label"],
                geometry="full 25 MNI points and twenty neighbors from the whole original subject AF",
                signals="Language AP; on each end Math18 followed by Story18; 2 x 36 total",
                evaluation="each test cortical vertex once after averaging its fiber predictions",
                epochs={"dmri":30, **{name:20 for name in ARMS}}, gpus=0,
                sources={str(p):digest(p) for p in (source / "summary.json", source / "protocol.json",
                         Path(__file__).resolve(), Path(previous.__file__).resolve(),
                         Path(previous.cst.__file__).resolve(), Path(bilateral.__file__).resolve(),
                         AF_RUN / "code/train_brainnetome.py")})
    assert len(plan["subjects"]) == summary["subjects"]
    path = run / "protocol.json"
    if path.exists():
        assert read(path) == plan
    else:
        save(path, plan)
    return plan, digest(path)


def prepare_subject(run, source_run, sid, binding):
    folder = run / "inputs" / sid
    folder.mkdir(parents=True, exist_ok=True)
    path, marker = folder / "features.npz", folder / "complete.json"
    if marker.exists():
        proof = read(marker)
        assert proof["binding"] == binding and digest(path) == proof["sha256"]
        return proof
    source = source_run / "subjects" / sid
    local = read(source / "complete.json")
    assert local["usable"] and local["sha256"] == digest(source / "features.npz")
    with np.load(source / "features.npz", allow_pickle=False) as z:
        tracks, side, vertex, labels, ap_score = (z[k] for k in
                                                  ("tracks", "side", "fiber_vertex", "label", "ap_score"))
    with np.load(AF_RUN / "subjects" / sid / "features.npz", allow_pickle=False) as z:
        curves = z["geometry"]
    positions = curves[tracks][:, [0, -1]]
    positions[side == 1] = positions[side == 1, ::-1]
    keep, bold, _, _, _ = previous.event_signals(sid, positions)
    tracks, side, vertex = tracks[keep], side[keep], vertex[keep]
    used, index = np.unique(vertex, return_inverse=True)
    assert min(np.bincount(labels[used], minlength=2)) > 0
    query, neighbors = oriented_neighbor_indices(curves, tracks, side)
    tmp = folder / "features.tmp.npz"
    np.savez_compressed(tmp, geometry=curves, query=query, neighbors=neighbors, label=labels[used],
                        vertex=index, ap_score=ap_score[used], bold=bold.reshape(-1, 2, 36))
    tmp.replace(path)
    proof = dict(subject=sid, binding=binding, sha256=digest(path), vertices=len(used), fibers=len(tracks))
    save(marker, proof)
    return proof


class Pool:
    def __init__(self, torch, paths):
        arrays = {k: [] for k in ("geometry", "query", "neighbors", "label", "vertex", "ap_score", "bold", "subject")}
        geometry_offset = vertex_offset = 0
        for i, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as z:
                g = z["geometry"]
                xyz = np.concatenate((g, g[:, ::-1])).transpose(0, 2, 1) / 100
                arrays["geometry"].append(np.ascontiguousarray(xyz, dtype=np.float32))
                for k in ("query", "neighbors"):
                    arrays[k].append(z[k] + geometry_offset)
                arrays["vertex"].append(z["vertex"] + vertex_offset)
                for k in ("label", "ap_score", "bold"):
                    arrays[k].append(z[k])
                arrays["subject"].append(np.full(len(z["label"]), i, dtype=np.int32))
                geometry_offset += len(xyz)
                vertex_offset += len(z["label"])
        self.torch = torch
        for k, value in arrays.items():
            setattr(self, k, torch.from_numpy(np.concatenate(value)))
        self.y = self.label[self.vertex.long()].long()
        self.coords = self.geometry[self.query.long()][:, :, [0, -1]].transpose(1, 2).reshape(-1, 6)

    def dMRI(self, rows):
        return self.geometry[self.query[rows].long()], self.geometry[self.neighbors[rows].long()]

    def auxiliary(self, rows, logits, arm):
        coord, z = self.coords[rows], logits[rows]
        if arm == "zero_bold":
            return z, coord, self.torch.zeros_like(self.bold[rows])
        if arm == "ap_bold_only":
            return self.torch.zeros_like(z), self.torch.zeros_like(coord), self.bold[rows]
        return z, coord, self.bold[rows]


def setup_fold(trainer, run, folder, pool, train_rows, rows, seed, binding, short=False):
    torch = trainer.torch
    torch.manual_seed(seed)
    base = trainer.fit(run, folder / "dmri", trainer.original.Neighbor3DLogits(2, k=20), pool.dMRI,
                       pool.y, train_rows, "dmri", 1 if short else 30, seed, binding + "/dmri")
    logits = torch.zeros((len(pool.y), 2))
    logits[rows] = trainer.inference(base, pool.dMRI, rows)
    return base, logits


def train_arm(trainer, run, folder, pool, base, logits, train_rows, arm, seed, binding, short=False):
    trainer.torch.manual_seed(seed)
    model = bilateral.evidence(trainer, base)
    return trainer.fit(run, folder / arm, model, lambda b: pool.auxiliary(b, logits, arm),
                       pool.y, train_rows, arm, 1 if short else 20, seed, binding + "/" + arm)


def preflight(run, binding):
    trainer, torch = bilateral.torch_modules()
    with TemporaryDirectory(prefix="preflight_", dir=run) as directory:
        scratch = Path(directory)
        proof = prepare_subject(scratch, run.parent, "3001", binding)
        pool = Pool(torch, [scratch / "inputs/3001/features.npz"])
        rows = torch.cat([torch.where(pool.y == cls)[0][:32] for cls in (0, 1)])
        assert len(rows) == 64
        base, logits = setup_fold(trainer, scratch, scratch, pool, rows.numpy(), rows, 43, binding, True)
        for name in ARMS:
            model = train_arm(trainer, scratch, scratch, pool, base, logits, rows.numpy(), name, 43, binding, True)
            values = pool.auxiliary(rows, logits, name)
            with torch.no_grad():
                pred = model.forward_cached(*values)
                assert pred.shape == (64, 2) and torch.isfinite(pred).all()
                if name == "ap_evidence":
                    torch.testing.assert_close(pred.log_softmax(1), model(*pool.dMRI(rows), values[1], values[2]),
                                               rtol=1e-4, atol=1e-5)
    save(run / "preflight.json", dict(passed=True, binding=binding, arms=list(ARMS), case=proof))


def prepare(run, plan, binding):
    progress = {}
    ids = plan["subjects"]
    status(run, "preparing", verified=0, total=len(ids))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        queue = {pool.submit(prepare_subject, run, run.parent, sid, binding): sid for sid in ids}
        for item in as_completed(queue):
            sid = queue[item]
            progress[sid] = item.result()
            status(run, "preparing", verified=len(progress), total=len(ids), last_subject=sid)
    proof = {sid:progress[sid] for sid in ids}
    save(run / "inputs_verified.json", dict(complete=True, binding=binding, subjects=proof))
    return proof


def train(run, plan, binding, proof):
    trainer, torch = bilateral.torch_modules()
    ids = plan["subjects"]
    paths = [run / "inputs" / sid / "features.npz" for sid in ids]
    for sid, p in zip(ids, paths):
        assert digest(p) == proof[sid]["sha256"]
    pool = Pool(torch, paths)
    fold_by_id = {sid:f["fold"] for f in plan["folds"] for sid in f["test_subjects"]}
    vertex_folds = np.asarray([fold_by_id[sid] for sid in ids])[pool.subject.numpy()]
    fiber_folds = vertex_folds[pool.vertex.numpy()]
    all_rows = torch.arange(len(pool.y))
    all_models = ("dmri", *ARMS, "ap_contrast")
    summary = dict(complete=False, subjects=len(ids), fibers=len(pool.y), vertices=len(pool.label), folds=[])
    for f in range(1, 6):
        test = torch.from_numpy(np.flatnonzero(fiber_folds == f))
        train_rows = np.flatnonzero(fiber_folds != f)
        folder = run / f"fold_{f}"
        status(run, "training", fold=f, arm="dmri", test_fibers=len(test), train_fibers=len(train_rows))
        base, logits = setup_fold(trainer, run, folder, pool, train_rows, all_rows, 42+f, binding)
        preds = {"dmri": logits[test].softmax(1)[:, 1].numpy()}
        for name in ARMS:
            status(run, "training", fold=f, arm=name)
            model = train_arm(trainer, run, folder, pool, base, logits, train_rows, name, 42+f, binding)
            out = trainer.inference(model.forward_cached, lambda b: pool.auxiliary(b, logits, name), test)
            preds[name] = out.softmax(1)[:, 1].numpy()
        v, j = np.unique(pool.vertex[test].numpy(), return_inverse=True)
        assert np.all(vertex_folds[v] == f) and len(v) == int((vertex_folds == f).sum())
        y, subj = pool.label[v].numpy(), pool.subject[v].numpy()
        scored = {key:pilot.average_groups(val[:, None], j, len(v))[:, 0] - .5 for key, val in preds.items()}
        scored["ap_contrast"] = pool.ap_score[v].numpy()
        metrics = {k:pilot.score(y, s, subj) for k, s in scored.items()}
        np.savez_compressed(folder / "held_out.npz", label=y, vertex=v, subject=subj, **scored)
        summary["folds"].append(dict(fold=f, models=metrics, test_subjects=len(np.unique(subj))))
        save(run / "comparison_summary.json", summary)
    summary.update(complete=True, means={name:{m:float(np.mean([f["models"][name][m] for f in summary["folds"]]))
                          for m in ("balanced_accuracy", "auc")} for name in all_models})
    save(run / "comparison_summary.json", summary)
    save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, completed_folds=5,
                                                summary_sha256=digest(run / "comparison_summary.json")))
    status(run, "complete", completed_folds=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, binding = configure(run)
        if args.preflight:
            preflight(run, binding)
            return
        assert read(run / "preflight.json")["binding"] == binding
        if (run / "ALL_5_FOLDS_COMPLETE.json").exists():
            return
        save(run / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()), gpus=0, binding=binding))
        try:
            proof = prepare(run, plan, binding)
            train(run, plan, binding + "/" + digest(run / "inputs_verified.json"), proof)
        except Exception:
            status(run, "failed", traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
