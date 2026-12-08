"""Train matched TractCloud dMRI-only posterior ROI variants for left CHCP AF."""

import argparse
import fcntl
import getpass
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import nibabel as nib
import numpy as np

ROOT = Path("/data01/zixi/ISBI/result")
SOURCE = ROOT / "chcp_af_dk200_tractcloud_evidence20plus30_20261129"
LANA = ROOT / "chcp_af_lana_wm3mm200_20261130"
LOCKS = ROOT.parent / "code/.gpu_locks"
sys.path.insert(0, str(SOURCE / "code"))
import run_dk_fusion as fusion

save, read, digest = fusion.save, fusion.read, fusion.digest
VARIANTS = {"pMTG": b"middletemporal", "pSTS": b"bankssts"}
EPOCHS = 20
MIN_FREE_MIB, CAP_MIB = 5120, 2048


def configure(run):
    source_plan = SOURCE / "protocol.json"
    geo_path = SOURCE / "GEOMETRY_L_200_COMPLETE.json"
    dk_path = fusion.UPSTREAM / "BOLD_200_COMPLETE.json"
    volume_path = LANA / "INPUTS_200_VERIFIED.json"
    original, geo, dk, lana = map(read, (source_plan, geo_path, dk_path, volume_path))
    ids = original["subjects"]
    assert all(x["complete"] for x in (geo, dk, lana))
    assert set(ids) == set(geo["subjects"]) == set(dk["records"]) == set(lana["records"])
    assert len(ids) == len(set(ids)) == 200
    assert sorted(s for f in original["folds"] for s in f["test_subjects"]) == sorted(ids)
    plan = {"subjects": ids, "folds": original["folds"], "classes": original["classes"],
            "epochs": EPOCHS, "variants": {k: v.decode() for k, v in VARIANTS.items()},
            "geometry": "unchanged DK left AF, 25 points, 20 same-subject neighbors",
            "labels": "original DK Broca bit; replace pSTG with selected posterior parcel cut by original y threshold",
            "rows": "identical source fibers and participant-wise folds as the original DK study",
            "baseline": "reuse original left pSTG 20 epoch checkpoints and predictions",
            "gpu": {"allowed_physical_indices": [1, 2], "allocator_mib": CAP_MIB, "min_free_mib": MIN_FREE_MIB},
            "source_hashes": {str(x): digest(x) for x in
                              (Path(__file__), source_plan, geo_path, dk_path, volume_path)}}
    protocol = run / "protocol.json"
    if protocol.exists():
        assert read(protocol) == plan
    else:
        save(protocol, plan)
    return plan, geo["subjects"], dk["records"], lana["records"], digest(protocol)


def prepare(run, plan, geo, dk, lana, binding):
    target = run / "inputs.npz"
    marker = run / "INPUTS_200_VERIFIED.json"
    if marker.exists():
        record = read(marker)
        assert record["binding"] == binding and record["sha256"] == digest(target)
        return record
    parts = {"rows": [], "subject": [], "pSTG": [], **{k: [] for k in VARIANTS}}
    for i, sid in enumerate(plan["subjects"]):
        anatomy = fusion.UPSTREAM / "anatomy" / sid / "L/labels.npz"
        bold = fusion.UPSTREAM / "bold" / sid / "L.npz"
        geometry = SOURCE / "geometry" / sid / "L.npz"
        assert digest(anatomy) == dk[sid]["anatomy_sha256"]["L"]
        assert digest(bold) == dk[sid]["sides"]["L"]["sha256"] == geo[sid]["source_bold_sha256"]
        assert digest(geometry) == geo[sid]["sha256"]
        with np.load(bold, allow_pickle=False) as b, np.load(anatomy, allow_pickle=False) as a, \
             np.load(geometry, allow_pickle=False) as g:
            rows = b["rows"]
            old = b["labels"]
            assert np.array_equal(rows, g["rows"]) and np.array_equal(rows, a["source_streamline"][rows])
            assert np.array_equal(old, a["label"][rows]) and np.isin(old, range(4)).all()
            role = a["frontal_side"][rows]
            assert np.isin(role, (0, 1)).all()
            vertices = a["vertex"][rows, 1-role]
            assert len(vertices) == geo[sid]["rows"] and vertices.min() >= 0
        t1 = fusion.RAW / sid / "T1w"
        native_labels, _, names = nib.freesurfer.read_annot(str(t1 / sid / "label/lh.aparc.annot"))
        native_y = nib.load(t1 / "Native" / f"{sid}.L.white.native.surf.gii").agg_data("pointset")[:, 1]
        posterior = native_y[vertices] <= lana[sid]["temporal_y"]
        parcel = native_labels[vertices]
        assert np.array_equal(posterior & (parcel == names.index(b"superiortemporal")), (old & 2) > 0)
        parts["rows"].append(rows)
        parts["subject"].append(np.full(len(rows), i, dtype=np.int32))
        parts["pSTG"].append(old)
        for name, label in VARIANTS.items():
            values = (old & 1) + 2*(posterior & (parcel == names.index(label)))
            parts[name].append(values.astype(np.int8))
        if (i+1) % 25 == 0:
            print("LABELS", i+1, "/ 200", flush=True)
    data = {k: np.concatenate(v) for k, v in parts.items()}
    assert len(data["rows"]) == 1018287
    counts = {}
    for arm in ("pSTG", *VARIANTS):
        counts[arm] = np.bincount(data[arm], minlength=4).tolist()
        for f in plan["folds"]:
            for role in ("train_subjects", "test_subjects"):
                mask = np.isin(data["subject"], [plan["subjects"].index(s) for s in f[role]])
                assert np.bincount(data[arm][mask], minlength=4).min() > 0, (arm, f["fold"], role)
    temp = target.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(target)
    record = {"binding": binding, "sha256": digest(target), "subjects": 200,
              "rows": len(data["rows"]), "counts": counts}
    save(marker, record)
    return record


def baseline(run, plan):
    records = []
    with np.load(run / "inputs.npz", allow_pickle=False) as inputs:
        for f in plan["folds"]:
            n = f["fold"]
            base = SOURCE / "models/L" / f"fold_{n}"
            result = read(base / "metrics.json")
            pred = base / "held_out.npz"
            weights = read(base / "dmri/complete.json")
            assert result["prediction_sha256"] == digest(pred)
            assert len(weights["history"]) == EPOCHS and weights["weights_sha256"] == digest(base / "dmri/weights.pt")
            mask = np.isin(inputs["subject"], [plan["subjects"].index(s) for s in f["test_subjects"]])
            with np.load(pred, allow_pickle=False) as z:
                for saved, ours in (("rows", "rows"), ("subject", "subject"), ("labels", "pSTG")):
                    assert np.array_equal(z[saved], inputs[ours][mask])
            records.append({"fold": n, "rows": result["rows"], "metrics": result["models"]["dmri"],
                            "source": str(base), "prediction_sha256": digest(pred)})
    return records


def train(run, arm, n, physical_gpu, uuid):
    # The imported CPU entry points clear CUDA_VISIBLE_DEVICES during import.
    import train_brainnetome as module
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid)
    torch = module.torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected exactly one CUDA device masked to GPU {physical_gpu}")
    torch.cuda.set_per_process_memory_fraction(CAP_MIB*1024**2/torch.cuda.get_device_properties(0).total_memory, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan, geo, _, _, binding = configure(run)
    binding += f"/{arm}/{n}"
    path = run / "inputs.npz"
    assert digest(path) == read(run / "INPUTS_200_VERIFIED.json")["sha256"]
    p = fusion.Pool(torch, SOURCE, plan["subjects"], "L", geo)
    with np.load(path, allow_pickle=False) as z:
        assert np.array_equal(p.rows.numpy(), z["rows"]) and np.array_equal(p.subject.numpy(), z["subject"])
        y = torch.from_numpy(z[arm].astype(np.int64))
    f = next(f for f in plan["folds"] if f["fold"] == n)
    test = np.isin(p.subject.numpy(), [plan["subjects"].index(s) for s in f["test_subjects"]])
    train_rows, held = [torch.from_numpy(np.flatnonzero(m)) for m in (~test, test)]
    assert len(torch.unique(p.subject[train_rows])) == 160 and len(torch.unique(p.subject[held])) == 40
    folder = run / arm / f"fold_{n}"
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    seed = 42+n
    torch.manual_seed(seed)
    model = module.original.Neighbor3DLogits(4, k=20).to(device)
    geometry = p.geom.to(device)
    def batch(rows):
        return (geometry[p.query[rows].to(device, dtype=torch.int64)],
                geometry[p.near[rows].to(device, dtype=torch.int64)])
    labels = y.to(device)
    frequency = y[train_rows].bincount(minlength=4)
    weights = (len(train_rows)/(2*frequency.float())).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": [x for x in params if x.ndim >= 2], "weight_decay": .001},
                                   {"params": [x for x in params if x.ndim < 2], "weight_decay": 0.}],
                                  lr=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    checkpoint = folder / "epoch_resume.pt"
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["binding"] == binding
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.cuda.set_rng_state(state["rng"])
        history = state["history"]
    for epoch in range(len(history)+1, EPOCHS+1):
        model.train()
        order = train_rows[torch.randperm(len(train_rows), generator=torch.Generator().manual_seed(seed*1000+epoch))]
        loss_sum, correct, finite = torch.zeros(3,device=device)
        for index, rows in enumerate(module.index_batches(order), 1):
            target = labels[rows.to(device)]
            optimizer.zero_grad(set_to_none=True)
            logits = model(*batch(rows))
            loss = torch.nn.functional.cross_entropy(logits, target, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.)
            optimizer.step()
            loss_sum += loss.detach()*len(rows)
            correct += (logits.argmax(1)==target).sum()
            finite += torch.isfinite(loss)
            if index == 1:
                assert torch.isfinite(loss)
                print(f"GPU {physical_gpu} fold {n} epoch {epoch} first batch", flush=True)
        assert int(finite)==index
        scheduler.step()
        history.append({"epoch": epoch, "loss": float(loss_sum)/len(order),
                        "accuracy": float(correct)/len(order), "rows": len(order)})
        module.atomic_pt(checkpoint, {"binding": binding, "model": model.state_dict(),
              "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
              "rng": torch.cuda.get_rng_state(), "history": history})
        save(folder / "training_status.json", {"epoch": epoch, "epochs": EPOCHS, "gpu": physical_gpu,
             "peak_allocated_mib": torch.cuda.max_memory_allocated()/1024**2,
             "peak_reserved_mib": torch.cuda.max_memory_reserved()/1024**2, **history[-1]})
    model.eval()
    with torch.inference_mode():
        prob = torch.cat([model(*batch(i)).softmax(1).cpu() for i in module.index_batches(held)]).numpy()
    assert np.isfinite(prob).all()
    target, subjects = y[held].numpy(), p.subject[held].numpy()
    out = folder / "held_out.npz"
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, labels=target, subject=subjects, rows=p.rows[held].numpy(), dmri=prob)
    tmp.replace(out)
    module.atomic_pt(folder / "weights.pt", {k: v.cpu() for k, v in model.state_dict().items()})
    save(folder / "metrics.json", {"fold": n, "rows": len(held), "binding": binding, "history": history,
         "prediction_sha256": digest(out), "weights_sha256": digest(folder / "weights.pt"),
         "metrics": fusion.metrics(target, prob, subjects), "physical_gpu": physical_gpu})


def inventory():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free",
                                   "--format=csv,noheader,nounits"], text=True)
    values = [tuple(p.strip() for p in row.split(",")) for row in raw.splitlines()]
    return [(int(i), uuid, int(free)) for i, uuid, free in values if int(i) in (1, 2)]


def owned_devices():
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                   "--format=csv,noheader,nounits"], text=True)
    processes = {int(row) for row in subprocess.check_output(
        ["ps", "-u", getpass.getuser(), "-o", "pid="], text=True).split()}
    return {uuid for uuid, pid in (tuple(k.strip() for k in line.split(","))
                                  for line in raw.splitlines() if "," in line)
            if pid.isdigit() and int(pid) in processes}


def publish(run, baselines, inputs, binding):
    models = {"pSTG": baselines}
    for arm in VARIANTS:
        models[arm] = []
        for marker in sorted((run / arm).glob("fold_*/metrics.json")):
            r = read(marker)
            assert r["binding"] == binding+f"/{arm}/{r['fold']}" and len(r["history"]) == EPOCHS
            assert r["prediction_sha256"] == digest(marker.parent / "held_out.npz")
            assert r["weights_sha256"] == digest(marker.parent / "weights.pt")
            models[arm].append(r)
    paired = {}
    for name, folds in models.items():
        numbers = {}
        for metric in fusion.METRICS:
            xs = [v["metrics"][metric] for v in folds]
            numbers[metric] = {"mean": float(np.mean(xs)), "sd": float(np.std(xs, ddof=1)) if len(xs)>1 else None} if xs else None
        paired[name] = {"folds": folds, "mean_sd": numbers, "counts": inputs["counts"][name]}
    complete = all(len(v)==5 for v in models.values())
    path = run / "comparison_summary.json"
    save(path, {"complete": complete, "subjects": inputs["subjects"], "rows": inputs["rows"], "results": paired})
    if complete:
        save(run / "ALL_5_FOLDS_COMPLETE.json", {"complete": True, "summary_sha256": digest(path)})
    return {k:len(v) for k,v in models.items()}


def supervise(run):
    LOCKS.mkdir(exist_ok=True)
    active = {}
    def finish(signum, _):
        for proc, _, _, _ in active.values():
            proc.terminate()
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, finish)
    with (LOCKS / "train200_project.lock").open("a") as project:
        fcntl.flock(project, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(run / "status.json", {"phase": "preparing_labels", "pid": os.getpid()})
        plan, geo, dk, lana, binding = configure(run)
        inputs = prepare(run, plan, geo, dk, lana, binding)
        old = baseline(run, plan)
        pending = [(arm, n) for n in range(1, 6) for arm in VARIANTS
                   if not (run / arm / f"fold_{n}/metrics.json").is_file()]
        failed = []
        while pending or active:
            for idx, (proc, lock, log, job) in list(active.items()):
                rc = proc.poll()
                if rc is not None:
                    lock.close()
                    log.close()
                    del active[idx]
                    if rc != 0:
                        failed.append({"variant":job[0],"fold":job[1],"exit_code":rc})
            for index, uuid, free in inventory():
                if not pending or index in active or free<MIN_FREE_MIB:
                    continue
                lock = (LOCKS / (uuid+".lock")).open("a")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    continue
                booked = {g[1] for g in inventory() if g[0] in active}
                if (next(x[2] for x in inventory() if x[1]==uuid)<MIN_FREE_MIB
                        or len(owned_devices() | booked | {uuid})>2):
                    lock.close()
                    continue
                arm, n = pending.pop(0)
                log = (run / f"{arm}_fold_{n}.log").open("a")
                proc = subprocess.Popen([sys.executable, "-u", __file__, str(run), "--worker",
                                         arm, str(n), str(index), uuid],
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                active[index] = (proc,lock,log,(arm,n))
            folds = publish(run, old, inputs, binding)
            save(run / "status.json", {"pid": os.getpid(), "phase": "training" if active else "waiting_for_GPU",
                "active": {k: {"pid":v[0].pid,"variant":v[3][0],"fold":v[3][1]} for k,v in active.items()},
                "completed_folds": folds, "failures": failed, "pending": pending})
            if pending or active:
                time.sleep(20)
        folds = publish(run, old, inputs, binding)
        save(run / "status.json", {"pid":os.getpid(), "phase":"failed" if failed else "complete",
                                   "completed_folds":folds,"failures":failed})
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    cli.add_argument("--worker", nargs=4)
    args = cli.parse_args()
    if args.worker:
        a,n,g,u = args.worker
        train(args.run, a, int(n), int(g), u)
    else:
        supervise(args.run)
