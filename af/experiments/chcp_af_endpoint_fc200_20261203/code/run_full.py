"""Train frozen-backbone Broca and pSTG classifiers with matched connectivity ablations."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback

ROOT = Path("/data01/zixi/ISBI/result")
sys.path[:0] = [str(ROOT / "chcp_af_pstg_fc_pilot10_20261203/code"),
                str(ROOT / "chcp_af_dk_posterior_scan_20261202/code")]
import fc_pilot as pilot
import run_scan as gpu

import numpy as np
from torch import nn
from torch.nn import functional as F

torch = pilot.torch
SOURCE = gpu.SOURCE
fusion = gpu.fusion
save, read, digest = gpu.save, gpu.read, gpu.digest
ARMS = (*pilot.ARMS, "zero_bold")
REGIONS = ("Broca", "pSTG")
EPOCHS, BATCH = 30, 512


def status(run, phase, **fields):
    value = dict(pid=os.getpid(), phase=phase, **fields)
    save(run / "status.json", value)
    print(value, flush=True)


def plan(run):
    src = SOURCE / "protocol.json"
    original = read(src)
    ids = original["subjects"]
    folds = original["folds"]
    assert len(ids) == len(set(ids)) == 200 and len(folds) == 5
    assert sorted(s for f in folds for s in f["test_subjects"]) == sorted(ids)
    assert all(len(f["train_subjects"]) == 160 and len(f["test_subjects"]) == 40
               and not set(f["train_subjects"]) & set(f["test_subjects"]) for f in folds)
    geo = SOURCE / "GEOMETRY_L_200_COMPLETE.json"
    disk = read(geo)
    assert disk["complete"] and set(disk["subjects"]) == set(ids)
    record = dict(subjects=ids, folds=folds, epochs=EPOCHS, batch=BATCH, gpu_indices=[1, 2],
                  allowed_total_gpus=2, max_torch_mib=gpu.CAP_MIB, admission_free_mib=gpu.MIN_FREE_MIB,
                  variants=list(ARMS), regions=list(REGIONS),
                  structural_reference="identical original DK 20-epoch frozen fold backbones",
                  features="per-endpoint Story18/Math18 and common XYZ; independent binary heads",
                  fc="full synchronized Language AP; whole and condition residual FC; endpoint and track-weighted dFC",
                  objective="unweighted CE + .1 Dirichlet loss, AdamW, fixed 0.5 threshold, outer holds",
                  sources={str(x): digest(x) for x in (Path(__file__), Path(pilot.__file__), src, geo)})
    path = run / "protocol.json"
    if path.exists():
        assert read(path) == record
    else:
        save(path, record)
    return record, disk["subjects"], digest(path)


def make_subject(run, sid, geo, binding):
    out = run / "signals" / f"{sid}.npz"
    marker = out.with_suffix(".json")
    if marker.exists():
        p = read(marker)
        assert p["binding"] == binding and digest(out) == p["sha256"]
        return p
    with TemporaryDirectory(dir=run, prefix="fc_extract_") as folder:
        scratch = Path(folder)
        (scratch / "features").mkdir()
        pack, qc = pilot.fc_subject(scratch, sid, geo)
        with np.load(scratch / "features" / f"{sid}.npz", allow_pickle=False) as z:
            rows = z["rows"]
    assert pack.shape == (len(pilot.ARMS), len(rows), 4)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rows=rows, features=pack[1:].astype(np.float32))
    tmp.replace(out)
    p = dict(qc, binding=binding, sha256=digest(out))
    save(marker, p)
    return p


def prepare(run, config, geo, binding):
    marker = run / "FC_INPUTS_200_COMPLETE.json"
    if marker.exists():
        p = read(marker)
        assert p["complete"] and p["binding"] == binding and set(p["subjects"]) == set(config["subjects"])
        return p["subjects"]
    (run / "signals").mkdir(exist_ok=True)
    first, *rest = config["subjects"]
    qc = {first: make_subject(run, first, geo, binding)}
    status(run, "preparing_fc", prepared=1, total=200)
    with ProcessPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(make_subject, run, sid, {sid: geo[sid]}, binding): sid for sid in rest}
        for task in as_completed(tasks):
            qc[tasks[task]] = task.result()
            if len(qc) % 10 == 0:
                status(run, "preparing_fc", prepared=len(qc), total=200)
    assert sum(x["rows"] for x in qc.values()) == 1018287
    save(marker, dict(complete=True, binding=binding, subjects=qc))
    return qc


def subject_fc(run, subjects, qc, rows):
    chunks = []
    for sid in subjects:
        p = run / "signals" / f"{sid}.npz"
        assert digest(p) == qc[sid]["sha256"]
        with np.load(p, allow_pickle=False) as z:
            chunks.append((z["rows"], z["features"]))
    r, x = (list(t) for t in zip(*chunks))
    assert np.array_equal(np.concatenate(r), rows)
    return torch.from_numpy(np.concatenate(x, axis=1))


def marginal(logits):
    return torch.stack((torch.stack((torch.logsumexp(logits[:, [0, 2]], 1),
                                     torch.logsumexp(logits[:, [1, 3]], 1)), dim=1),
                        torch.stack((torch.logsumexp(logits[:, :2], 1),
                                     torch.logsumexp(logits[:, 2:], 1)), dim=1)), dim=1)


def baseline(module, pool, fold, train, held, device):
    origin = SOURCE / "models/L" / f"fold_{fold}"
    weights = origin / "dmri/weights.pt"
    check = read(origin / "dmri/complete.json")
    assert len(check["history"]) == 20 and digest(weights) == check["weights_sha256"]
    base = module.original.Neighbor3DLogits(4, k=20).to(device)
    base.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    base.eval()
    source = origin / "held_out.npz"
    assert digest(source) == read(origin / "metrics.json")["prediction_sha256"]
    with np.load(source, allow_pickle=False) as z:
        for k, t in (("subject", pool.subject), ("rows", pool.rows), ("labels", pool.y)):
            assert np.array_equal(z[k], t[held].numpy())
        saved = torch.from_numpy(z["dmri"]).to(device)
    geometry = pool.geom.to(device)
    def predict(idx):
        return base(geometry[pool.query[idx].to(device, dtype=torch.int64)],
                    geometry[pool.near[idx].to(device, dtype=torch.int64)])
    result = torch.empty((len(pool.y), 2, 2), device=device)
    with torch.inference_mode():
        reference = predict(held[:256]).softmax(1)
        error = (reference - saved[:256]).abs().max().item()
        assert error < .002, error
        for idx in module.index_batches(train):
            result[idx.to(device)] = marginal(predict(idx))
        result[held.to(device)] = marginal(saved.clamp_min(1e-38).log())
    return result, check["weights_sha256"], error


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.broca = pilot.ConnectivityEvidence()
        self.pstg = pilot.ConnectivityEvidence()

    def forward(self, base, xyz, wave, fc):
        return (self.broca(base[:, 0], xyz, wave[:, 0], fc),
                self.pstg(base[:, 1], xyz, wave[:, 1], fc))


def fit(run, n, mode, x, train, held, device, binding):
    base, xyz, wave, pairs, y, fc = x
    n_train = len(train)
    tr, ev = train.to(device), held.to(device)
    seed = 42+n
    torch.manual_seed(seed)
    model = Heads().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    checkpoint = run / f"fold_{n}/{mode}_resume.pt"
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["binding"] == binding
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        lr.load_state_dict(state["lr"])
        history = state["history"]
    if fc is not None:
        fc = (fc - fc[tr].mean(0)) / fc[tr].std(0, unbiased=False).clamp_min(1e-6)

    def evaluate(idx):
        response = wave[pairs[idx].long()]
        if mode == "zero_bold":
            response = torch.zeros_like(response)
        signal = torch.zeros((len(idx), 4), device=device) if fc is None else fc[idx]
        return model(base[idx], xyz[idx], response, signal)

    for epoch in range(len(history)+1, EPOCHS+1):
        start = time.monotonic()
        model.train()
        order = tr[torch.randperm(n_train, generator=torch.Generator().manual_seed(seed*1000+epoch)).to(device)]
        loss_total = torch.zeros((), device=device)
        for k, idx in enumerate(order.split(BATCH), 1):
            opt.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            for region, (logits, alpha) in enumerate(evaluate(idx)):
                target = y[idx, region]
                correct = alpha.gather(1, target[:, None]).squeeze(1)
                aux = (torch.digamma(alpha.sum(1)) - torch.digamma(correct)
                       + .01*(alpha.sum(1) - correct - 1)).mean()
                loss += F.cross_entropy(logits, target) + .1*aux
            loss.backward()
            opt.step()
            loss_total += loss.detach()*len(idx)
            if epoch == 1 and k == 128:
                assert torch.isfinite(loss)
                print("rate", mode, "128 batches seconds", time.monotonic()-start, flush=True)
        assert torch.isfinite(loss_total)
        lr.step()
        history.append(dict(epoch=epoch, seconds=time.monotonic()-start, loss=float(loss_total)/n_train))
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(binding=binding, model=model.state_dict(), optimizer=opt.state_dict(),
                        lr=lr.state_dict(), history=history), tmp)
        tmp.replace(checkpoint)
        print(mode, history[-1], flush=True)
    model.eval()
    with torch.inference_mode():
        probability = torch.cat([torch.stack([z.softmax(1)[:, 1] for z, _ in evaluate(idx)], dim=1).cpu()
                                 for idx in ev.split(4096)]).numpy()
    weights = checkpoint.with_name(f"{mode}_weights.pt")
    temp = weights.with_suffix(".tmp")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, temp)
    temp.replace(weights)
    return probability, history, digest(weights)


def worker(run, n, uuid):
    import train_brainnetome as module
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(gpu.CAP_MIB*1024**2/torch.cuda.get_device_properties(0).total_memory, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config, geo, binding = plan(run)
    marker = read(run / "FC_INPUTS_200_COMPLETE.json")
    assert marker["complete"] and marker["binding"] == binding
    folder = run / f"fold_{n}"
    folder.mkdir(exist_ok=True)
    fold = next(f for f in config["folds"] if f["fold"] == n)
    p = fusion.Pool(torch, SOURCE, config["subjects"], "L", geo)
    mask = np.isin(p.subject.numpy(), [config["subjects"].index(s) for s in fold["test_subjects"]])
    train, held = [torch.from_numpy(np.flatnonzero(m)) for m in (~mask, mask)]
    assert len(torch.unique(p.subject[train])) == 160 and len(torch.unique(p.subject[held])) == 40
    print("caching frozen TractCloud logits", n, flush=True)
    base, geom_sha, error = baseline(module, p, n, train, held, device)
    torch.cuda.empty_cache()
    fc = subject_fc(run, config["subjects"], marker["subjects"], p.rows.numpy()).to(device)
    y = torch.stack(((p.y & 1) > 0, (p.y & 2) > 0), dim=1).long().to(device)
    base_features = (base, p.xyz.to(device), p.wave.to(device), p.pair.to(device), y)
    target = y[held.to(device)].cpu().numpy()
    data = dict(subject=p.subject[held].numpy(), rows=p.rows[held].numpy(), labels=target,
                dmri=base[held.to(device)].softmax(2)[:, :, 1].cpu().numpy())
    histories = {}
    for mode in ("zero_bold", *pilot.ARMS):
        which = pilot.ARMS.index(mode)-1 if mode in pilot.ARMS else -1
        values = fc[which] if which >= 0 else None
        score = folder / f"{mode}_prediction.npz"
        proof = folder / f"{mode}.json"
        ident = f"{binding}/{n}/{mode}/{geom_sha}"
        if proof.exists():
            verification = read(proof)
            assert verification["binding"] == ident and verification["sha256"] == digest(score)
            assert verification["weights_sha256"] == digest(folder / f"{mode}_weights.pt")
            assert len(verification["history"]) == EPOCHS
            with np.load(score, allow_pickle=False) as z:
                data[mode] = z["score"]
            histories[mode] = verification["history"]
            continue
        print("training", mode, n, flush=True)
        data[mode], histories[mode], weight_sha = fit(run, n, mode, (*base_features, values), train, held, device, ident)
        tmp = score.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, score=data[mode])
        tmp.replace(score)
        save(proof, dict(binding=ident, history=histories[mode], sha256=digest(score), weights_sha256=weight_sha))
        (folder / f"{mode}_resume.pt").unlink(missing_ok=True)
    final = folder / "held_out.npz"
    temp = final.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(final)
    report = {name: {m: pilot.metrics(target[:, j], data[m][:, j])
                     for m in ("dmri", *ARMS)} for j, name in enumerate(REGIONS)}
    save(folder / "metrics.json", dict(fold=n, binding=binding, rows=len(held),
         max_torch_allocated_mib=torch.cuda.max_memory_allocated()/2**20, models=report,
         held_sha256=digest(final), backbone_sha256=geom_sha,
         cuda_archive_probability_max_error=error))


def publish(run, binding):
    folds = []
    for n in range(1, 6):
        path = run / f"fold_{n}/metrics.json"
        if not path.exists():
            continue
        f = read(path)
        assert f["binding"] == binding and f["held_sha256"] == digest(path.parent/"held_out.npz")
        assert all(len(read(path.parent/f"{a}.json")["history"]) == EPOCHS for a in ARMS)
        folds.append(f)
    result = dict(complete=len(folds)==5, folds=folds, summary={})
    if folds:
        for region in REGIONS:
            result["summary"][region] = {}
            for mode in ("dmri", *ARMS):
                values = [f["models"][region][mode] for f in folds]
                result["summary"][region][mode] = {
                    k: (sum(v[k] for v in values) if k in ("tn", "fp", "fn", "tp")
                        else dict(mean=float(np.mean([v[k] for v in values])),
                                  sd=float(np.std([v[k] for v in values], ddof=1)) if len(values)>1 else None))
                    for k in values[0]}
    save(run / "comparison_summary.json", result)
    if result["complete"]:
        with_set = []
        for f in folds:
            with np.load(run / f"fold_{f['fold']}/held_out.npz", allow_pickle=False) as z:
                ids = np.unique(z["subject"])
                assert len(ids) == 40
                with_set.extend(ids.tolist())
        assert sorted(with_set) == list(range(200)) and sum(f["rows"] for f in folds) == 1018287
        save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, binding=binding,
             summary_sha256=digest(run / "comparison_summary.json")))
    return len(folds)


def controller(run):
    config, geo, binding = plan(run)
    prepare(run, config, geo, binding)
    active, failed = {}, []
    pending = [n for n in range(1, 6) if not (run/f"fold_{n}/metrics.json").exists()]

    def stop(signum, _):
        for proc, _, _, _ in active.values():
            proc.terminate()
        raise SystemExit(128+signum)

    signal.signal(signal.SIGTERM, stop)
    with (gpu.LOCKS / "train200_project.lock").open("a") as project:
        status(run, "waiting_for_project_lock")
        fcntl.flock(project, fcntl.LOCK_EX)
        while pending or active:
            for i, (proc, lock, log, n) in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                lock.close()
                log.close()
                del active[i]
                if rc:
                    failed.append(dict(fold=n, code=rc))
                    pending = []
            for i, uuid, free in gpu.inventory():
                if not pending or i in active or free < gpu.MIN_FREE_MIB:
                    continue
                lock = (gpu.LOCKS / (uuid+".lock")).open("a")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    continue
                live = {k: (u, free) for k, u, free in gpu.inventory()}
                booked = {live[k][0] for k in active}
                if live[i][1] < gpu.MIN_FREE_MIB or len(gpu.owned_devices() | booked | {uuid}) > 2:
                    lock.close()
                    continue
                n = pending.pop(0)
                log = (run / f"fold_{n}.log").open("a")
                proc = subprocess.Popen([sys.executable, "-u", __file__, str(run), "--worker", str(n), uuid],
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                active[i] = (proc, lock, log, n)
            count = publish(run, binding)
            status(run, "training" if active else "waiting_for_GPU", completed_folds=count,
                   active={i: dict(pid=w[0].pid, fold=w[3]) for i, w in active.items()},
                   pending=pending, failures=failed)
            if pending or active:
                time.sleep(20)
        count = publish(run, binding)
        assert count == 5 and not failed, failed
        status(run, "complete", completed_folds=count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args.run, int(args.worker[0]), args.worker[1])
    else:
        with (args.run / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                controller(args.run)
            except Exception:
                status(args.run, "failed", error=traceback.format_exc())
                raise
