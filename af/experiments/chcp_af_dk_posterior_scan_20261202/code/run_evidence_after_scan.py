"""Queue full Evidence on the frozen, participant-matched pMTG/pSTS dMRI folds."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

SCAN = Path("/data01/zixi/ISBI/result/chcp_af_dk_posterior_scan_20261202")
sys.path.insert(0, str(SCAN / "code"))
import run_scan as scan

fusion = scan.fusion
read, save, digest = scan.read, scan.save, scan.digest
EPOCHS = 30
BASELINE = "pSTG"
VARIANTS = tuple(scan.VARIANTS)


def status(run, phase, **fields):
    record = dict(pid=os.getpid(), phase=phase, **fields)
    save(run / "status.json", record)
    print(record, flush=True)


def configure(run, require_complete=False):
    plan = read(SCAN / "protocol.json")
    labels = SCAN / "inputs.npz"
    marker = read(SCAN / "INPUTS_200_VERIFIED.json")
    assert marker["binding"] == digest(SCAN / "protocol.json") and marker["sha256"] == digest(labels)
    assert marker["subjects"] == 200 and marker["rows"] == 1018287 and plan["epochs"] == 20
    if require_complete:
        completion = read(SCAN / "ALL_5_FOLDS_COMPLETE.json")
        assert completion["complete"] and completion["summary_sha256"] == digest(SCAN / "comparison_summary.json")
    config = {"scan_protocol_sha256": digest(SCAN / "protocol.json"), "labels_sha256": marker["sha256"],
              "script_sha256": digest(Path(__file__)), "subjects": plan["subjects"], "folds": plan["folds"],
              "input_variants": list(VARIANTS), "epochs": EPOCHS, "physical_gpus": [1, 2],
              "min_free_mib": scan.MIN_FREE_MIB, "allocator_mib": scan.CAP_MIB,
              "arms": ["dmri", "real_bold_evidence"],
              "features": "frozen 20-epoch TractCloud; both ordered coordinate and Language AP Story18/Math18 endpoints",
              "loss": "same class-weighted cross entropy, auxiliary 0.1, AdamW 1e-4, decay .001, cap 2",
              "baseline": "reuse pSTG full Evidence and dMRI from original left DK fivefold"}
    p = run / "protocol.json"
    if p.exists():
        assert read(p)==config
    else:
        save(p,config)
    return config, digest(p)


def holdout(config, p, y, arm, n):
    fold = next(f for f in config["folds"] if f["fold"] == n)
    test = np.isin(p.subject.numpy(), [config["subjects"].index(s) for s in fold["test_subjects"]])
    source = SCAN / arm / f"fold_{n}"
    old = read(source / "metrics.json")
    assert len(old["history"])==20
    assert old["binding"] == f"{config['scan_protocol_sha256']}/{arm}/{n}"
    assert old["weights_sha256"] == digest(source / "weights.pt")
    file = source / "held_out.npz"
    assert old["prediction_sha256"] == digest(file)
    with np.load(file, allow_pickle=False) as z:
        assert np.array_equal(z["rows"], p.rows.numpy()[test])
        assert np.array_equal(z["labels"], y.numpy()[test])
        assert np.array_equal(z["subject"], p.subject.numpy()[test])
        ref = z["dmri"]
    return test, ref, old, source


def train(run, arm, n, gpu, uuid):
    import train_brainnetome as module
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid)
    torch = module.torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(scan.CAP_MIB*1024**2/torch.cuda.get_device_properties(0).total_memory, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config, binding = configure(run, require_complete=True)
    binding += f"/{arm}/{n}"
    geo = read(scan.SOURCE / "GEOMETRY_L_200_COMPLETE.json")["subjects"]
    p = fusion.Pool(torch, scan.SOURCE, config["subjects"], "L", geo)
    with np.load(SCAN / "inputs.npz", allow_pickle=False) as a:
        assert np.array_equal(a["subject"], p.subject.numpy()) and np.array_equal(a["rows"], p.rows.numpy())
        y = torch.from_numpy(a[arm].astype(np.int64))
    test, reference, old_metrics, source = holdout(config, p, y, arm, n)
    train_rows, held = [torch.from_numpy(np.flatnonzero(m)) for m in (~test, test)]
    assert len(torch.unique(p.subject[train_rows]))==160 and len(torch.unique(p.subject[held]))==40
    device = torch.device("cuda:0")
    seed = 42+n
    torch.manual_seed(seed)
    base = module.original.Neighbor3DLogits(4,k=20).to(device)
    base.load_state_dict(torch.load(source / "weights.pt", map_location="cpu", weights_only=True))
    base.eval()
    geometry = p.geom.to(device)
    def base_logits(rows):
        return torch.cat([base(geometry[p.query[ix].to(device,dtype=torch.int64)],
                               geometry[p.near[ix].to(device,dtype=torch.int64)])
                          for ix in module.index_batches(rows)])
    z = torch.empty((len(y),4),device=device)
    with torch.inference_mode():
        z_train, z_held = base_logits(train_rows), base_logits(held)
        check = z_held.softmax(1).cpu().numpy()
        np.testing.assert_allclose(check, reference, atol=2e-5, rtol=1e-4)
        assert np.array_equal(check.argmax(1), reference.argmax(1))
        z[train_rows.to(device)] = z_train
        z[held.to(device)] = z_held
    del geometry, z_train, z_held
    torch.cuda.empty_cache()
    # Keep the waveforms deduplicated at the sampled cortical vertices.
    torch.manual_seed(seed)
    model = fusion.evidence(module, base).to(device)
    frozen = {name:x.detach().cpu().clone() for name,x in model.frozen.state_dict().items()}
    xyz, wave = p.xyz.to(device), p.wave.to(device)
    pair = p.pair.to(device)
    targets = y.to(device)
    def batch(index):
        return z[index], xyz[index], wave[pair[index].long()]
    n_class = y[train_rows].bincount(minlength=4)
    assert (n_class>0).all()
    class_weight = (len(train_rows)/(2*n_class.float())).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params":[x for x in params if x.ndim>=2],"weight_decay":.001},
                             {"params":[x for x in params if x.ndim<2],"weight_decay":0.}],lr=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
    folder = run / arm / f"fold_{n}"
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint = folder / "epoch_resume.pt"
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert state["binding"]==binding and state["base_sha256"]==old_metrics["weights_sha256"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.cuda.set_rng_state(state["rng"])
        history = state["history"]
    for epoch in range(len(history)+1,EPOCHS+1):
        model.train()
        model.frozen.eval()
        order = train_rows[torch.randperm(len(train_rows),generator=torch.Generator().manual_seed(seed*1000+epoch))]
        loss_total, correct, finite = torch.zeros(3,device=device)
        for batch_no, rows in enumerate(module.index_batches(order),1):
            index = rows.to(device)
            target = targets[index]
            opt.zero_grad(set_to_none=True)
            logits = model.forward_cached(*batch(index))
            loss = torch.nn.functional.cross_entropy(logits,target,weight=class_weight)+.1*model.auxiliary_loss(target)
            assert not model.frozen.training
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5.)
            opt.step()
            loss_total += loss.detach()*len(rows)
            correct += (logits.argmax(1)==target).sum()
            finite += torch.isfinite(loss)
            if batch_no==1:
                assert torch.isfinite(loss)
                print(f"GPU {gpu} {arm} fold {n} Evidence {epoch}/{EPOCHS} first batch",flush=True)
        assert int(finite)==batch_no
        scheduler.step()
        history.append(dict(epoch=epoch, train_accuracy=float(correct)/len(order), loss=float(loss_total)/len(order), rows=len(order)))
        module.atomic_pt(checkpoint, dict(binding=binding, base_sha256=old_metrics["weights_sha256"],
                         model=model.state_dict(), optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(), rng=torch.cuda.get_rng_state(), history=history))
        save(folder/"training_status.json",dict(history[-1], epochs=EPOCHS,gpu=gpu,
             peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
             peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2))
    assert all(torch.equal(value, model.frozen.state_dict()[key].cpu()) for key,value in frozen.items())
    model.eval()
    with torch.inference_mode():
        prob = torch.cat([model.forward_cached(*batch(rows.to(device))).softmax(1).cpu()
                          for rows in module.index_batches(held)]).numpy()
    assert np.isfinite(prob).all()
    target, subjects = y[held].numpy(), p.subject[held].numpy()
    out = folder/"held_out.npz"
    temp = out.with_suffix(".tmp.npz")
    np.savez_compressed(temp, subject=subjects, rows=p.rows[held].numpy(),labels=target,dmri=reference,evidence=prob)
    temp.replace(out)
    weight = folder/"weights.pt"
    module.atomic_pt(weight, {k:v.cpu() for k,v in model.state_dict().items()})
    d_ok, e_ok = reference.argmax(1)==target, prob.argmax(1)==target
    save(folder/"metrics.json",dict(fold=n,rows=len(held),binding=binding,history=history,
         prediction_sha256=digest(out), weights_sha256=digest(weight), base_sha256=old_metrics["weights_sha256"],
         models={"dmri":old_metrics["metrics"],"evidence":fusion.metrics(target,prob,subjects)},
         corrected=int((~d_ok&e_ok).sum()), spoiled=int((d_ok&~e_ok).sum())))
    checkpoint.unlink(missing_ok=True)


def baseline(config):
    records = []
    with np.load(SCAN / "inputs.npz", allow_pickle=False) as a:
        rows, subjects, labels = a["rows"], a["subject"], a["pSTG"]
        for split in config["folds"]:
            n = split["fold"]
            folder = scan.SOURCE/"models/L"/f"fold_{n}"
            r = read(folder/"metrics.json")
            path = folder/"held_out.npz"
            assert digest(path)==r["prediction_sha256"]
            for model, epochs in (("dmri",20),("evidence",EPOCHS)):
                marker = read(folder/model/"complete.json")
                assert len(marker["history"])==epochs and digest(folder/model/"weights.pt")==marker["weights_sha256"]
            mask = np.isin(subjects,[config["subjects"].index(s) for s in split["test_subjects"]])
            with np.load(path,allow_pickle=False) as z:
                assert np.array_equal(rows[mask],z["rows"]) and np.array_equal(labels[mask],z["labels"])
                assert np.array_equal(subjects[mask],z["subject"])
                target = z["labels"]
                right = z["dmri"].argmax(1)==target
                fused = z["evidence"].argmax(1)==target
                records.append(dict(fold=n,rows=len(target),models=r["models"],source=str(folder),
                     corrected=int((~right&fused).sum()),spoiled=int((right&~fused).sum())))
    return records


def publish(run, old, binding):
    variants = {BASELINE:old}
    for name in VARIANTS:
        variants[name] = []
        for f in sorted((run/name).glob("fold_*/metrics.json")):
            r = read(f)
            assert len(r["history"])==EPOCHS and r["binding"]==binding+f"/{name}/{r['fold']}"
            assert digest(f.parent/"held_out.npz")==r["prediction_sha256"]
            assert digest(f.parent/"weights.pt")==r["weights_sha256"]
            variants[name].append(r)
    complete = all(len(f)==5 for f in variants.values())
    report = {}
    for arm, folds in variants.items():
        scores = {}
        for model in ("dmri","evidence"):
            scores[model] = {k: moments([r["models"][model][k] for r in folds]) for k in fusion.METRICS}
        scores["accuracy_gain"] = moments([r["models"]["evidence"]["accuracy"]-r["models"]["dmri"]["accuracy"] for r in folds])
        report[arm] = dict(folds=folds,summary=scores)
    path = run/"comparison_summary.json"
    save(path,dict(complete=complete,experiments=report))
    if complete:
        save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,summary_sha256=digest(path)))
    return {k:len(v) for k,v in variants.items()}


def moments(a):
    return dict(mean=float(np.mean(a)),sd=float(np.std(a,ddof=1)) if len(a)>1 else None) if a else None


def supervise(run):
    config,binding = configure(run)
    assert read(run/"MODEL_PREFLIGHT.json")["binding"] == binding
    old = baseline(config)
    publish(run,old,binding)
    previous = None
    while not (SCAN/"ALL_5_FOLDS_COMPLETE.json").is_file():
        source = read(SCAN/"status.json")
        count = source.get("completed_folds",{})
        current = (source["phase"],count)
        if current != previous:
            status(run,"waiting_for_dmri",source_completed_folds=count,source_phase=source["phase"])
            previous = current
        time.sleep(30)
    configure(run, require_complete=True)
    scan.LOCKS.mkdir(exist_ok=True)
    active = {}
    def stop(signum, _):
        for proc,_,_,_ in active.values():
            proc.terminate()
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    with (scan.LOCKS/"train200_project.lock").open("a") as project:
        status(run,"waiting_for_project_gpu_lock")
        fcntl.flock(project,fcntl.LOCK_EX)
        pending = [(a,n) for n in range(1,6) for a in VARIANTS if not (run/a/f"fold_{n}/metrics.json").exists()]
        failures = []
        while pending or active:
            for i,(proc,lock,log,job) in list(active.items()):
                rc = proc.poll()
                if rc is not None:
                    lock.close()
                    log.close()
                    del active[i]
                    if rc!=0:
                        failures.append(dict(variant=job[0],fold=job[1],exit_code=rc))
            for i,u,free in scan.inventory():
                if not pending or i in active or free<scan.MIN_FREE_MIB:
                    continue
                lock = (scan.LOCKS/(u+".lock")).open("a")
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    continue
                live = scan.inventory()
                booked = {uuid for idx,uuid,_ in live if idx in active}
                if next(f for idx,uuid,f in live if idx==i)<scan.MIN_FREE_MIB or len(scan.owned_devices()|booked|{u})>2:
                    lock.close()
                    continue
                arm,n = pending.pop(0)
                log = (run/f"{arm}_fold_{n}.log").open("a")
                proc = subprocess.Popen([sys.executable,"-u",__file__,str(run),"--worker",
                                         arm,str(n),str(i),u],stdin=subprocess.DEVNULL,
                                         stdout=log,stderr=subprocess.STDOUT)
                active[i] = (proc,lock,log,(arm,n))
            counts = publish(run,old,binding)
            status(run,"training" if active else "waiting_for_GPU",completed_folds=counts,
                   active={i:dict(pid=w[0].pid,variant=w[3][0],fold=w[3][1]) for i,w in active.items()},
                   pending=pending,failures=failures)
            if pending or active:
                time.sleep(30)
        counts = publish(run,old,binding)
        status(run,"failed" if failures else "complete",completed_folds=counts,failures=failures)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--worker",nargs=4)
    args = parser.parse_args()
    if args.worker:
        arm, n, gpu, uuid = args.worker
        train(args.run,arm,int(n),int(gpu),uuid)
    else:
        supervise(args.run)
