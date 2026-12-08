"""Tune only the HO Accuracy Gate using the existing, subject-disjoint five folds."""

import argparse
import fcntl
import os
from pathlib import Path
import sys
import time
import traceback

HO = Path("/data01/zixi/ISBI/result/chcp_af_ho200_accuracy_gate_20261203")
sys.path.insert(0, str(HO / "code"))
import run_ho_gate as original

import numpy as np
from sklearn.preprocessing import StandardScaler

gate, accuracy, gpu = original.gate, original.accuracy, original.gpu
read, save, digest = original.read, original.save, original.digest
MODES = {"epoch10": (10,.01), "epoch20": (20,.01), "epoch40": (40,.01),
         "epoch60": (60,.01), "epoch40_wd005": (40,.05)}
REGIONS = {"four_class": 3, **original.ENDS}
MODELS = ("dmri","archived_real_gate",*MODES,"inner_selected")


def protocol(run):
    source = HO/"comparison_summary.json"
    assert read(HO/"ALL_5_FOLDS_COMPLETE.json")["summary_sha256"] == digest(source)
    p = read(HO/"protocol.json")
    setup = dict(variants={n: list(v) for n,v in MODES.items()}, subject_count=200,
                 plan_sha256=digest(HO/"protocol.json"), baseline_sha256=digest(source),
                 code_sha256=digest(Path(__file__)), roles=p["roles"], gpu_indices=[1,2],
                 optimizer="AdamW lr=.002 and CE, original 17 features and 16-unit MLP",
                 selection="8 inner subjects maximize net correct; ties favor fewer flips and fewer epochs",
                 primary="four-class held-out accuracy; same frozen geometry, Evidence and folds")
    path = run/"protocol.json"
    if path.exists():
        assert read(path)==setup
    else:
        save(path,setup)
    return p,digest(path)


def train_models(torch, features, targets, seed):
    scaler = StandardScaler().fit(features)
    x = torch.from_numpy(scaler.transform(features).astype(np.float32))
    y = torch.from_numpy(targets.astype(np.int64))
    for decay in (.01,.05):
        modes = {epoch:n for n,(epoch,wd) in MODES.items() if wd==decay}
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1],16),torch.nn.GELU(),
                                  torch.nn.Linear(16,3))
        optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=decay)
        rng = torch.Generator().manual_seed(seed)
        for epoch in range(1,max(modes)+1):
            net.train()
            for b in torch.randperm(len(y),generator=rng).split(512):
                loss = torch.nn.functional.cross_entropy(net(x[b]),y[b])
                assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch in modes:
                yield modes[epoch],net.eval(),scaler


def replay(module, p, folder, fit, tune, archive, device):
    torch = module.torch
    geo = p.geom.to(device)
    base = module.original.Neighbor3DLogits(4,k=20).to(device)
    for arm in ("dmri","original_evidence"):
        w=folder/f"{arm}_weights.pt"
        assert read(folder/f"{arm}.json")["weights_sha256"]==digest(w)
    base.load_state_dict(torch.load(folder/"dmri_weights.pt",map_location="cpu",weights_only=True))
    base.eval()
    need = torch.zeros(len(p.y),dtype=torch.bool)
    needed = torch.cat((fit,tune))
    need[needed] = True
    z = torch.empty((len(p.y),4),device=device)
    with torch.inference_mode():
        for ix in module.index_batches(torch.arange(len(p.y))):
            if need[ix].any():
                x = geo[p.query[ix].to(device,dtype=torch.int64)]
                near = geo[p.near[ix].to(device,dtype=torch.int64)]
                z[ix.to(device)] = base(x,near)
    del geo
    torch.cuda.empty_cache()
    net = original.fusion.evidence(module,base).to(device).eval()
    net.load_state_dict(torch.load(folder/"original_evidence_weights.pt",map_location="cpu",weights_only=True))
    z_splits, e_splits = [], []
    with torch.inference_mode():
        for rows in (fit,tune):
            z_splits.append(z[rows.to(device)].cpu().numpy())
            log = []
            for ix in module.index_batches(rows):
                xyz = p.xyz[ix].to(device)
                bold = p.wave[p.pair[ix].long()].to(device)
                log.append(net.forward_cached(z[ix.to(device)],xyz,bold).cpu())
            e_splits.append(torch.cat(log).numpy())
    z_splits.append(np.log(archive["dmri"].clip(1e-38)))
    e_splits.append(np.log(archive["original_evidence"].clip(1e-38)))
    return z_splits,e_splits


def fold_job(run, module, p, plan, fold, binding):
    n = fold["fold"]
    old = HO/f"fold_{n}"
    folder = run/f"fold_{n}"
    folder.mkdir(exist_ok=True)
    metrics = folder/"metrics.json"
    out = folder/"held_out.npz"
    if metrics.exists():
        a=read(metrics)
        assert a["binding"]==binding and a["sha256"]==digest(out)
        return a
    ids=plan["subjects"]
    train, fit, tune, held=[gate.previous.take_rows(module.torch,p,ids,fold[k]) for k in original.ROLES]
    source=old/"held_out.npz"
    assert read(old/"metrics.json")["prediction_sha256"]==digest(source)
    with np.load(source,allow_pickle=False) as z:
        archive={k:z[k] for k in ("subject","rows","labels","dmri","original_evidence","real_gate")}
    assert all(np.array_equal(archive[k],x[held].numpy()) for k,x in
               (("subject",p.subject),("rows",p.rows),("labels",p.y)))
    print("replay",n,flush=True)
    torch = module.torch
    z,e=replay(module,p,old,fit,tune,archive,torch.device("cuda:0"))
    ck=torch.load(old/"real_gate.pt",weights_only=True,map_location="cpu")
    temp=ck["temperature"]
    support=gate.train_support(p,train)
    channels=[gate.support_probabilities(support,p,r) for r in (fit,tune,held)]
    (x,b,a,_),(xv,bv,av,_),(xh,bh,ah,_)=(
        gate.features(g,e1,temp,c) for g,e1,c in zip(z,e,channels))
    y, yv = p.y[fit].numpy(), p.y[tune].numpy()
    flip=b!=a
    target=np.where(a==y,1,np.where(b==y,2,0))
    correct_gain=(av==yv).astype(int)-(bv==yv).astype(int)
    assert np.array_equal(bh,archive["dmri"].argmax(1)) and np.array_equal(ah,archive["original_evidence"].argmax(1))
    predicted=dict(dmri=bh,archived_real_gate=archive["real_gate"].argmax(1))
    diagnostics={}
    for mode,net,scaler in train_models(torch,x[flip],target[flip],42+n):
        vv=accuracy.score_gate(torch,net,scaler,xv,bv,av)
        policy=accuracy.pick_threshold(vv,correct_gain)
        hh=accuracy.score_gate(torch,net,scaler,xh,bh,ah)
        accept=(bh!=ah)&(hh>policy["threshold"])
        predicted[mode]=np.where(accept,ah,bh)
        diagnostics[mode]=dict(**policy,test_accepted=int(accept.sum()))
        module.atomic_pt(folder/f"{mode}_gate.pt",dict(model=net.state_dict(),
              mean=scaler.mean_.tolist(),std=scaler.scale_.tolist(),temperature=temp,policy=policy))
    best=max(MODES,key=lambda m:(diagnostics[m]["net"],-diagnostics[m]["accepted"],-MODES[m][0]))
    predicted["inner_selected"]=predicted[best]
    target=archive["labels"]
    temp_out=out.with_suffix(".tmp.npz")
    np.savez_compressed(temp_out,subjects=archive["subject"],labels=target,**predicted)
    temp_out.replace(out)
    record=dict(fold=n,binding=binding,rows=len(target),selected=best,models=diagnostics,
                baseline_replay_differences=int((predicted["epoch20"]!=predicted["archived_real_gate"]).sum()),
                sha256=digest(out))
    save(metrics,record)
    print("finished fold",n,"selected",best,
          {name:int(((v==target).astype(np.int8)-(predicted["archived_real_gate"]==target)).sum())
           for name,v in predicted.items()},flush=True)
    return record


def summarize(run, folds):
    result=dict(complete=len(folds)==5,folds=folds,regions={})
    if not folds:
        return
    planes={k:[] for k in REGIONS}
    recalls={k:{m:[] for m in MODELS} for k in original.ENDS}
    denom=[]
    subjects=set()
    for info in folds:
        f=run/f"fold_{info['fold']}/held_out.npz"
        assert info["sha256"]==digest(f)
        with np.load(f,allow_pickle=False) as z:
            u,g=np.unique(z["subjects"],return_inverse=True)
            assert len(u)==40 and not set(u)&subjects
            subjects.update(u)
            y=z["labels"]
            denom.append(np.bincount(g,minlength=40))
            for name,bit in REGIONS.items():
                y1=y&bit
                planes[name].append(np.stack([np.bincount(g[(z[m]&bit)==y1],minlength=40) for m in MODELS]))
                if name in recalls:
                    for m in MODELS:
                        recalls[name][m].append(float(((z[m][y1>0]&bit)>0).mean()))
    denom=np.stack(denom)
    draws=np.random.default_rng(20261204).integers(40,size=(10000,len(folds),40))
    fi=np.arange(len(folds))[None,:,None]
    for region,a in planes.items():
        x=np.stack(a)
        result["regions"][region]={}
        for i,m in enumerate(MODELS):
            score=x[:,i,:].sum(1)/denom.sum(1)
            shift=x[:,i,:]-x[:,1,:]
            interval=np.quantile(shift[fi,draws].sum((1,2))/denom[fi,draws].sum((1,2)),[.025,.975])
            result["regions"][region][m]=dict(
                accuracy=float(score.mean()),fold_accuracy=score.tolist(),
                pooled_delta_vs_archived=float(shift.sum()/denom.sum()),paired_ci95=interval.tolist(),
                **({"recall":float(np.mean(recalls[region][m]))} if region in recalls else {}))
    path=run/"comparison_summary.json"
    save(path,result)
    if result["complete"]:
        assert len(subjects)==200 and denom.sum()==1018287
        save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,summary_sha256=digest(path)))


def run_worker(run, uuid):
    import train_brainnetome as module
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=uuid)
    torch=module.torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(gpu.CAP_MIB*1024**2/torch.cuda.get_device_properties(0).total_memory,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    p,binding=protocol(run)
    records=read(original.SOURCE/"GEOMETRY_L_200_COMPLETE.json")["subjects"]
    pool=original.fusion.Pool(torch,original.SOURCE,p["subjects"],"L",records)
    pool.y=torch.from_numpy(original.labels(HO,p["subjects"],read(HO/"HO_INPUTS_200_COMPLETE.json")["subjects"],
                                            pool.rows.numpy()))
    folds=[]
    for f in p["folds"]:
        original.status(run,"evaluating",fold=f["fold"],completed_folds=len(folds))
        folds.append(fold_job(run,module,pool,p,f,binding))
        summarize(run,folds)
    original.status(run,"complete",completed_folds=5)


def main(run):
    protocol(run)
    with (gpu.LOCKS/"train200_project.lock").open("a") as project:
        original.status(run,"waiting_for_project_lock")
        fcntl.flock(project,fcntl.LOCK_EX)
        while True:
            for index,uuid,free in gpu.inventory():
                if free<gpu.MIN_FREE_MIB:
                    continue
                with (gpu.LOCKS/(uuid+".lock")).open("a") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    live={u:m for _,u,m in gpu.inventory()}
                    if live[uuid]<gpu.MIN_FREE_MIB or len(gpu.owned_devices()|{uuid})>2:
                        continue
                    original.status(run,"starting_replay",gpu=index)
                    run_worker(run,uuid)
                    return
            original.status(run,"waiting_for_GPU")
            time.sleep(30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            main(args.run)
        except Exception:
            original.status(args.run,"failed",error=traceback.format_exc())
            raise
