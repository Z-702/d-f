"""Train matched HO-labeled TractCloud, Evidence, and Accuracy Gate five-fold baselines."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from ho_inputs import REFERENCE, ROOT, SOURCE, configure, digest, labels, prepare, read, save

import numpy as np
from scipy.special import softmax

sys.path[:0] = [str(REFERENCE/"code"),str(ROOT/"chcp_af_dk_posterior_scan_20261202/code")]
import run_accuracy_gate as accuracy
import run_scan as gpu

fusion, gate = gpu.fusion, accuracy.original
ROLES = ("train", "gate_fit", "threshold_fit", "test")
ARMS = ("dmri","original_evidence","original_zero","zero_gate","real_gate")
ENDS = {"Broca": 1, "pSTG": 2}


def status(run, phase, **fields):
    x = dict(pid=os.getpid(),phase=phase,**fields)
    save(run/"status.json",x)
    print(x,flush=True)


def fit_stage(module, folder, mode, model, get_batch, targets, train, epochs, seed, binding):
    torch = module.torch
    weights, checkpoint, marker = [folder/(mode+s) for s in ("_weights.pt","_resume.pt",".json")]
    if marker.exists():
        info=read(marker)
        assert info["binding"]==binding and len(info["history"])==epochs
        assert info["weights_sha256"]==digest(weights)
        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        return model.eval()
    geometry = mode=="dmri"
    if not geometry:
        freeze = {k:v.detach().cpu().clone() for k,v in model.frozen.state_dict().items()}
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params":[x for x in params if x.ndim>=2],"weight_decay":.001},
                                    {"params":[x for x in params if x.ndim<2],"weight_decay":0.}],lr=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
    frequencies=targets[train.to(targets.device)].bincount(minlength=4)
    assert (frequencies>0).all()
    weight=len(train)/(2*frequencies.float())
    history=[]
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert state["binding"]==binding and state["rows"]==len(train)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["schedule"])
        torch.cuda.set_rng_state(state["rng"])
        history=state["history"]
    forward=model if geometry else model.forward_cached
    for epoch in range(len(history)+1,epochs+1):
        start=time.monotonic()
        model.train()
        if not geometry:
            model.frozen.eval()
        perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed*1000+epoch))
        running=torch.zeros((),device=targets.device)
        for number, ix in enumerate(module.index_batches(train[perm]),1):
            target=targets[ix.to(targets.device)]
            optimizer.zero_grad(set_to_none=True)
            prediction=forward(*get_batch(ix))
            loss=torch.nn.functional.cross_entropy(prediction,target,weight=weight)
            if not geometry:
                loss=loss+.1*model.auxiliary_loss(target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5.)
            optimizer.step()
            running+=loss.detach()*len(ix)
            if number==1:
                assert torch.isfinite(loss)
                print(mode,epoch,"first_batch",flush=True)
        assert torch.isfinite(running)
        scheduler.step()
        history.append(dict(epoch=epoch,loss=float(running)/len(train),seconds=time.monotonic()-start))
        module.atomic_pt(checkpoint,dict(binding=binding,rows=len(train),model=model.state_dict(),
                           optimizer=optimizer.state_dict(),schedule=scheduler.state_dict(),
                           rng=torch.cuda.get_rng_state(),history=history))
        print(mode,history[-1],flush=True)
    if not geometry:
        assert all(torch.equal(v,model.frozen.state_dict()[k].cpu()) for k,v in freeze.items())
    module.atomic_pt(weights,{k:v.cpu() for k,v in model.state_dict().items()})
    save(marker,dict(binding=binding,history=history,weights_sha256=digest(weights)))
    checkpoint.unlink(missing_ok=True)
    return model.eval()


def endpoint_metric(y, probability, bit):
    label=(y&bit)>0
    pred=(probability.argmax(1)&bit)>0
    tn,fp,fn,tp=np.bincount(2*label+pred,minlength=4)
    return dict(accuracy=float((tn+tp)/len(label)),recall=float(tp/(fn+tp)),
                f1=float(2*tp/(2*tp+fp+fn)),fp=int(fp),fn=int(fn))


def work(run, n, uuid):
    import train_brainnetome as trainer
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid)
    torch=trainer.torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(gpu.CAP_MIB*1024**2/torch.cuda.get_device_properties(0).total_memory,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    config,binding=configure(run,Path(__file__))
    f=next(x for x in config["folds"] if x["fold"]==n)
    ids=config["subjects"]
    folder=run/f"fold_{n}"
    folder.mkdir(exist_ok=True)
    inputs=read(run/"HO_INPUTS_200_COMPLETE.json")
    assert inputs["binding"]==binding and inputs["complete"]
    p=fusion.Pool(torch,SOURCE,ids,"L",read(SOURCE/"GEOMETRY_L_200_COMPLETE.json")["subjects"])
    p.y=torch.from_numpy(labels(run,ids,inputs["subjects"],p.rows.numpy()))
    train, fit, tune, held=[gate.previous.take_rows(torch,p,ids,f[k]) for k in ROLES]
    device=torch.device("cuda:0")
    y=p.y.to(device)
    seed=42+n
    torch.manual_seed(seed)
    base=trainer.original.Neighbor3DLogits(4,k=20).to(device)
    geometry=p.geom.to(device)

    def geo_batch(ix):
        return geometry[p.query[ix].to(device,dtype=torch.int64)],geometry[p.near[ix].to(device,dtype=torch.int64)]

    base=fit_stage(trainer,folder,"dmri",base,geo_batch,y,train,20,seed,binding+f"/{n}/dmri")
    with torch.inference_mode():
        logits=torch.cat([base(*geo_batch(ix)) for ix in trainer.index_batches(torch.arange(len(y)))])
    logits=logits.clone()
    del geometry
    torch.cuda.empty_cache()
    split=[i.to(device) for i in (fit,tune,held)]
    z=[logits[i].cpu().numpy() for i in split]
    xyz,wave,edges=p.xyz.to(device),p.wave.to(device),p.pair.to(device)
    old=softmax(z[-1],axis=1)
    predicts={"dmri":old}
    raw_y=p.y.numpy()
    target_train, target_tune, target_held=[raw_y[i.numpy()] for i in (fit,tune,held)]
    temperature=gate.previous.temperature(z[0],target_train)
    support=gate.train_support(p,train)
    bold_support=[gate.support_probabilities(support,p,i) for i in (fit,tune,held)]
    diag={}
    for mode,prefix in (("zero","original_zero"),("real","original_evidence")):
        torch.manual_seed(seed)
        net=fusion.evidence(trainer,base).to(device)

        def aux_batch(idx):
            j=idx.to(device)
            signal=wave[edges[j].long()]
            return logits[j],xyz[j],signal if mode=="real" else torch.zeros_like(signal)

        net=fit_stage(trainer,folder,prefix,net,aux_batch,y,train,30,seed,binding+f"/{n}/{prefix}")
        with torch.inference_mode():
            proposal=[torch.cat([net.forward_cached(*aux_batch(batch)).cpu() for batch in trainer.index_batches(i)]).numpy()
                      for i in (fit,tune,held)]
        chosen_support=bold_support if mode=="real" else [None]*3
        features=[gate.features(a,b,temperature,s) for a,b,s in zip(z,proposal,chosen_support)]
        x, before, after, _=features[0]
        changed=before!=after
        utility=np.where(after==target_train,1,np.where(before==target_train,2,0))
        meta,scaler,training=accuracy.train_gate(torch,x[changed],utility[changed],seed)
        xt, bt, at, _=features[1]
        score=accuracy.score_gate(torch,meta,scaler,xt,bt,at)
        threshold=accuracy.pick_threshold(score,(at==target_tune).astype(int)-(bt==target_tune).astype(int))
        xh,bh,ah,_=features[2]
        accepted=(bh!=ah)&(accuracy.score_gate(torch,meta,scaler,xh,bh,ah)>threshold["threshold"])
        predicts[prefix]=softmax(proposal[2],axis=1)
        predicts[mode+"_gate"]=np.where(accepted[:,None],predicts[prefix],old)
        assert np.isfinite(predicts[mode+"_gate"]).all()
        trainer.atomic_pt(folder/f"{mode}_gate.pt",dict(model=meta.state_dict(),mean=scaler.mean_.tolist(),
                              std=scaler.scale_.tolist(),temperature=temperature,policy=threshold))
        diag[mode]=dict(accepted=int(accepted.sum()),tuning=threshold,training=training,
                        oracle_correctable=int(((bh!=target_held)&(ah==target_held)).sum()))
    group=p.subject[held].numpy()
    rows=p.rows[held].numpy()
    file=folder/"held_out.npz"
    temp=file.with_suffix(".tmp.npz")
    np.savez_compressed(temp,subject=group,rows=rows,labels=target_held,**predicts)
    temp.replace(file)
    metrics={m:gate.metric(target_held,predicts[m],group,old.argmax(1)) for m in ARMS}
    endpoints={region:{m:endpoint_metric(target_held,predicts[m],bit) for m in ARMS}
               for region,bit in ENDS.items()}
    save(folder/"metrics.json",dict(binding=binding,fold=n,rows=len(rows),subjects=40,
          prediction_sha256=digest(file),models=metrics,ends=endpoints,diagnostics=diag,
          max_torch_mib=torch.cuda.max_memory_allocated()/2**20))


def summarize(run, binding):
    paths=sorted(run.glob("fold_*/metrics.json"))
    rows=[read(p) for p in paths]
    assert all(a["binding"]==binding for a in rows)
    n=len(rows)
    result=dict(complete=n==5,folds=rows,summary={})
    if n:
        fields=("accuracy","macro_f1","balanced_accuracy","macro_auc")
        for region in ("four_class",*ENDS):
            result["summary"][region]={}
            for m in ARMS:
                vals=[f["models"][m] if region=="four_class" else f["ends"][region][m] for f in rows]
                subset=fields if region=="four_class" else ("accuracy","recall","f1")
                scores={k:dict(mean=float(np.mean([x[k] for x in vals])),
                            sd=float(np.std([x[k] for x in vals],ddof=1)) if n>1 else None) for k in subset}
                counts=("corrected","spoiled") if region=="four_class" else ("fp","fn")
                result["summary"][region][m]=dict(**scores,**{k:sum(x[k] for x in vals) for k in counts})
    if n==5:
        result["paired_accuracy"]={}
        groups={k:[] for k in ("four_class",*ENDS)}
        seen=set()
        denom=[]
        rng=np.random.default_rng(20261203)
        for p,f in zip(paths,rows):
            file=p.parent/"held_out.npz"
            assert f["prediction_sha256"]==digest(file)
            with np.load(file,allow_pickle=False) as z:
                u,index=np.unique(z["subject"],return_inverse=True)
                assert len(u)==40 and not (seen&set(u))
                seen.update(u)
                all_y=z["labels"]
                pred=[z[m].argmax(1) for m in ARMS]
            denom.append(np.bincount(index,minlength=40))
            for name,bit in (("four_class",3),*ENDS.items()):
                correct=[np.bincount(index[(a&bit)==(all_y&bit)],minlength=40) for a in pred]
                groups[name].append(np.stack(correct))
        denom=np.stack(denom)
        assert len(seen)==200 and denom.sum()==1018287
        draws=rng.integers(40,size=(10000,5,40))
        fi=np.arange(5)[None,:,None]
        for name,values in groups.items():
            matrix=np.stack(values)
            paired={}
            for model in ("dmri","original_evidence","zero_gate"):
                delta=matrix[:,-1,:]-matrix[:,ARMS.index(model),:]
                effect=float(delta.sum()/denom.sum())
                interval=np.quantile(delta[fi,draws].sum((1,2))/denom[fi,draws].sum((1,2)),[.025,.975])
                paired[model]=dict(pooled_gain=effect,ci95=interval.tolist(),
                            above_one_pp=effect>=.01,lower_bound_above_one_pp=bool(interval[0]>=.01))
            result["paired_accuracy"][name]=paired
    path=run/"comparison_summary.json"
    save(path,result)
    if n==5:
        save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,binding=binding,summary_sha256=digest(path)))
    return n


def controller(run):
    plan,binding=configure(run,Path(__file__))
    accuracy.preflight(run,binding)
    prepare(run,plan,binding,status)
    todo=[n for n in range(1,6) if not (run/f"fold_{n}/metrics.json").exists()]
    active={}
    failures=[]
    def on_stop(signum,_):
        for w in active.values():
            w[0].terminate()
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,on_stop)
    with (gpu.LOCKS/"train200_project.lock").open("a") as project:
        status(run,"waiting_for_project_gpu_lock",queued=todo)
        fcntl.flock(project,fcntl.LOCK_EX)
        while todo or active:
            for i,(p,lock,log,n) in list(active.items()):
                code=p.poll()
                if code is not None:
                    lock.close(); log.close(); del active[i]
                    if code:
                        failures.append(dict(fold=n,exit=code))
            for i,uuid,free in gpu.inventory():
                if failures or not todo or i in active or free<gpu.MIN_FREE_MIB:
                    continue
                lock=(gpu.LOCKS/(uuid+".lock")).open("a")
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    continue
                devices={k:(u,v) for k,u,v in gpu.inventory()}
                booked={devices[k][0] for k in active}
                if devices[i][1]<gpu.MIN_FREE_MIB or len(booked|gpu.owned_devices()|{uuid})>2:
                    lock.close()
                    continue
                n=todo.pop(0)
                log=(run/f"fold_{n}.log").open("a")
                p=subprocess.Popen([sys.executable,"-u",__file__,str(run),"--worker",str(n),uuid],
                                   stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                active[i]=(p,lock,log,n)
            completed=summarize(run,binding)
            status(run,"training" if active else "waiting_for_GPU",completed_folds=completed,pending=todo,
                   active={i:dict(pid=a[0].pid,fold=a[3]) for i,a in active.items()},failures=failures)
            if failures and not active:
                raise RuntimeError(failures)
            if todo or active:
                time.sleep(25)
        assert summarize(run,binding)==5
        status(run,"complete",completed_folds=5)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("--worker",nargs=2)
    args=cli.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    if args.worker:
        work(args.run,int(args.worker[0]),args.worker[1])
    else:
        with (args.run/"controller.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                controller(args.run)
            except Exception:
                status(args.run,"failed",error=traceback.format_exc())
                raise
