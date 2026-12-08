"""One fixed subject fold: fresh geometry backbone, then frozen geometry + endpoints."""
import os
os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMPY_MADVISE_HUGEPAGE='0')
import ctypes
ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
from pathlib import Path
import sys, json, time, hashlib, argparse, subprocess, fcntl, copy, datetime, signal
import numpy as np
import h5py
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from utils.model import Neighbor3DLogits, FrozenNeiEpOnly


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8 * 1024 ** 2), b''): h.update(b)
    return h.hexdigest()


def seed(n):
    np.random.seed(n); torch.manual_seed(n)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(n)


def signature(path):
    p = Path(path); st = p.stat()
    return dict(path=str(p.resolve()), size=st.st_size, mtime_ns=st.st_mtime_ns)


def prepare(root, run):
    paths = sorted((root / 'h5').glob('*.h5')); assert len(paths) == 142
    signatures = [signature(p) for p in paths]
    fingerprint = hashlib.sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest()
    tr, va = list(KFold(5, shuffle=True, random_state=42).split(paths))[0]
    train = [paths[i].name.split('_')[0] for i in tr]; val = [paths[i].name.split('_')[0] for i in va]
    assert not set(train) & set(val)
    split = dict(seed=42, fold=1, subjects=142, train_subjects=train, validation_subjects=val,
                 source_fingerprint=fingerprint, input_signatures=signatures,
                 evaluation='Validation used for selection; not an independent final test')
    if (run / 'split.json').exists(): assert json.loads((run/'split.json').read_text()) == split
    save(run / 'split.json', split)
    for number, path in enumerate(paths, 1):
        sid = path.name.split('_')[0]; d = run / 'cache' / sid; d.mkdir(parents=True, exist_ok=True)
        marker = d / 'manifest.json'
        if marker.exists():
            assert json.loads(marker.read_text())['source'] == signature(path)
            continue
        save(run / 'status.json', dict(phase='preparing_geometry_cache', subject=sid, number=number, total=142, gpus=0))
        with h5py.File(path, 'r') as f:
            names = [x.decode() if isinstance(x,bytes) else str(x) for x in f['label_names'][:]]
            assert names == ['face','hand','leg','trunk']
            arrays = dict(xyz=f['features'][:].astype(np.float32), neighbors=f['neighbor_indices'][:].astype(np.int32),
                          labels=f['labels'][:].astype(np.int64), source_ids=f['source_streamline_indices'][:])
            n = len(arrays['labels']); assert arrays['xyz'].shape == (n,25,3) and arrays['neighbors'].shape == (n,20)
            assert np.isfinite(arrays['xyz']).all()
        checks = {}
        for key, a in arrays.items():
            p = d / (key + '.npy'); tmp = p.with_suffix('.tmp')
            with tmp.open('wb') as out: np.save(out, a, allow_pickle=False)
            tmp.replace(p); checks[key] = sha(p)
        production = json.loads((root/'training'/sid/'manifest.json').read_text())
        save(marker, dict(source=signature(path), rows=n, cache_sha256=checks,
                          production_h5_sha256=production['h5_sha256'], class_counts=np.bincount(arrays['labels'],minlength=4).tolist()))
        print('GEOMETRY_CACHE', number,142,sid,n,flush=True)
    return split


class Pool:
    def __init__(self, run, ids, use_logits=False):
        self.subjects=[]; self.ids=ids
        for sid in ids:
            d=run/'cache'/sid
            item={k:np.load(d/(k+'.npy'),mmap_mode='r') for k in ['xyz','labels','neighbors']}
            if use_logits: item['logits']=np.load(run/'frozen_logits'/ (sid+'.npy'),mmap_mode='r')
            self.subjects.append(item)
        self.offsets=np.r_[0,np.cumsum([len(s['labels']) for s in self.subjects])]
        self.length=int(self.offsets[-1]); self.use_logits=use_logits

    def batches(self, batch, shuffle, random_seed, limit=None):
        order=np.arange(self.length,dtype=np.int32);rng=np.random.default_rng(random_seed)
        if shuffle:rng.shuffle(order)
        if limit is not None:order=order[:limit]
        for start in range(0,len(order),batch):
            ix=order[start:start+batch]
            if len(ix)==1 and start:continue
            if len(order)-start-batch==1:ix=order[start:]
            owners=np.searchsorted(self.offsets[1:],ix,side='right');b=len(ix)
            ep=np.empty((b,6),np.float32); y=np.empty(b,np.int64)
            if self.use_logits:z=np.empty((b,4),np.float32)
            else:tgt=np.empty((b,3,25),np.float32);nei=np.empty((b,20,3,25),np.float32)
            for owner in np.unique(owners):
                pos=np.flatnonzero(owners==owner);rows=ix[pos]-self.offsets[owner];s=self.subjects[owner]
                xyz=s['xyz'][rows];ep[pos]=xyz[:,[0,-1],:].reshape(-1,6);y[pos]=s['labels'][rows]
                if self.use_logits:z[pos]=s['logits'][rows]
                else:tgt[pos]=xyz.transpose(0,2,1);nei[pos]=s['xyz'][s['neighbors'][rows]].transpose(0,1,3,2)
            yield ((z,ep,y) if self.use_logits else (tgt,nei,ep,y))


def endpoint_logits(model, z, ep):return z+model.bias(model.ep_enc(ep))


def evaluate(model,pool,device,weights,batch,limit=None):
    model.eval(); conf=np.zeros((4,4),np.int64); scores=[]; truths=[]; loss_total=0.;denom=0.
    with torch.inference_mode():
        for arrays in pool.batches(batch,False,42,limit):
            tensors=[torch.from_numpy(np.asarray(x)).to(device) for x in arrays]
            if pool.use_logits:z,ep,y=tensors;out=endpoint_logits(model,z,ep)
            else:tgt,nei,ep,y=tensors;out=model(tgt,nei)
            assert torch.isfinite(out).all()
            loss_total+=float(F.cross_entropy(out,y,weight=weights,reduction='sum'));denom+=float(weights[y].sum())
            truth=y.cpu().numpy();pred=out.argmax(1).cpu().numpy();conf+=np.bincount(truth*4+pred,minlength=16).reshape(4,4)
            scores.append(out.softmax(1).cpu().numpy());truths.append(truth)
    y=np.concatenate(truths);prob=np.concatenate(scores);support=conf.sum(1);predicted=conf.sum(0);tp=conf.diagonal()
    f1=np.divide(2*tp,support+predicted,out=np.zeros(4),where=support+predicted>0)
    auc=[float(roc_auc_score(y==c,prob[:,c])) if np.any(y==c) and np.any(y!=c) else None for c in range(4)]
    return dict(samples=int(conf.sum()),loss=loss_total/denom,accuracy=float(tp.sum()/conf.sum()),weighted_f1=float(np.dot(support,f1)/support.sum()),
                macro_f1=float(f1.mean()),per_class_f1=f1.tolist(),per_class_auc=auc,macro_auc=float(np.mean([x for x in auc if x is not None])),
                per_class_precision=np.divide(tp,predicted,out=np.zeros(4),where=predicted>0).tolist(),
                per_class_recall=np.divide(tp,support,out=np.zeros(4),where=support>0).tolist(),
                class_totals=support.tolist(),correct_by_class=tp.tolist(),confusion=conf.tolist())


def train_stage(stage,model,train,val,device,weights,run,epochs,fingerprint):
    d=run/stage;d.mkdir(exist_ok=True);resume=d/'latest_resume.pth';history=[];best=None;bad=0;start=1
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{'params':[p for p in params if p.ndim>=2],'weight_decay':1e-3},
                           {'params':[p for p in params if p.ndim<2],'weight_decay':0}],lr=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    if resume.exists():
        saved=torch.load(resume,map_location=device,weights_only=False);assert saved['fingerprint']==fingerprint
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        history=saved['history'];best=saved['best'];bad=saved['bad'];start=saved['epoch']+1
        if saved.get('stopped'): start=epochs+1
    for epoch in range(start,epochs+1):
        seed(42000+(1000 if stage=='endpoint' else 0)+epoch);model.train();began=time.time();total_loss=0.;steps=0
        save(run/'status.json',dict(phase='training_'+stage,epoch=epoch,max_epochs=epochs,fold=int(json.loads((run/'split.json').read_text())['fold']),train_subjects=len(train.ids),validation_subjects=len(val.ids),gpus=1))
        for arrays in train.batches(512,True,42000+epoch):
            tensors=[torch.from_numpy(np.asarray(x)).to(device) for x in arrays]
            if train.use_logits:z,ep,y=tensors;out=endpoint_logits(model,z,ep)
            else:tgt,nei,ep,y=tensors;out=model(tgt,nei)
            loss=F.cross_entropy(out,y,weight=weights);assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();total_loss+=float(loss.detach());steps+=1
            if steps%1000==0:
                save(run/'status.json',dict(phase='training_'+stage,epoch=epoch,batch=steps,mean_training_loss=total_loss/steps,gpus=1))
                print(stage,'epoch',epoch,'batch',steps,'loss',total_loss/steps,flush=True)
        save(run/'status.json',dict(phase='validation_'+stage,epoch=epoch,gpus=1))
        validation=evaluate(model,val,device,weights,2048)
        # Same final model and eval mode. Full train evaluation every5 epochs; a fixed subset otherwise.
        training=evaluate(model,train,device,weights,2048,None if epoch%5==0 else 100000)
        record=dict(epoch=epoch,training_eval=training,training_eval_full=epoch%5==0,validation=validation,
                    training_online_loss=total_loss/max(steps,1),seconds=time.time()-began)
        history.append(record)
        if best is None or validation['weighted_f1']>best['weighted_f1']:
            best=dict(epoch=epoch,**validation);temp=d/'best.tmp';torch.save(model.state_dict(),temp);temp.replace(d/'best.pth');bad=0
        else:bad+=1
        scheduler.step();save(d/'metrics.json',dict(class_order=['face','hand','leg','trunk'],history=history,best=best))
        stopped=False  # Fixed 30-epoch schedule: no early stopping
        temp=d/'resume.tmp';torch.save(dict(fingerprint=fingerprint,epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
                          scheduler=scheduler.state_dict(),history=history,best=best,bad=bad,stopped=stopped),temp);temp.replace(resume)
        print('EPOCH_COMPLETE',stage,epoch,json.dumps(validation),flush=True)
        if stopped:break
    model.load_state_dict(torch.load(d/'best.pth',map_location=device,weights_only=True));model.eval()
    return best


def frozen_cache(base,run,ids,device,binding):
    d=run/'frozen_logits';d.mkdir(exist_ok=True);base.eval()
    for sid in ids:
        target=d/(sid+'.npy');mark=d/(sid+'.json');source=json.loads((run/'cache'/sid/'manifest.json').read_text())
        bound=dict(base_sha256=binding,geometry_sha256=source['cache_sha256'],source=source['source'],dtype='float32',rows=source['rows'])
        if mark.exists():
            old=json.loads(mark.read_text());assert all(old[k]==v for k,v in bound.items());assert sha(target)==old['sha256'];continue
        pool=Pool(run,[sid]);tmp=target.with_suffix('.tmp.npy');arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(pool.length,4));offset=0
        with torch.inference_mode():
            for arrays in pool.batches(2048,False,42):
                tgt,nei,ep,y=[torch.from_numpy(np.asarray(x)).to(device) for x in arrays]
                z=base(tgt,nei).cpu().numpy();assert np.isfinite(z).all();arr[offset:offset+len(z)]=z;offset+=len(z)
        assert offset==pool.length;arr.flush()
        # Independent batch partition and original row IDs verify cache alignment and float32 values.
        arrays=next(pool.batches(64,False,42));tgt,nei,ep,y=[torch.from_numpy(np.asarray(x)).to(device) for x in arrays]
        with torch.inference_mode():check=base(tgt,nei).cpu().numpy()
        diff=float(np.max(np.abs(arr[:len(check)]-check)));assert np.allclose(arr[:len(check)],check,atol=1e-4,rtol=1e-4),diff
        del arr;tmp.replace(target);save(mark,dict(bound,sha256=sha(target),max_recompute_error=diff))
        print('FROZEN_LOGITS',sid,source['rows'],'verified_max_diff',diff,flush=True)


def worker(root,run,config):
    assert torch.cuda.is_available(),'GPU required for full training';torch.set_num_threads(4);device=torch.device('cuda:0')
    split=json.loads((run/'split.json').read_text());ids=split['train_subjects'];val_ids=split['validation_subjects']
    counts=np.sum([json.loads((run/'cache'/s/'manifest.json').read_text())['class_counts'] for s in ids],axis=0)
    assert (counts>0).all();weights=torch.tensor(counts.sum()/(4*counts),dtype=torch.float32,device=device)
    fp=hashlib.sha256(json.dumps(dict(config=config,split=split),sort_keys=True).encode()).hexdigest()
    seed(42);base=Neighbor3DLogits(4,20).to(device)
    if not (run/'geometry/COMPLETE.json').exists():
        result=train_stage('geometry',base,Pool(run,ids),Pool(run,val_ids),device,weights,run,config['base_epochs'],fp)
        save(run/'geometry/COMPLETE.json',result)
    base.load_state_dict(torch.load(run/'geometry/best.pth',map_location=device,weights_only=True));base.eval()
    save(run/'status.json',dict(phase='caching_frozen_geometry_logits',gpus=1))
    frozen_cache(base,run,ids+val_ids,device,sha(run/'geometry/best.pth'))
    seed(43);model=FrozenNeiEpOnly(4,base).to(device);base_snapshot={k:v.detach().cpu().clone() for k,v in model.frozen.state_dict().items()}
    result=train_stage('endpoint',model,Pool(run,ids,True),Pool(run,val_ids,True),device,weights,run,config['endpoint_epochs'],fp)
    assert all(torch.equal(v,model.frozen.state_dict()[k].cpu()) for k,v in base_snapshot.items())
    a=json.loads((run/'geometry/COMPLETE.json').read_text());save(run/'comparison.json',dict(geometry=a,endpoint=result,
                     delta_weighted_f1=result['weighted_f1']-a['weighted_f1'],class_order=['face','hand','leg','trunk']))
    save(run/'status.json',dict(phase='complete',geometry_best=a,endpoint_best=result,gpus=0))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--worker',action='store_true');a=p.parse_args()
    run=Path(a.run);root=Path('/data01/zixi/ISBI/result/chcp144_msmt_wm3mm_20261103');config=json.loads((run/'config.json').read_text())
    if a.worker:worker(root,run,config);return
    lock=(run/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare(root,run)
    while True:
        query=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        inventory=[]
        for line in query.stdout.splitlines():
            i,uuid,used,free,util=[x.strip() for x in line.split(',')];inventory.append(dict(index=int(i),uuid=uuid,used=int(used),free=int(free),util=int(util)))
        for gpu in inventory:
            if gpu['used']>=2048 or gpu['free']<8192 or gpu['util']>10:continue
            locks=Path('/data01/zixi/ISBI/code/.gpu_locks');locks.mkdir(exist_ok=True);gpu_lock=(locks/(gpu['uuid']+'.lock')).open('a')
            try:fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:gpu_lock.close();continue
            with (run/'worker.log').open('ab',buffering=0) as log:
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--run',str(run),'--worker'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu['index'])))
                save(run/'launch_worker.json',dict(pid=child.pid,gpu=gpu['index'],started_beijing=str(datetime.datetime.now())))
                def terminate_worker(signum, frame):
                    if child.poll() is None: child.terminate()
                    raise SystemExit(128+signum)
                signal.signal(signal.SIGTERM,terminate_worker)
                signal.signal(signal.SIGINT,terminate_worker)
                try:code=child.wait()
                except BaseException:child.terminate();child.wait();raise
            gpu_lock.close()
            if code:save(run/'status.json',dict(phase='worker_failed',exit_code=code));raise SystemExit(code)
            return
        save(run/'status.json',dict(phase='waiting_for_idle_gpu',gpu_inventory=inventory,max_gpus=1,updated_beijing=str(datetime.datetime.now())))
        print('WAITING_FOR_IDLE_GPU',flush=True);time.sleep(60)


if __name__=='__main__':main()
