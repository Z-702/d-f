"""Matched142-subject fold: full paper auxiliary pathway versus historical evidence fusion."""
import os
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMPY_MADVISE_HUGEPAGE='0')
import ctypes
ctypes.CDLL(None).prctl(41,1,0,0,0)
from pathlib import Path
import argparse,json,time,hashlib,subprocess,fcntl,signal,datetime
import numpy as np
import h5py
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from utils.model import Neighbor3DLogits,FrozenNeiFusedAuxMod
from novel_fusion_batch2_models import FrozenNeiDirichletEvidence


def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def seed(n):
    np.random.seed(n);torch.manual_seed(n)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(n)


class PaperCached(FrozenNeiFusedAuxMod):
    def forward_cached(self,z,ep,bold):
        return z+self.bias(self.fusion(torch.cat([self.ep_enc(ep),self.fmri_enc(bold)],1)))


class EvidenceCached(FrozenNeiDirichletEvidence):
    def forward_cached(self,z,ep,bold):
        features=torch.cat([self.endpoint(ep),self.fmri(bold)],dim=1)
        evidence=F.softplus(self.evidence_head(features));alpha=evidence+1.;self._alpha=alpha
        lp=alpha.log()-alpha.sum(dim=1,keepdim=True).log();centered=lp-lp.mean(dim=1,keepdim=True)
        strength=evidence.sum(dim=1,keepdim=True);prior=self.log_prior_strength.exp().clamp(.1,100.)
        reliability=strength/(strength+alpha.shape[1]*prior)
        correction=reliability*self.max_correction*torch.tanh(centered/self.max_correction)
        self.last_correction=correction.detach()
        return z+correction


def model_for(method,base):
    return PaperCached(4,base) if method=='paper_direct_sum' else EvidenceCached(4,base)


def prepare(run,cfg):
    root=Path(cfg['data_root']);b=Path(cfg['source_B_run']);split=json.loads((run/'split.json').read_text())
    assert json.loads((b/'split.json').read_text())==split
    paths=sorted((root/'h5').glob('*.h5'));assert len(paths)==142
    base_hash=sha(b/'geometry/best.pth');proofs={}
    for number,p in enumerate(paths,1):
        sid=p.name.split('_')[0];d=run/'signal_cache'/sid;d.mkdir(parents=True,exist_ok=True)
        geom=json.loads((b/'cache'/sid/'manifest.json').read_text());logit=json.loads((b/'frozen_logits'/(sid+'.json')).read_text());st=p.stat()
        assert geom['source']==dict(path=str(p.resolve()),size=st.st_size,mtime_ns=st.st_mtime_ns)
        assert logit['base_sha256']==base_hash and logit['geometry_sha256']==geom['cache_sha256'] and logit['rows']==geom['rows']
        assert sha(b/'frozen_logits'/(sid+'.npy'))==logit['sha256']
        marker=d/'manifest.json'
        binding=dict(source=geom['source'],source_ids_sha256=geom['cache_sha256']['source_ids'],rows=geom['rows'],base_sha256=base_hash)
        if marker.exists():
            previous=json.loads(marker.read_text());assert all(previous[k]==v for k,v in binding.items());proofs[sid]=sha(marker);continue
        save(run/'status.json',dict(phase='preparing_lossless_BOLD_cache',subject=sid,number=number,total=142,gpus=0))
        with h5py.File(p,'r') as f:
            assert f['endpoint_fmri_timeseries'].shape==(geom['rows'],2,288) and f['endpoint_fmri_timeseries'].dtype==np.float16
            assert np.array_equal(f['source_streamline_indices'][:],np.load(b/'cache'/sid/'source_ids.npy'))
            signals=f['endpoint_fmri_timeseries'][:]
        rows=np.ascontiguousarray(signals.reshape(-1,288));keys=rows.view(np.dtype((np.void,576))).ravel()
        _,first,inverse=np.unique(keys,return_index=True,return_inverse=True);table=rows[first].copy();index=inverse.reshape(-1,2).astype(np.int32)
        for start in range(0,len(signals),4096):
            assert table[index[start:start+4096]].tobytes()==signals[start:start+4096].tobytes()
        for name,a in [('table',table),('index',index)]:
            q=d/(name+'.tmp')
            with q.open('wb') as out:np.save(out,a,allow_pickle=False)
            q.replace(d/(name+'.npy'))
        save(marker,dict(binding,bitwise_verified=True,table_sha256=sha(d/'table.npy'),index_sha256=sha(d/'index.npy'),
                         unique_signals=len(table),logits_sha256=logit['sha256']))
        proofs[sid]=sha(marker);print('BOLD_CACHE',number,142,sid,'rows',len(signals),'unique',len(table),flush=True)
    save(run/'inputs_ready.json',dict(complete=True,subjects=142,base_sha256=base_hash,signal_manifests_sha256=proofs,source_B_run=str(b)))


class Pool:
    def __init__(self,run,ids,cfg):
        b=Path(cfg['source_B_run']);self.subjects=[];self.ids=ids
        for sid in ids:
            g=b/'cache'/sid;d=run/'signal_cache'/sid
            s={k:np.load(g/(k+'.npy'),mmap_mode='r') for k in ['xyz','labels']}
            s['z']=np.load(b/'frozen_logits'/(sid+'.npy'),mmap_mode='r')
            s['table']=np.load(d/'table.npy',mmap_mode='r');s['index']=np.load(d/'index.npy',mmap_mode='r');self.subjects.append(s)
        self.offsets=np.r_[0,np.cumsum([len(s['labels']) for s in self.subjects])];self.length=int(self.offsets[-1])

    def batches(self,batch,shuffle,random_seed,limit=None):
        rng=np.random.default_rng(random_seed)
        if limit is not None and limit<self.length:
            # Uniform fixed training diagnostic across the complete training pool.
            order=np.sort(rng.choice(self.length,limit,replace=False)).astype(np.int32)
        else:order=np.arange(self.length,dtype=np.int32)
        if shuffle:rng.shuffle(order)
        for start in range(0,len(order),batch):
            ix=order[start:start+batch]
            if len(ix)==1 and start:continue
            if len(order)-start-batch==1:ix=order[start:]
            owners=np.searchsorted(self.offsets[1:],ix,side='right');n=len(ix)
            z=np.empty((n,4),np.float32);ep=np.empty((n,6),np.float32);bold=np.empty((n,2,288),np.float32);y=np.empty(n,np.int64)
            for owner in np.unique(owners):
                pos=np.flatnonzero(owners==owner);rows=ix[pos]-self.offsets[owner];s=self.subjects[owner]
                z[pos]=s['z'][rows];ep[pos,:3]=s['xyz'][:,0,:][rows];ep[pos,3:]=s['xyz'][:,-1,:][rows]
                bold[pos]=s['table'][s['index'][rows]];y[pos]=s['labels'][rows]
            yield z,ep,bold,y


def evaluate(model,pool,device,weights,cfg,limit=None):
    model.eval();matrix=np.zeros((4,4),np.int64);truths=[];probs=[];loss_sum=0.;denom=0.
    with torch.inference_mode():
        for arrays in pool.batches(cfg['validation_batch_size'],False,4242,limit):
            z,ep,bold,y=[torch.from_numpy(x).to(device) for x in arrays];out=model.forward_cached(z,ep,bold)
            assert torch.isfinite(out).all();loss_sum+=float(F.cross_entropy(out,y,weight=weights,reduction='sum'));denom+=float(weights[y].sum())
            t=y.cpu().numpy();pred=out.argmax(1).cpu().numpy();matrix+=np.bincount(t*4+pred,minlength=16).reshape(4,4)
            truths.append(t);probs.append(out.softmax(1).cpu().numpy())
    truth=np.concatenate(truths);prob=np.concatenate(probs);support=matrix.sum(1);predicted=matrix.sum(0);tp=matrix.diagonal()
    f1=np.divide(2*tp,support+predicted,out=np.zeros(4),where=support+predicted>0)
    auc=[float(roc_auc_score(truth==c,prob[:,c])) if np.any(truth==c) and np.any(truth!=c) else None for c in range(4)]
    return dict(samples=int(support.sum()),accuracy=float(tp.sum()/support.sum()),weighted_f1=float(np.dot(f1,support)/support.sum()),macro_f1=float(f1.mean()),
       loss=loss_sum/denom,per_class_f1=f1.tolist(),per_class_precision=np.divide(tp,predicted,out=np.zeros(4),where=predicted>0).tolist(),
       per_class_recall=np.divide(tp,support,out=np.zeros(4),where=support>0).tolist(),per_class_auc=auc,
       macro_auc=float(np.mean([x for x in auc if x is not None])),class_totals=support.tolist(),correct_by_class=tp.tolist(),confusion=matrix.tolist())


def validate_gpu_cache(base,run,cfg,device):
    """Compare cache against the actual training GPU/backend before optimization."""
    b=Path(cfg['source_B_run']);split=json.loads((run/'split.json').read_text());base.eval();worst=0.;checked=0
    for sid in split['train_subjects']+split['validation_subjects']:
        g=b/'cache'/sid;x=np.load(g/'xyz.npy',mmap_mode='r');nei=np.load(g/'neighbors.npy',mmap_mode='r')
        cache=np.load(b/'frozen_logits'/(sid+'.npy'),mmap_mode='r');n=len(x)
        rows=np.unique(np.r_[np.arange(min(32,n)),np.arange(max(0,n//2-16),min(n,n//2+16)),np.arange(max(0,n-32),n)])
        target=torch.from_numpy(x[rows].transpose(0,2,1).copy()).to(device)
        neighbors=torch.from_numpy(x[nei[rows]].transpose(0,1,3,2).copy()).to(device)
        with torch.inference_mode():fresh=base(target,neighbors).cpu().numpy()
        reference=cache[rows];error=float(np.max(np.abs(fresh-reference)));worst=max(worst,error);checked+=len(rows)
        assert np.allclose(fresh,reference,atol=1e-4,rtol=1e-4),(sid,error,'GPU cache validation failed')
    return dict(passed=True,subjects=len(split['train_subjects'])+len(split['validation_subjects']),rows=checked,max_absolute_error=worst,gpu=torch.cuda.get_device_name(0),
                torch_version=torch.__version__,cudnn_version=torch.backends.cudnn.version(),
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)


def train(run,method,cfg,allow_cpu=False,epoch_limit=None):
    device=torch.device('cpu' if allow_cpu else 'cuda:0');assert allow_cpu or torch.cuda.is_available()
    if not allow_cpu and cfg.get('cuda_memory_fraction') is not None:
        torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fraction'],0)
    torch.set_num_threads(4);split=json.loads((run/'split.json').read_text());b=Path(cfg['source_B_run']);d=run/method;d.mkdir(exist_ok=True)
    seed(cfg['seed']);base=Neighbor3DLogits(4,20);base.load_state_dict(torch.load(b/'geometry/best.pth',map_location='cpu',weights_only=True))
    model=model_for(method,base).to(device);frozen={k:v.detach().cpu().clone() for k,v in base.state_dict().items()}
    if not allow_cpu:
        torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
        save(d/'status.json',dict(phase='checking_frozen_logits_on_actual_GPU',method=method))
        save(d/'gpu_cache_validation.json',validate_gpu_cache(base,run,cfg,device))
    train_pool=Pool(run,split['train_subjects'],cfg);val_pool=Pool(run,split['validation_subjects'],cfg)
    counts=np.sum([json.loads((b/'cache'/sid/'manifest.json').read_text())['class_counts'] for sid in split['train_subjects']],axis=0)
    weights=torch.tensor(counts.sum()/(4*counts),dtype=torch.float32,device=device)
    parameters=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=[p for p in parameters if p.ndim>=2],weight_decay=cfg['weight_decay']),
                          dict(params=[p for p in parameters if p.ndim<2],weight_decay=0.)],lr=cfg['learning_rate'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'])
    fingerprint=hashlib.sha256(json.dumps(dict(config=cfg,split=split,inputs=json.loads((run/'inputs_ready.json').read_text()),method=method),sort_keys=True).encode()).hexdigest()
    history=[];best=None;bad=0;start=1;resume=d/'latest_resume.pth'
    if resume.exists():
        x=torch.load(resume,map_location=device,weights_only=False);assert x['fingerprint']==fingerprint
        model.load_state_dict(x['model']);opt.load_state_dict(x['optimizer']);scheduler.load_state_dict(x['scheduler'])
        history=x['history'];best=x['best'];bad=x['bad'];start=x['epoch']+1
        if x['stopped']:start=cfg['epochs']+1
    for epoch in range(start,(epoch_limit or cfg['epochs'])+1):
        seed(cfg['seed']+epoch);model.train();began=time.time();steps=0;loss_sum=0.;cls_sum=0.;aux_sum=0.
        save(d/'status.json',dict(phase='training',epoch=epoch,max_epochs=cfg['epochs'],method=method))
        for arrays in train_pool.batches(cfg['batch_size'],True,cfg['seed']+epoch):
            z,ep,bold,y=[torch.from_numpy(x).to(device) for x in arrays];out=model.forward_cached(z,ep,bold)
            cls=F.cross_entropy(out,y,weight=weights);aux=model.auxiliary_loss(y) if method=='dirichlet_evidence' else torch.zeros((),device=device)
            loss=cls+cfg['auxiliary_evidence_loss_weight']*aux;assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(parameters,cfg['gradient_clip_norm']);opt.step()
            steps+=1;loss_sum+=float(loss.detach());cls_sum+=float(cls.detach());aux_sum+=float(aux.detach())
            if steps%1000==0:
                save(d/'status.json',dict(phase='training',epoch=epoch,batch=steps,loss=loss_sum/steps,method=method))
                print(method,'epoch',epoch,'batch',steps,'loss',loss_sum/steps,flush=True)
        save(d/'status.json',dict(phase='validation',epoch=epoch,method=method))
        validation=evaluate(model,val_pool,device,weights,cfg)
        full=epoch%cfg['full_training_eval_every']==0
        training=evaluate(model,train_pool,device,weights,cfg,None if full else cfg['training_eval_sample'])
        record=dict(epoch=epoch,validation=validation,training_eval=training,training_eval_full=full,
                    online_mean_loss=loss_sum/steps,online_classification_loss=cls_sum/steps,online_evidence_loss=aux_sum/steps,seconds=time.time()-began)
        history.append(record)
        if best is None or validation['weighted_f1']>best['weighted_f1']:
            best=dict(epoch=epoch,**validation);bad=0;tmp=d/'best.tmp';torch.save(model.state_dict(),tmp);tmp.replace(d/'best.pth')
        else:bad+=1
        scheduler.step();stopped=False  # Fixed 20-epoch schedule: no early stopping
        save(d/'metrics.json',dict(method=method,class_order=['face','hand','leg','trunk'],history=history,best=best))
        tmp=d/'resume.tmp';torch.save(dict(fingerprint=fingerprint,epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                                         history=history,best=best,bad=bad,stopped=stopped),tmp);tmp.replace(resume)
        assert not model.frozen.training and all(torch.equal(v,base.state_dict()[k].cpu()) for k,v in frozen.items())
        print('EPOCH_COMPLETE',method,epoch,json.dumps(validation),flush=True)
        if stopped:break
    save(d/'status.json',dict(phase='complete',method=method,best=best,completed_epochs=len(history)))
    return best


def summary(run,cfg):
    b=Path(cfg['source_B_run']);result=dict(evaluation='Same29 held-out subjects; validation-selected checkpoint,not independent test',class_order=['face','hand','leg','trunk'],methods={})
    if (b/'comparison.json').exists():
        old=json.loads((b/'comparison.json').read_text());result['methods']['dmri']=old['geometry']
        if 'endpoint' in old:result['methods']['endpoint_only']=old['endpoint']
    for method in cfg['methods']:
        p=run/method/'metrics.json'
        if p.exists():result['methods'][method]=json.loads(p.read_text())['best']
    if 'paper_direct_sum' in result['methods'] and 'dirichlet_evidence' in result['methods']:
        result['evidence_minus_paper_weighted_f1']=result['methods']['dirichlet_evidence']['weighted_f1']-result['methods']['paper_direct_sum']['weighted_f1']
    save(run/'comparison.json',result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--method');a=p.parse_args();run=Path(a.run);cfg=json.loads((run/'config.json').read_text())
    if a.method:train(run,a.method,cfg);return
    lock=(run/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare(run,cfg);pending=list(cfg['methods']);active={};gpu_locks={};failed=[]
    for m in list(pending):
        f=run/m/'status.json'
        if f.exists() and json.loads(f.read_text()).get('phase')=='complete':pending.remove(m)
    try:
        while pending or active:
            for method,w in list(active.items()):
                code=w['process'].poll()
                if code is None:continue
                w['log'].close();gpu_locks.pop(w['gpu']).close();del active[method]
                if code:failed.append(dict(method=method,exit_code=code))
                summary(run,cfg)
            q=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
            inventory=[]
            for line in q.stdout.splitlines():
                i,u,used,free,util=[s.strip() for s in line.split(',')];inventory.append(dict(index=int(i),uuid=u,used=int(used),free=int(free),util=int(util)))
            for g in inventory:
                if not pending or len(active)>=cfg['max_gpus']:break
                shared=g['index'] in cfg.get('authorized_shared_gpus',[])
                idle=g['used']<2048 and g['free']>=8192 and g['util']<=10
                share_ok=shared and g['free']>=cfg.get('shared_gpu_min_free_mib',12288)
                if g['index'] in gpu_locks or not (idle or share_ok):continue
                folder=Path('/data01/zixi/ISBI/code/.gpu_locks');folder.mkdir(exist_ok=True);gl=(folder/(g['uuid']+'.lock')).open('a')
                try:fcntl.flock(gl,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:gl.close();continue
                method=pending.pop(0);d=run/method;d.mkdir(exist_ok=True);log=(d/'worker.log').open('ab',buffering=0)
                proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--run',str(run),'--method',method],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                      env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g['index'])))
                gpu_locks[g['index']]=gl;active[method]=dict(process=proc,gpu=g['index'],log=log)
                save(d/'launch.json',dict(pid=proc.pid,gpu=g['index'],shared_with_existing_processes=not idle,
                                         cuda_memory_fraction=cfg.get('cuda_memory_fraction'),started_beijing=str(datetime.datetime.now())))
                print('STARTED',method,'GPU',g['index'],'PID',proc.pid,flush=True)
            save(run/'status.json',dict(phase='training' if active else 'waiting_for_idle_gpu',pending=pending,active=[dict(method=m,pid=w['process'].pid,gpu=w['gpu']) for m,w in active.items()],
                                      failed=failed,max_gpus=cfg['max_gpus'],gpu_inventory=inventory,updated_beijing=str(datetime.datetime.now())))
            summary(run,cfg)
            if not pending and not active:break
            time.sleep(60)
    finally:
        for w in active.values():
            if w['process'].poll() is None:w['process'].terminate();w['process'].wait()
            w['log'].close()
    save(run/'status.json',dict(phase='complete' if not failed else 'complete_with_errors',failed=failed))


if __name__=='__main__':
    import sys
    def stop(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    main()
