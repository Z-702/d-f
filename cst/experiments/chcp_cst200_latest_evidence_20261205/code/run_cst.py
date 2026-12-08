"""Latest ordered-end Evidence + accuracy gate, adapted to categorical CST labels.

All production rows are used. Subject roles are 128/24/8/40. No outer selection.
Run only this detached controller; workers are scheduled under project/GPU locks.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='2')
from pathlib import Path
import argparse, datetime, fcntl, hashlib, json, pickle, resource, signal, subprocess, sys, time, traceback
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

ROOT=Path('/data01/zixi/ISBI/result')
HUB=ROOT/'chcp200_msmt_wm3mm_20261109'
CACHE=HUB/'model_input_cache_v1'
OLD=ROOT/'chcp200_evidence_regularization_5fold_20261112'
LOCKS=ROOT.parent/'code/.gpu_locks'
ROLES=('train','gate_fit','threshold_fit','test')
MODELS=('dmri','original_zero','original_evidence','zero_gate','real_gate')
BATCH=512

def now(): return str(datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))))
def read(p): return json.loads(Path(p).read_text())
def save(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp'); q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n'); q.replace(p)
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
    return h.hexdigest()
def status(run,phase,**kw):
    x=dict(phase=phase,pid=os.getpid(),updated_beijing=now(),**kw)
    save(run/'status.json',x); print(json.dumps(x),flush=True)
def atomic_pt(p,x):
    import torch
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.tmp.pt'); torch.save(x,q); q.replace(p)

def configure(run):
    marker=read(HUB/'h5/ALL_200_VERIFIED.json') if (HUB/'h5/ALL_200_VERIFIED.json').exists() else read(HUB/'ALL_200_VERIFIED.json')
    manifest=HUB/'input_manifest200.json'
    if not manifest.exists(): manifest=HUB/'h5/input_manifest200.json'
    assert marker['complete'] and digest(manifest)==marker['input_manifest_sha256']
    ids=sorted(marker['subjects']); assert len(ids)==len(set(ids))==200
    prior=read(OLD/'fivefold_split.json')['folds']; folds=[]
    for f in prior:
        n=f['fold']; outer=sorted(f['outer_train_subjects']); test=f['outer_test_subjects']
        ordered=np.random.default_rng(20261205+n).permutation(outer).tolist()
        split=dict(fold=n,train=ordered[:128],gate_fit=ordered[128:152],threshold_fit=ordered[152:],test=test)
        sets=[set(split[k]) for k in ROLES]
        assert list(map(len,sets))==[128,24,8,40] and len(set.union(*sets))==200
        assert set.union(*sets)==set(ids)
        folds.append(split)
    assert sorted(s for f in folds for s in f['test'])==ids
    provenance=read(run/'source_manifest.json')
    for p,h in provenance['pinned_files'].items(): assert digest(run/p)==h,(p,'code changed')
    plan=dict(subjects=ids,folds=folds,classes=['face','hand','leg','trunk'],
        epochs=dict(dmri=20,original_zero=30,original_evidence=30,gate=20),batch_size=BATCH,
        optimizer='AdamW lr1e-4 decay0.001 on matrix params,0 on vector params; cosine full stage; clip5',
        evidence='latest ordered shared 1D CNN: concatenate two 256D ends; endpoint128D; Dirichlet cap2 aux0.1',
        input='original verified CST200 modified-DK anatomical labels; native Motor AP 2x288; existing geometry25/neighbor20; no HO relabeling',
        gate='unweighted 16-unit GELU MLP, helpful/neutral/harmful; 20epochs AdamW lr.002 wd.01; calibrated geometry on24 and nonnegative threshold on8',
        cst_adaptation='AF bit-coded endpoint-hit features removed: joint and each-end support are all four-class categorical. Features: confidence,margin,residual_norm,proposal_margin,3 support margins,old/new onehots (15 inputs)',
        support='three train-only C1 logistic heads on joint/start/end Motor traces; exact duplicate signal-index/label rows aggregated with frequency weights; max_iter250',
        primary='fixed final; fivefold subject-held-out; pooled/fold Accuracy, weighted/macroF1,macroAUC,per-class metrics,Real-Zero gains',
        source_manifest_sha256=digest(run/'source_manifest.json'),input_manifest_sha256=digest(manifest),
        prior_split_sha256=digest(OLD/'fivefold_split.json'),gpu=dict(allowed=[1,2],total_max=2,min_free_mib=5120,allocator_mib=2048))
    p=run/'protocol.json'
    if p.exists(): assert read(p)==plan
    else: save(p,plan)
    return plan,digest(p)

def audit(run,plan,binding):
    out=run/'INPUTS_READY.json'
    if out.exists():
        a=read(out); assert a['complete'] and a['binding']==binding; return a
    prior={a['subject']:a for a in read(OLD/'INPUTS_READY.json')['checked_caches']}
    records={}
    for i,s in enumerate(plan['subjects'],1):
        g,b=CACHE/'geometry'/s,CACHE/'signals'/s
        gm,bm=read(g/'manifest.json'),read(b/'manifest.json')
        assert digest(g/'manifest.json')==prior[s]['geometry_manifest_sha256']
        assert digest(b/'manifest.json')==prior[s]['signal_manifest_sha256']
        assert gm['source']==bm['source'] and gm['rows']==bm['rows'] and bm['bitwise_verified']
        src=Path(gm['source']['path']).stat()
        assert src.st_size==gm['source']['size'] and src.st_mtime_ns==gm['source']['mtime_ns']
        for k,h in gm['cache_sha256'].items(): assert digest(g/(k+'.npy'))==h,(s,k)
        for k in ('table','index'): assert digest(b/(k+'.npy'))==bm[k+'_sha256'],(s,k)
        y=np.load(g/'labels.npy',mmap_mode='r')
        assert np.array_equal(np.bincount(y,minlength=4),gm['class_counts'])
        records[s]=dict(rows=len(y),counts=gm['class_counts'],geometry_manifest=digest(g/'manifest.json'),signal_manifest=digest(b/'manifest.json'))
        if i%5==0: status(run,'auditing_inputs_CPU',subjects=i,total=200,gpus=0)
    for f in plan['folds']:
        for role in ROLES: assert min(np.sum([records[s]['counts'] for s in f[role]],axis=0))>0
    a=dict(complete=True,binding=binding,subjects=records,total_rows=sum(x['rows'] for x in records.values()),full_byte_sha256=True)
    save(out,a); return a

class Pool:
    def __init__(self,ids,logits=None):
        self.ids=ids; self.items=[]
        for s in ids:
            g,b=CACHE/'geometry'/s,CACHE/'signals'/s
            d={k:np.load(g/(k+'.npy'),mmap_mode='r') for k in ('xyz','labels','neighbors','source_ids')}
            d.update({k:np.load(b/(k+'.npy'),mmap_mode='r') for k in ('table','index')})
            if logits is not None:d['z']=np.load(logits/(s+'.npy'),mmap_mode='r')
            self.items.append(d)
        self.offset=np.r_[0,np.cumsum([len(s['labels']) for s in self.items])]
        self.length=int(self.offset[-1])
    def batch(self,ix,geometry=False):
        own=np.searchsorted(self.offset[1:],ix,side='right'); n=len(ix)
        out=dict(y=np.empty(n,np.int64),ep=np.empty((n,6),np.float32))
        if geometry:out.update(xyz=np.empty((n,3,25),np.float32),neighbors=np.empty((n,20,3,25),np.float32))
        else:out.update(z=np.empty((n,4),np.float32),bold=np.empty((n,2,288),np.float32))
        for o in np.unique(own):
            pos=np.flatnonzero(own==o); rows=ix[pos]-self.offset[o]; s=self.items[o]; x=s['xyz'][rows]
            out['y'][pos]=s['labels'][rows]; out['ep'][pos]=x[:,[0,-1],:].reshape(-1,6)
            if geometry:
                out['xyz'][pos]=x.transpose(0,2,1); out['neighbors'][pos]=s['xyz'][s['neighbors'][rows]].transpose(0,1,3,2)
            else:out['z'][pos]=s['z'][rows]; out['bold'][pos]=s['table'][s['index'][rows]]
        return out
    def batches(self,shuffle=None,limit=None):
        ix=np.arange(self.length,dtype=np.int32)
        if limit:ix=ix[:limit]
        if shuffle is not None:np.random.default_rng(shuffle).shuffle(ix)
        for start in range(0,len(ix),BATCH):
            part=ix[start:start+BATCH]
            if len(part)==1:part=np.r_[part,part] # masked inference crop; training handled by tail merge
            yield part
    def metadata(self):
        return dict(subject=np.concatenate([np.full(len(s['labels']),int(i),np.int32) for i,s in zip(self.ids,self.items)]),
                    source_streamline=np.concatenate([s['source_ids'] for s in self.items]),
                    row=np.concatenate([np.arange(len(s['labels']),dtype=np.int32) for s in self.items]),
                    labels=np.concatenate([s['labels'] for s in self.items]))

def modules():
    import torch
    from utils.model import Neighbor3DLogits
    from novel_fusion_batch2_models import FrozenNeiDirichletEvidence
    class Ordered(torch.nn.Module):
        def __init__(self,encoder):super().__init__(); self.encoder=encoder
        def forward(self,x):return torch.cat((self.encoder(x[:,0:1]),self.encoder(x[:,1:2])),1)
    class Evidence(FrozenNeiDirichletEvidence):
        def __init__(self,base):
            super().__init__(4,base,max_correction=2.)
            self.fmri=Ordered(self.fmri.enc); self.evidence_head[0]=torch.nn.Linear(640,256)
        def forward_cached(self,z,ep,bold):
            e=torch.nn.functional.softplus(self.evidence_head(torch.cat((self.endpoint(ep),self.fmri(bold)),1)))
            self._alpha=1+e; a=self._alpha.log(); c=a-a.mean(1,keepdim=True)
            strength=e.sum(1,keepdim=True); prior=self.log_prior_strength.exp().clamp(.1,100.)
            residual=strength/(strength+4*prior)*2*torch.tanh(c/2)
            self.last_correction=residual.detach(); return z+residual
    return torch,Neighbor3DLogits,Evidence

def tensor_batch(pool,ix,device,geo=False):
    import torch
    return {k:torch.from_numpy(v).to(device) for k,v in pool.batch(ix,geo).items()}

def fit(run,folder,mode,model,pool,epochs,seed,binding,device):
    import torch
    path=folder/(mode+'.json'); w=folder/(mode+'_weights.pt'); checkpoint=folder/(mode+'_resume.pt')
    if path.exists():
        m=read(path); assert m['binding']==binding and len(m['history'])==epochs and digest(w)==m['weights_sha256']
        model.load_state_dict(torch.load(w,map_location=device,weights_only=True)); return model.eval()
    geo=mode=='dmri'; params=[p for p in model.parameters() if p.requires_grad]
    frozen=None if geo else {k:v.detach().cpu().clone() for k,v in model.frozen.state_dict().items()}
    opt=torch.optim.AdamW([dict(params=[p for p in params if p.ndim>=2],weight_decay=.001),dict(params=[p for p in params if p.ndim<2],weight_decay=0.)],lr=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    counts=sum((np.bincount(s['labels'],minlength=4) for s in pool.items)); weight=torch.tensor(counts.sum()/(4*counts),dtype=torch.float32,device=device)
    history=[]
    if checkpoint.exists():
        c=torch.load(checkpoint,map_location='cpu',weights_only=True); assert c['binding']==binding
        model.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['schedule']); history=c['history']
        torch.set_rng_state(c['cpu_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state(c['cuda_rng'])
    for epoch in range(len(history)+1,epochs+1):
        start=time.monotonic(); model.train(); total=0.; seen=0
        order=np.random.default_rng(seed*1000+epoch).permutation(pool.length).astype(np.int32)
        for j,startrow in enumerate(range(0,len(order),BATCH),1):
            if startrow and len(order)-startrow==1:break
            stop=startrow+BATCH+(len(order)-startrow-BATCH==1); ix=order[startrow:stop]
            b=tensor_batch(pool,ix,device,geo); opt.zero_grad(set_to_none=True)
            output=model(b['xyz'],b['neighbors']) if geo else model.forward_cached(b['z'],b['ep'],b['bold'] if mode=='original_evidence' else torch.zeros_like(b['bold']))
            loss=torch.nn.functional.cross_entropy(output,b['y'],weight=weight)
            if not geo:loss=loss+.1*model.auxiliary_loss(b['y'])
            assert torch.isfinite(loss)
            loss.backward(); torch.nn.utils.clip_grad_norm_(params,5.); opt.step()
            total+=float(loss.detach())*len(ix); seen+=len(ix)
            if j==1 or j%1000==0:
                save(folder/'training_status.json',dict(stage=mode,epoch=epoch,batch=j,rows=seen,total=pool.length,updated_beijing=now()))
                print(mode,epoch,j,'loss',float(loss.detach()),flush=True)
        assert seen==pool.length
        sch.step(); history.append(dict(epoch=epoch,loss=total/seen,rows=seen,seconds=time.monotonic()-start))
        atomic_pt(checkpoint,dict(binding=binding,model=model.state_dict(),opt=opt.state_dict(),schedule=sch.state_dict(),history=history,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None))
        print(mode,history[-1],flush=True)
    if frozen is not None:assert all(torch.equal(v,model.frozen.state_dict()[k].cpu()) for k,v in frozen.items())
    atomic_pt(w,{k:v.detach().cpu() for k,v in model.state_dict().items()})
    save(path,dict(binding=binding,weights_sha256=digest(w),history=history,frozen_verified=not geo)); return model.eval()

def cache_logits(base,folder,ids,device,binding):
    import torch
    out=folder/'frozen_logits'; out.mkdir(exist_ok=True); wh=digest(folder/'dmri_weights.pt')
    for i,s in enumerate(ids,1):
        p=out/(s+'.npy'); m=out/(s+'.json')
        if m.exists():
            d=read(m); assert d['base_sha256']==wh and d['binding']==binding and digest(p)==d['sha256']; continue
        pool=Pool([s]); tmp=p.with_suffix('.tmp.npy'); z=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(pool.length,4))
        with torch.inference_mode():
            for ix in pool.batches():
                b=tensor_batch(pool,ix,device,True); pred=base(b['xyz'],b['neighbors']).cpu().numpy()
                z[ix]=pred
        z.flush(); del z; tmp.replace(p)
        save(m,dict(binding=binding,base_sha256=wh,sha256=digest(p),rows=pool.length))
        print('FROZEN_LOGITS',i,len(ids),s,flush=True)
    return out

def infer(model,pool,device,zero=False):
    import torch
    z=np.empty((pool.length,4),np.float32)
    with torch.inference_mode():
        for ix in pool.batches():
            b=tensor_batch(pool,ix,device); wave=torch.zeros_like(b['bold']) if zero else b['bold']
            z[ix]=model.forward_cached(b['z'],b['ep'],wave).cpu().numpy()
    return z

def train_support(folder,pool,binding):
    p=folder/'support.pkl'
    if (folder/'support.json').exists():
        r=read(folder/'support.json'); assert r['binding']==binding and digest(p)==r['sha256']
        with p.open('rb') as f:return pickle.load(f)
    models=[]
    for ends in ((0,1),(0,),(1,)):
        save(folder/'training_status.json',dict(stage='BOLD_support_fit_CPU',ends=list(ends),updated_beijing=now()))
        chunks=[]; counts=[]
        # Exact aggregation within each subject; cross-subject signals remain distinct.
        for item in pool.items:
            keys=np.column_stack((item['index'][:,ends],item['labels']))
            u,c=np.unique(keys,axis=0,return_counts=True); chunks.append((item,u)); counts.append(c)
        size=sum(len(u) for _,u in chunks); dims=288*len(ends)
        temporary=folder/'support_fit.tmp.npy'
        x=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.float64,shape=(size,dims))
        y=np.empty(size,np.int8); start=0
        for item,u in chunks:
            stop=start+len(u); x[start:stop]=item['table'][u[:,:-1]].reshape(len(u),dims); y[start:stop]=u[:,-1]; start=stop
        weights=np.concatenate(counts); assert weights.sum()==pool.length
        scale=StandardScaler(copy=False).fit(x,sample_weight=weights)
        scale.transform(x,copy=False)
        clf=LogisticRegression(C=1.,max_iter=250).fit(x,y,sample_weight=weights)
        assert np.array_equal(clf.classes_,np.arange(4))
        models.append((scale,clf,ends)); del x; temporary.unlink()
        print('SUPPORT_FIT',ends,size,clf.n_iter_.tolist(),flush=True)
    tmp=p.with_suffix('.tmp.pkl')
    with tmp.open('wb') as f:pickle.dump(models,f)
    tmp.replace(p); save(folder/'support.json',dict(binding=binding,sha256=digest(p))); return models

def support_prob(models,pool):
    out=[np.empty((pool.length,4),np.float32) for _ in models]
    for ix in pool.batches():
        wave=pool.batch(ix)['bold']
        for a,(scale,clf,ends) in zip(out,models):a[ix]=clf.predict_proba(scale.transform(wave[:,ends,:].reshape(len(ix),-1).astype(np.float64)))
    return out

def features(z,e,temp,support=None):
    old,new=z.argmax(1),e.argmax(1); rows=np.arange(len(z)); top=np.sort(z,axis=1)[:,-2:]; delta=e-z
    sm=[np.zeros(len(z),np.float32)]*3 if support is None else [p[rows,new]-p[rows,old] for p in support]
    x=np.column_stack((softmax(z/temp,axis=1).max(1),top[:,1]-top[:,0],np.linalg.norm(delta-delta.mean(1,keepdims=True),axis=1),e[rows,new]-e[rows,old],*sm,np.eye(4)[old],np.eye(4)[new]))
    assert x.shape==(len(z),15) and np.isfinite(x).all()
    return x.astype(np.float32),old,new

def threshold(score,u):
    positive=score>0; values=score[positive]; utility=u[positive]
    if not len(values):return dict(threshold=1.,net=0,accepted=0)
    order=np.argsort(-values,kind='stable'); values=values[order]
    boundary=np.r_[np.flatnonzero(values[:-1]!=values[1:])+1,len(values)]
    net=np.r_[0,np.cumsum(utility[order])[boundary-1]]; best=int(net.argmax())
    if best==0:return dict(threshold=1.,net=0,accepted=0)
    n=int(boundary[best-1]); cut=float(values[n]) if n<len(values) else 0.
    assert (values>cut).sum()==n
    return dict(threshold=cut,net=int(net[best]),accepted=n)

def gate_fit(x,y,seed):
    import torch
    if not len(x):return None,None,dict(no_candidates=True)
    scaler=StandardScaler().fit(x); xx=torch.from_numpy(scaler.transform(x).astype(np.float32)); yy=torch.from_numpy(y.astype(np.int64))
    torch.manual_seed(seed); net=torch.nn.Sequential(torch.nn.Linear(15,16),torch.nn.GELU(),torch.nn.Linear(16,3))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01); history=[]
    for epoch in range(20):
        loss_sum=0.
        for ix in torch.randperm(len(y),generator=torch.Generator().manual_seed(seed*100+epoch)).split(512):
            loss=torch.nn.functional.cross_entropy(net(xx[ix]),yy[ix]); opt.zero_grad(); loss.backward(); opt.step(); loss_sum+=float(loss.detach())*len(ix)
        history.append(loss_sum/len(y))
    return net.eval(),scaler,dict(loss=history,outcomes=np.bincount(y,minlength=3).tolist())
def gate_score(net,scaler,x):
    import torch
    if net is None:return np.full(len(x),-1.,np.float32)
    scores=[]
    with torch.inference_mode():
        for i in range(0,len(x),4096):
            p=net(torch.from_numpy(scaler.transform(x[i:i+4096]).astype(np.float32))).softmax(1).numpy(); scores.append(p[:,1]-p[:,2])
    return np.concatenate(scores)

def metrics(y,prob,base):
    pred=prob.argmax(1); cm=confusion_matrix(y,pred,labels=range(4)); counts=cm.sum(1); tp=np.diag(cm)
    precision=np.divide(tp,cm.sum(0),out=np.zeros(4),where=cm.sum(0)>0); recall=tp/counts
    return dict(rows=len(y),accuracy=float((pred==y).mean()),weighted_f1=float(f1_score(y,pred,average='weighted')),macro_f1=float(f1_score(y,pred,average='macro')),
        balanced_accuracy=float(recall.mean()),macro_auc=float(roc_auc_score(y,prob,multi_class='ovr',average='macro')),
        per_class_precision=precision.tolist(),per_class_recall=recall.tolist(),confusion=cm.tolist(),
        corrected=int(((base!=y)&(pred==y)).sum()),spoiled=int(((base==y)&(pred!=y)).sum()))

def evaluate_gate(folder,roles,base,arms,support,binding):
    yf,yv,yh=[p.metadata()['labels'] for p in roles]
    z=[np.concatenate([s['z'] for s in p.items]) for p in roles]
    def nll(t):
        a=z[0].astype(np.float64)/np.exp(t); return float((logsumexp(a,axis=1)-a[np.arange(len(yf)),yf]).mean())
    res=minimize_scalar(nll,method='bounded',bounds=(np.log(.05),np.log(100.)))
    temp=float(np.exp(res.x)) if res.success and res.fun<nll(0) else 1.
    prediction={'dmri':softmax(z[2],axis=1)}; diagnostics={}
    for name,e in arms.items():
        feat=[features(g,a,temp,s if name=='original_evidence' else None) for g,a,s in zip(z,e,support)]
        x,old,new=feat[0]; changed=old!=new; target=np.where(new==yf,1,np.where(old==yf,2,0))
        net,scale,training=gate_fit(x[changed],target[changed],43+int(folder.name.split('_')[-1]))
        x,old,new=feat[1]; policy=threshold(gate_score(net,scale,x),(new==yv).astype(int)-(old==yv).astype(int))
        x,old,new=feat[2]; accept=(old!=new)&(gate_score(net,scale,x)>policy['threshold'])
        key='real_gate' if name=='original_evidence' else 'zero_gate'
        prediction[name]=softmax(e[2],axis=1); prediction[key]=np.where(accept[:,None],prediction[name],prediction['dmri'])
        atomic_pt(folder/(key+'.pt'),dict(model=None if net is None else net.state_dict(),mean=None if scale is None else scale.mean_.tolist(),std=None if scale is None else scale.scale_.tolist(),temperature=temp,policy=policy,binding=binding))
        diagnostics[key]=dict(training=training,threshold_selection=policy,accepted=int(accept.sum()))
    meta=roles[2].metadata(); p=folder/'held_out.npz'; q=p.with_suffix('.tmp.npz')
    np.savez_compressed(q,**meta,**prediction); q.replace(p)
    save(folder/'metrics.json',dict(binding=binding,fold=int(folder.name.split('_')[-1]),subjects=roles[2].ids,prediction_sha256=digest(p),
        models={m:metrics(yh,prediction[m],prediction['dmri'].argmax(1)) for m in MODELS},diagnostics=diagnostics))

def preflight(run,device='cpu'):
    torch,Base,Evidence=modules(); torch.set_num_threads(2); torch.manual_seed(42)
    d=torch.device(device); pool=Pool(['3001']); ix=np.arange(512,dtype=np.int32); b=tensor_batch(pool,ix,d,True)
    base=Base(4,20).to(d); base.train(); opt=torch.optim.AdamW(base.parameters(),lr=1e-4)
    out=base(b['xyz'],b['neighbors']); loss=torch.nn.functional.cross_entropy(out,b['y']); loss.backward(); opt.step(); base.eval()
    before={k:v.detach().cpu().clone() for k,v in base.state_dict().items()}
    model=Evidence(base).to(d); params=[p for p in model.parameters() if p.requires_grad]; opt=torch.optim.AdamW(params,lr=1e-4)
    signal=np.stack([pool.items[0]['table'][pool.items[0]['index'][ix]]])[0].astype(np.float32)
    with torch.no_grad():z=base(b['xyz'],b['neighbors'])
    for zero in (True,False):
        model.train(); wave=torch.zeros((512,2,288),device=d) if zero else torch.from_numpy(signal).to(d)
        opt.zero_grad(); out=model.forward_cached(z,b['ep'],wave); loss=torch.nn.functional.cross_entropy(out,b['y'])+.1*model.auxiliary_loss(b['y'])
        assert torch.isfinite(loss); loss.backward(); opt.step()
        assert all(torch.equal(v,base.state_dict()[k].cpu()) for k,v in before.items())
    # Compare the adapted cached path to the exact latest AF factory, using
    # nonzero trained weights and CST's original 288-frame signals.
    from types import SimpleNamespace
    from latest_evidence_reference import evidence as latest_factory
    from novel_fusion_batch2_models import FrozenNeiDirichletEvidence
    reference=latest_factory(SimpleNamespace(torch=torch,original=SimpleNamespace(FrozenNeiDirichletEvidence=FrozenNeiDirichletEvidence)),base).to(d)
    reference.load_state_dict(model.state_dict()); reference.eval(); model.eval()
    with torch.no_grad():
        a=model.forward_cached(z,b['ep'],wave); expected=reference.forward_cached(z,b['ep'],wave)
    assert torch.equal(a,expected)
    rng=np.random.default_rng(4); truth=np.arange(120)%4; zz=rng.normal(size=(120,4)); ee=rng.normal(size=(120,4))
    x,old,new=features(zz,ee,1.,[softmax(rng.normal(size=(120,4)),axis=1) for _ in range(3)])
    target=np.where(new==truth,1,np.where(old==truth,2,0)); changed=old!=new
    net,scale,hist=gate_fit(x[changed],target[changed],43); scores=gate_score(net,scale,x)
    policy=threshold(scores,(new==truth).astype(int)-(old==truth).astype(int)); assert len(hist['loss'])==20
    for _ in range(20):
        s=rng.integers(-4,5,60)/5; u=rng.integers(-1,2,60); policy=threshold(s,u)
        assert (policy['net'],-policy['accepted'])==max((int(u[s>t].sum()),-int((s>t).sum())) for t in set(s[s>0])|{0.,1.})
    report=dict(passed=True,device=device,real_rows=512,ordered_BOLD_shape=list(signal.shape),geometry_and_both_evidence_backward=True,frozen_parameters_and_BN=True,exact_latest_factory_equivalence=True,gate_and_threshold=True,updated_beijing=now())
    if d.type=='cuda':report.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    save(run/('gpu_preflight_'+str(os.getpid())+'.json' if d.type=='cuda' else 'cpu_preflight.json'),report)
    return report

def work(run,n,uuid):
    os.environ['CUDA_VISIBLE_DEVICES']=uuid
    torch,Base,Evidence=modules(); torch.set_num_threads(2); torch.set_num_interop_threads(1)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(2048*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False
    preflight(run,'cuda:0'); device=torch.device('cuda:0')
    plan,binding=configure(run); assert read(run/'INPUTS_READY.json')['binding']==binding
    f=next(f for f in plan['folds'] if f['fold']==n); folder=run/f'fold_{n}'; folder.mkdir(exist_ok=True)
    torch.manual_seed(42+n); base=Base(4,20).to(device)
    train=Pool(f['train']); base=fit(run,folder,'dmri',base,train,20,42+n,binding,device)
    logit=cache_logits(base,folder,plan['subjects'],device,binding); train=Pool(f['train'],logit)
    roles=[Pool(f[k],logit) for k in ROLES[1:]]
    support=train_support(folder,train,binding); supports=[support_prob(support,p) for p in roles]
    arms={}
    for mode in ('original_zero','original_evidence'):
        torch.manual_seed(42+n); model=Evidence(base).to(device)
        model=fit(run,folder,mode,model,train,30,42+n,binding,device)
        arms[mode]=[infer(model,p,device,mode=='original_zero') for p in roles]
        del model; torch.cuda.empty_cache()
    evaluate_gate(folder,roles,base,arms,supports,binding)
    save(folder/'COMPLETE.json',dict(complete=True,binding=binding,metrics_sha256=digest(folder/'metrics.json'),finished_beijing=now()))

def integration(run):
    """Disposable real four-subject end-to-end check; never supplies formal weights."""
    from tempfile import TemporaryDirectory
    import warnings
    torch,Base,Evidence=modules(); torch.set_num_threads(2); torch.manual_seed(7)
    class Small(Pool):
        def __init__(self,sid):
            super().__init__([sid]); old=self.items[0]
            take=np.concatenate([np.flatnonzero(old['labels']==c)[:8] for c in range(4)])
            assert len(take)==32
            old['neighbors']=np.tile(np.arange(20),(32,1))
            for key in ('xyz','labels','source_ids','index'):old[key]=old[key][take].copy()
            old['z']=np.random.default_rng(17).normal(size=(32,4)).astype(np.float32)
            self.offset=np.array([0,32]); self.length=32
    with TemporaryDirectory(prefix='integration_',dir=run) as temp:
        scratch=Path(temp); folder=scratch/'fold_1'; folder.mkdir()
        pools=[Small(s) for s in ('3001','3003','3004','3006')]
        device=torch.device('cpu'); binding='DISPOSABLE_TEST_ONLY'
        base=fit(scratch,folder,'dmri',Base(4,20),pools[0],1,7,binding,device)
        # Reading a completed stage verifies its checksum and restores its weights.
        restored=fit(scratch,folder,'dmri',Base(4,20),pools[0],1,7,binding,device)
        assert all(torch.equal(a,b) for a,b in zip(base.state_dict().values(),restored.state_dict().values()))
        # Resume a full epoch checkpoint for an interrupted auxiliary stage.
        arms={}
        for mode in ('original_zero','original_evidence'):
            net=fit(scratch,folder,mode,Evidence(base),pools[0],1,8,binding,device)
            w=folder/(mode+'_weights.pt'); marker=folder/(mode+'.json')
            before=digest(w); marker.unlink()
            net=fit(scratch,folder,mode,Evidence(base),pools[0],1,8,binding,device)
            assert digest(w)==before
            arms[mode]=[infer(net,p,device,mode=='original_zero') for p in pools[1:]]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            support=train_support(folder,pools[0],binding)
        support=train_support(folder,pools[0],binding)
        probabilities=[support_prob(support,p) for p in pools[1:]]
        evaluate_gate(folder,pools[1:],base,arms,probabilities,binding)
        result=read(folder/'metrics.json')
        assert set(result['models'])==set(MODELS)
        assert all(m['rows']==32 and np.isfinite(m['accuracy']) for m in result['models'].values())
        save(run/'integration_test.json',dict(passed=True,real_subjects=['3001','3003','3004','3006'],
            geometry_restore=True,auxiliary_epoch_resume=True,all_five_models_evaluated=True,
            support_fit_restore=True,gate_threshold_and_prediction_export=True,disposable_weights_removed=True,
            formal_training_rows_unchanged=True,finished_beijing=now()))

def inventory():
    q=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    return [(int(i),u.strip(),int(f)) for i,u,f in (x.split(',') for x in q.stdout.splitlines()) if int(i) in (1,2)]
def owned_processes():
    q=subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True); found={}
    for line in q.stdout.splitlines():
        try:
            pid,u=map(str.strip,line.split(','))
            if Path('/proc/'+pid).stat().st_uid==os.getuid():found.setdefault(pid,set()).add(u)
        except (FileNotFoundError,ValueError,PermissionError):pass
    return found
def summarize(run,binding):
    records=[]
    for p in sorted(run.glob('fold_*/COMPLETE.json')):
        c=read(p); assert c['complete'] and c['binding']==binding and c['metrics_sha256']==digest(p.parent/'metrics.json')
        m=read(p.parent/'metrics.json'); assert m['binding']==binding and m['prediction_sha256']==digest(p.parent/'held_out.npz'); records.append(m)
    summary=dict(complete=len(records)==5,completed_folds=len(records),folds=records,aggregate={})
    for model in MODELS:
        summary['aggregate'][model]={k:dict(mean=float(np.mean([r['models'][model][k] for r in records])),sd=float(np.std([r['models'][model][k] for r in records],ddof=1)) if len(records)>1 else None) for k in ('accuracy','weighted_f1','macro_f1','macro_auc')} if records else {}
    save(run/'comparison_summary.json',summary)
    if len(records)==5:
        assert sum(len(r['subjects']) for r in records)==len(set.union(*(set(r['subjects']) for r in records)))==200
        subject_counts={m:[] for m in MODELS}; denominators=[]
        for record in records:
            folder=run/f"fold_{record['fold']}"
            for mode,epochs in (('dmri',20),('original_zero',30),('original_evidence',30)):
                m=read(folder/(mode+'.json'))
                assert m['binding']==binding and len(m['history'])==epochs
                assert digest(folder/(mode+'_weights.pt'))==m['weights_sha256']
                assert len(set(h['rows'] for h in m['history']))==1
            with np.load(folder/'held_out.npz',allow_pickle=False) as data:
                y=data['labels']; subject=data['subject']; unique,inverse=np.unique(subject,return_inverse=True)
                assert sorted(map(str,unique))==sorted(record['subjects'])
                denominators.append(np.bincount(inverse,minlength=40))
                for model in MODELS:
                    pred=data[model].argmax(1)
                    assert abs(float((pred==y).mean())-record['models'][model]['accuracy'])<1e-12
                    subject_counts[model].append(np.bincount(inverse[pred==y],minlength=40))
        denom=np.stack(denominators); rng=np.random.default_rng(20261205)
        draws=rng.integers(40,size=(10000,5,40)); fi=np.arange(5)[None,:,None]
        summary['pooled_accuracy']={m:float(np.sum(subject_counts[m])/denom.sum()) for m in MODELS}
        summary['paired_real_gate']={}
        for control in ('dmri','original_evidence','zero_gate'):
            delta=np.stack(subject_counts['real_gate'])-np.stack(subject_counts[control])
            ci=np.quantile(delta[fi,draws].sum((1,2))/denom[fi,draws].sum((1,2)),[.025,.975])
            summary['paired_real_gate'][control]=dict(pooled_gain=float(delta.sum()/denom.sum()),subject_bootstrap_ci95=ci.tolist())
        save(run/'comparison_summary.json',summary)
        save(run/'integrity_audit.json',dict(passed=True,binding=binding,weights_and_history=True,held_out_subjects=200,
                held_out_rows=int(denom.sum()),all_five_models_reproduced=True,updated_beijing=now()))
        save(run/'ALL_5_FOLDS_COMPLETE.json',dict(complete=True,binding=binding,summary_sha256=digest(run/'comparison_summary.json'),finished_beijing=now()))
    return len(records)

def controller(run):
    plan,binding=configure(run); preflight(run); audit(run,plan,binding)
    LOCKS.mkdir(exist_ok=True); active={}; failures=[]
    def stop(sig,_):
        for p,_,_,_ in active.values():p.terminate()
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
    with (LOCKS/'train200_project.lock').open('a') as project:
        status(run,'waiting_for_project_gpu_lock',gpus=0); fcntl.flock(project,fcntl.LOCK_EX)
        todo=[n for n in range(1,6) if not (run/f'fold_{n}/COMPLETE.json').exists()]
        while todo or active:
            for uuid,(p,lock,log,n) in list(active.items()):
                code=p.poll()
                if code is not None:
                    lock.close(); log.close(); del active[uuid]
                    if code:failures.append(dict(fold=n,exit=code))
            for i,uuid,free in inventory():
                if not todo or failures or free<5120 or uuid in active or len(active)>=2:continue
                lock=(LOCKS/(uuid+'.lock')).open('a')
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:lock.close(); continue
                current={u:f for _,u,f in inventory()}
                own=owned_processes(); devices=set().union(*own.values()) if own else set()
                if current[uuid]<5120 or uuid in devices or len(own)>=2 or len(set(active)|devices|{uuid})>2:lock.close(); continue
                n=todo.pop(0); log=(run/f'fold_{n}.log').open('a')
                p=subprocess.Popen([sys.executable,'-u',__file__,str(run),'--worker',str(n),uuid],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid))
                active[uuid]=(p,lock,log,n); save(run/f'launch_fold_{n}.json',dict(pid=p.pid,gpu=i,uuid=uuid,started_beijing=now()))
            done=summarize(run,binding)
            status(run,'training' if active else 'waiting_for_GPU',completed_folds=done,pending=todo,active={u:dict(pid=p.pid,fold=n) for u,(p,_,_,n) in active.items()},failures=failures,gpu_inventory=inventory(),allowed_gpu_indices=[1,2],max_gpus_total=2,min_free_mib=5120,allocator_mib=2048)
            if failures and not active:raise RuntimeError(failures)
            if todo or active:time.sleep(25)
        assert summarize(run,binding)==5; status(run,'complete',completed_folds=5)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('run',type=Path); cli.add_argument('--worker',nargs=2); cli.add_argument('--preflight-only',action='store_true'); cli.add_argument('--integration-only',action='store_true')
    args=cli.parse_args(); run=args.run.resolve(); run.mkdir(parents=True,exist_ok=True)
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE); resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard) if hard!=-1 else 8192,hard))
    if not args.worker:os.environ['CUDA_VISIBLE_DEVICES']=''
    if args.worker:work(run,int(args.worker[0]),args.worker[1])
    elif args.preflight_only:print(preflight(run),flush=True)
    elif args.integration_only:integration(run)
    else:
        with (run/'controller.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:controller(run)
            except Exception:status(run,'failed',error=traceback.format_exc()); raise
