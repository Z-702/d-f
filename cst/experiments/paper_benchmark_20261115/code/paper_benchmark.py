"""CHCP200 transfer benchmark: paper Table1 + available Table2 models.

Fixed30+20 Adam/cosine schedule, five disjoint subject folds. Primary outputs
use final epochs. Validation-selected best is recorded as secondary only.
The missing supervised DMVFC variant is explicit and never replaced by a proxy.
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
from pathlib import Path
import argparse
import collections
import datetime
import fcntl
import gc
import hashlib
import json
import resource
import signal
import subprocess
import sys
import time

from train200 import save, sha, verified_inputs, gpu_inventory, owned_gpu_uuids

ROOT = Path('/data01/zixi/ISBI/result/chcp200_paper_benchmark_20261115')
SHARED = Path('/data01/zixi/ISBI/result/chcp200_msmt_wm3mm_20261109/model_input_cache_v1')
PREVIOUS = Path('/data01/zixi/ISBI/result/chcp200_evidence_regularization_5fold_20261112')
BACKBONES = ['pointnet', 'tractcloud']
MODES = ['ep_only', 'fmri_only', 'concat', 'logits']
STANDALONE = ['deepwma_local', 'dcnn_local']
GPU_ALLOCATOR_LIMIT_MIB = 2048
GPU_MIN_FREE_MIB = 5120
MISSING = {'dmvfc_supervised': 'Paper Table2 supervised adaptation not found in author repo or supplied hotel_project code; unsupervised original cannot be silently substituted.'}
PROTOCOL = dict(subjects=200, folds=5, seed=42, train_subjects=160, validation_subjects=40,
    optimizer='Adam', learning_rate=1e-4, weight_decay=0., geometry_epochs=30,
    auxiliary_epochs=20, batch_size=512, evaluation_batch=2048, standalone_evaluation_batch=512,
    scheduler='CosineAnnealingLR', early_stopping=False, class_weights='N/(4*N_class), training subjects only',
    frozen_backbone='final epoch30; parameters and BatchNorm buffers remain frozen',
    primary='fixed-final epoch metrics', secondary='validation-selected best weighted F1; not independent test',
    preprocessing='unchanged verified CHCP200 adaptive mapping/endpoint H5 hub',
    paper_dataset='HCP100; this run is CHCP200 transfer, not identical-dataset reproduction',
    author_repo_commit='dfcfdc593ac06febfb613c3eb9265c760782b734',
    upstream_adaptations=['Freeze BatchNorm buffers as well as parameter gradients',
        'Memmap input pools and lossless frozen logits; equivalence checked',
        'Global subject-pooled random batches; no train/validation subject overlap'],
    paper_code_discrepancy='PDF Section2.2 says integrated auxiliary128D; override published PointNet constructor default256D to128D. Other underspecified layer details follow the published classes.',
    reference_metrics='Prior nested early-stopped AdamW results retained separately, not pooled with this Adam fixed-schedule run',
    evidence_extra='TractCloud + original Evidence, weight0.1/cap2, matched Adam30+20; not a paper Table1 row',
    missing_sources=MISSING)


def now():
    return str(datetime.datetime.utcnow() + datetime.timedelta(hours=8))


def load(path):
    return json.loads(Path(path).read_text())


def symlink(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        assert path.resolve() == target.resolve()
    else:
        assert not path.exists()
        path.symlink_to(target, target_is_directory=True)


def stage_dir(run, fold, phase, variant):
    if phase == 'geometry':
        return run/f'fold_{fold}'/variant/'geometry'
    if phase == 'auxiliary':
        backbone, mode = variant.split(':')
        return run/f'fold_{fold}'/backbone/mode
    return run/f'fold_{fold}'/'standalone'/variant


def prepare(run):
    ids, _ = verified_inputs()
    previous = load(PREVIOUS/'fivefold_split.json')['folds']
    hashes = {str(p.relative_to(run/'code')): sha(p) for p in (run/'code').rglob('*.py')}
    cfg = dict(PROTOCOL, code_sha256=hashes)
    if (run/'config.json').exists():
        assert load(run/'config.json') == cfg, 'Config/source changed; start a separate run'
    save(run/'config.json', cfg)
    seen = []
    for split in previous:
        train, val = split['outer_train_subjects'], split['outer_test_subjects']
        assert len(train) == 160 and len(val) == 40 and not set(train)&set(val)
        assert set(train+val) == set(ids)
        seen += val
        save(run/f"fold_{split['fold']}"/'split.json', dict(
             fold=split['fold'], train_subjects=train, validation_subjects=val,
             evaluation=PROTOCOL['primary'], outer_test_used_for_training=False))
    assert len(seen) == len(set(seen)) == 200
    save(run/'fivefold_split.json', dict(folds=previous, all_subjects_validated_once=True))
    # Reuse the existing full-byte audit; verify its source-bound manifests now.
    audited = load(PREVIOUS/'INPUTS_READY.json')
    assert audited['complete'] and audited['subjects'] == 200
    for v in audited['checked_caches']:
        sid = v['subject']
        assert sha(SHARED/'geometry'/sid/'manifest.json') == v['geometry_manifest_sha256']
        assert sha(SHARED/'signals'/sid/'manifest.json') == v['signal_manifest_sha256']
    save(run/'INPUTS_READY.json', dict(complete=True, subjects=200,
         source_audit=str(PREVIOUS/'INPUTS_READY.json'), source_audit_sha256=sha(PREVIOUS/'INPUTS_READY.json'),
         immutable_manifest_checks_passed=True, split_sha256=sha(run/'fivefold_split.json')))
    save(run/'coverage.json', dict(table1_rows=10, table2_available=['deepwma_local','dcnn_local','tractcloud:logits'],
         missing=MISSING, evidence_is_additional=True, full_paper_benchmark_complete=False))


class Pool:
    def __init__(self, ids, backbone, mode, cache=None):
        import numpy as np
        self.ids, self.backbone, self.mode = ids, backbone, mode
        self.raw = mode in ['geometry', 'concat', 'standalone']
        self.bold = mode not in ['geometry', 'ep_only', 'standalone']
        self.subjects = []
        for sid in ids:
            g, s = SHARED/'geometry'/sid, SHARED/'signals'/sid
            item = {k: np.load(g/(k+'.npy'), mmap_mode='r') for k in ['xyz', 'labels']}
            if self.raw and backbone == 'tractcloud':
                item['neighbors'] = np.load(g/'neighbors.npy', mmap_mode='r')
            if self.bold:
                item.update(table=np.load(s/'table.npy', mmap_mode='r'), index=np.load(s/'index.npy', mmap_mode='r'))
            if not self.raw:
                item['z'] = np.load(cache/(sid+'.npy'), mmap_mode='r')
            self.subjects.append(item)
        self.offsets = np.r_[0, np.cumsum([len(s['labels']) for s in self.subjects])]
        self.length = int(self.offsets[-1])

    def batches(self, batch, shuffle=False, seed=42, limit=None):
        import numpy as np
        rng = np.random.default_rng(seed)
        order = (np.sort(rng.choice(self.length, limit, replace=False)).astype(np.int32)
                 if limit is not None and limit < self.length else np.arange(self.length,dtype=np.int32))
        if shuffle:
            rng.shuffle(order)
        for start in range(0, len(order), batch):
            ix = order[start:start+batch]
            if len(ix) == 1 and start:
                continue
            if len(order)-start-batch == 1:
                ix = order[start:]
            owners = np.searchsorted(self.offsets[1:], ix, side='right')
            n = len(ix)
            out = dict(y=np.empty(n,np.int64), ep=np.empty((n,6),np.float32), row=ix.copy())
            if self.raw:
                out['xyz'] = np.empty((n,3,25),np.float32)
                if self.backbone == 'tractcloud':
                    out['neighbors'] = np.empty((n,20,3,25),np.float32)
            else:
                out['z'] = np.empty((n,4),np.float32)
            if self.bold:
                out['bold'] = np.empty((n,2,288),np.float32)
            for owner in np.unique(owners):
                pos = np.flatnonzero(owners == owner)
                rows, s = ix[pos]-self.offsets[owner], self.subjects[owner]
                xyz = s['xyz'][rows]
                out['y'][pos] = s['labels'][rows]
                out['ep'][pos] = xyz[:,[0,-1],:].reshape(-1,6)
                if self.raw:
                    out['xyz'][pos] = xyz.transpose(0,2,1)
                    if self.backbone == 'tractcloud':
                        out['neighbors'][pos] = s['xyz'][s['neighbors'][rows]].transpose(0,1,3,2)
                else:
                    out['z'][pos] = s['z'][rows]
                if self.bold:
                    out['bold'][pos] = s['table'][s['index'][rows]]
            yield out


def tensors(batch, device):
    import torch
    return {k:torch.from_numpy(v).to(device) for k,v in batch.items()}


def evaluate(model, pool, device, weights, batch=2048, limit=None):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score
    from regularization import confusion_metrics
    model.eval()
    matrix = np.zeros((4,4),np.int64)
    truths, probabilities = [], []
    total, denom, nll, brier = 0., 0., 0., 0.
    counts, confidence_sum, correct_sum = np.zeros(15), np.zeros(15), np.zeros(15)
    with torch.inference_mode():
        for b in pool.batches(batch, limit=limit, seed=4242):
            b = tensors(b,device)
            y, out = b['y'], model(b)
            assert torch.isfinite(out).all()
            prob = out.softmax(1)
            total += float(F.cross_entropy(out,y,weight=weights,reduction='sum'))
            denom += float(weights[y].sum())
            nll += float(F.cross_entropy(out,y,reduction='sum'))
            brier += float(((prob-F.one_hot(y,4))**2).sum())
            t, p = y.cpu().numpy(), prob.cpu().numpy()
            pred, conf = p.argmax(1), p.max(1)
            matrix += np.bincount(4*t+pred,minlength=16).reshape(4,4)
            idx = np.minimum((conf*15).astype(int),14)
            counts += np.bincount(idx,minlength=15)
            confidence_sum += np.bincount(idx,weights=conf,minlength=15)
            correct_sum += np.bincount(idx,weights=pred==t,minlength=15)
            truths.append(t)
            probabilities.append(p)
    y, prob = np.concatenate(truths), np.concatenate(probabilities)
    auc = [float(roc_auc_score(y==i,prob[:,i])) if np.any(y==i) and np.any(y!=i) else None for i in range(4)]
    result = confusion_metrics(matrix)
    result.update(loss=total/denom, nll=nll/len(y), brier=brier/len(y),
        ece_15bins=float(np.abs(correct_sum-confidence_sum).sum()/len(y)), per_class_auc=auc,
        macro_auc=float(np.mean([v for v in auc if v is not None])))
    return result


def torch_save(obj, path):
    import torch
    temp = path.with_name(path.name+'.tmp')
    torch.save(obj,temp)
    temp.replace(path)


def frozen_logits(base, run, fold, backbone, ids, device):
    import numpy as np
    import torch
    d = stage_dir(run,fold,'geometry',backbone)
    binding = sha(d/'final.pth')
    cache = d/'frozen_logits'
    cache.mkdir(exist_ok=True)
    base.eval()
    for sid in ids:
        target, mark = cache/(sid+'.npy'), cache/(sid+'.json')
        if mark.exists():
            m = load(mark)
            assert m['base_sha256'] == binding and sha(target) == m['sha256']
            continue
        pool = Pool([sid],backbone,'geometry')
        tmp = cache/(sid+'.tmp.npy')
        arr = np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(pool.length,4))
        offset = 0
        with torch.inference_mode():
            for b in pool.batches(2048):
                out = base(tensors(b,device)).cpu().numpy()
                arr[offset:offset+len(out)] = out
                offset += len(out)
            check = base(tensors(next(pool.batches(64)),device)).cpu().numpy()
        assert offset == pool.length and np.allclose(arr[:len(check)],check,atol=1e-4,rtol=1e-4)
        arr.flush()
        del arr, pool
        tmp.replace(target)
        save(mark,dict(base_sha256=binding,sha256=sha(target),rows=offset))
        print('LOGIT_CACHE',fold,backbone,sid,flush=True)


def worker(run, fold, phase, variant, device=None, smoke_epochs=None, smoke_limit=None):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from benchmark_models import Backbone, Auxiliary, Standalone
    from auxiliary_training import seed
    device = device or torch.device('cuda:0')
    d = stage_dir(run,fold,phase,variant)
    d.mkdir(parents=True,exist_ok=True)
    split = load(run/f'fold_{fold}'/'split.json')
    ids, val_ids = split['train_subjects'], split['validation_subjects']
    count = np.sum([load(SHARED/'geometry'/s/'manifest.json')['class_counts'] for s in ids],axis=0)
    assert (count > 0).all()
    weights = torch.tensor(count.sum()/(4*count),dtype=torch.float32,device=device)
    seed(42)
    mode, backbone = 'standalone', variant
    base_binding = None
    if phase == 'geometry':
        backbone, mode = variant, 'geometry'
        model = Backbone(backbone).to(device)
    elif phase == 'auxiliary':
        backbone, mode = variant.split(':')
        bd = stage_dir(run,fold,'geometry',backbone)
        base_binding = sha(bd/'final.pth')
        base = Backbone(backbone)
        base.load_state_dict(torch.load(bd/'final.pth',map_location='cpu',weights_only=True))
        model = Auxiliary(base,mode).to(device)
        frozen = {k:v.detach().cpu().clone() for k,v in base.state_dict().items()}
    else:
        model = Standalone(variant).to(device)
    cache = stage_dir(run,fold,'geometry',backbone)/'frozen_logits'
    tr, va = Pool(ids,backbone,mode,cache), Pool(val_ids,backbone,mode,cache)
    epochs = smoke_epochs or (20 if phase == 'auxiliary' else 30)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params,lr=1e-4,weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    fingerprint = hashlib.sha256(json.dumps(dict(config=load(run/'config.json'),
         split=split,phase=phase,variant=variant,base_sha256=base_binding),sort_keys=True).encode()).hexdigest()
    history, best, start = [], None, 1
    resume = d/'latest_resume.pth'
    if resume.exists():
        ck = torch.load(resume,map_location=device,weights_only=False)
        assert ck['fingerprint'] == fingerprint
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        history, best, start = ck['history'], ck['best'], ck['epoch']+1
    ebatch = 512 if phase == 'standalone' else 2048
    # Actual worker GPU/backend must reproduce cached logits before optimization.
    if phase == 'auxiliary' and mode != 'concat' and not resume.exists():
        raw = tensors(next(Pool([ids[0]],backbone,'concat').batches(64)),device)
        raw['z'] = torch.from_numpy(np.load(cache/(ids[0]+'.npy'),mmap_mode='r')[:64].copy()).to(device)
        model.eval()
        with torch.inference_mode():
            assert torch.allclose(model(raw).softmax(1),model.direct(raw),atol=1e-4,rtol=1e-4)
    for epoch in range(start,epochs+1):
        seed(42000+epoch)
        model.train()
        began, steps, total = time.time(), 0, 0.
        save(d/'status.json',dict(phase='training',epoch=epoch,max_epochs=epochs,updated_beijing=now()))
        for b in tr.batches(512,True,42000+epoch,smoke_limit):
            b = tensors(b,device)
            logits = model(b)
            loss = F.cross_entropy(logits,b['y'],weight=weights)
            if mode == 'evidence':
                loss = loss + .1*model.aux.auxiliary_loss(b['y'])
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
            total += float(loss.detach())
            if steps == 1 or steps%1000 == 0:
                save(d/'status.json',dict(phase='training',epoch=epoch,batch=steps,
                    max_epochs=epochs,mean_loss=total/steps,updated_beijing=now(),
                    peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None))
                print('BATCH',fold,variant,epoch,steps,total/steps,flush=True)
        save(d/'status.json',dict(phase='validation',epoch=epoch,max_epochs=epochs,updated_beijing=now()))
        validation = evaluate(model,va,device,weights,ebatch,smoke_limit)
        diagnostic = evaluate(model,tr,device,weights,ebatch,smoke_limit or 100000)
        history.append(dict(epoch=epoch,validation=validation,training_eval=diagnostic,
             training_eval_is_fixed_random_subset=True,online_loss=total/steps,seconds=time.time()-began))
        if best is None or validation['weighted_f1'] > best['weighted_f1']:
            best = dict(epoch=epoch,**validation)
            torch_save(model.state_dict(),d/'best_validation.pth')
        scheduler.step()
        save(d/'metrics.json',dict(phase=phase,variant=variant,history=history,best=best,
             primary_fixed_final=True,secondary_best_is_validation_selected=True))
        torch_save(dict(fingerprint=fingerprint,epoch=epoch,model=model.state_dict(),
            optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),history=history,best=best),resume)
        if phase == 'auxiliary':
            assert not model.backbone.training
            assert all(torch.equal(v,base.state_dict()[k].cpu()) for k,v in frozen.items())
        print('EPOCH_COMPLETE',fold,variant,epoch,json.dumps(validation),flush=True)
    assert len(history) == epochs
    torch_save(model.state_dict(),d/'final.pth')
    if phase == 'geometry':
        frozen_logits(model,run,fold,backbone,ids+val_ids,device)
    if smoke_epochs is None:
        write_vtk(model,run,fold,phase,variant,backbone,mode,cache,val_ids[0],device)
    save(d/'COMPLETE.json',dict(complete=True,fold=fold,phase=phase,variant=variant,
         trained_epochs=epochs,final=history[-1]['validation'],best=best,
         final_weights_sha256=sha(d/'final.pth'),finished_beijing=now()))
    save(d/'status.json',dict(phase='complete',trained_epochs=epochs,updated_beijing=now()))


def write_vtk(model, run, fold, phase, variant, backbone, mode, cache, sid, device):
    """Predeclared first held-out subject, fixed2000 fibers: qualitative only."""
    import numpy as np
    import torch
    pool = Pool([sid],backbone,mode,cache)
    predictions, rows = [], []
    model.eval()
    with torch.inference_mode():
        for batch in pool.batches(512,limit=2000,seed=42):
            predictions.append(model(tensors(batch,device)).argmax(1).cpu().numpy())
            rows.append(batch['row'])
    rows, pred = np.concatenate(rows), np.concatenate(predictions)
    geom = SHARED/'geometry'/sid
    xyz = np.load(geom/'xyz.npy',mmap_mode='r')[rows]
    truth = np.load(geom/'labels.npy',mmap_mode='r')[rows]
    sources = np.load(geom/'source_ids.npy',mmap_mode='r')[rows]
    out = run/'visualizations'/f'fold_{fold}'
    out.mkdir(parents=True,exist_ok=True)
    color_file = out/(sid+'_bold_pca.npy')
    if not color_file.exists():
        signals = SHARED/'signals'/sid
        table = np.load(signals/'table.npy',mmap_mode='r')
        index = np.load(signals/'index.npy',mmap_mode='r')
        x = table[index[rows]].astype(np.float32).reshape(len(rows),-1)
        x -= x.mean(0)
        u,s,v = np.linalg.svd(x,full_matrices=False)
        pcs = u[:,:3]*s[:3]
        lo,hi = np.percentile(pcs,[1,99],axis=0)
        colors = (np.clip((pcs-lo)/np.maximum(hi-lo,1e-6),0,1)*255).astype(np.uint8)
        np.save(color_file,colors)
    colors = np.load(color_file)
    target = out/(variant.replace(':','_')+'_'+sid+'.vtk')
    tmp = target.with_suffix('.tmp')
    n = len(rows)
    with tmp.open('w') as stream:
        stream.write('# vtk DataFile Version 3.0\nCHCP held-out fixed sample, scanner/MNI RAS coordinates as H5\nASCII\nDATASET POLYDATA\n')
        stream.write(f'POINTS {n*25} float\n')
        np.savetxt(stream,xyz.reshape(-1,3),fmt='%.6f')
        stream.write(f'LINES {n} {n*26}\n')
        for i in range(n):
            stream.write('25 '+' '.join(str(j) for j in range(i*25,(i+1)*25))+'\n')
        stream.write(f'CELL_DATA {n}\n')
        for name,values in [('ground_truth',truth),('prediction',pred),('correct',pred==truth),('h5_row',rows),('source_streamline_index',sources)]:
            stream.write(f'SCALARS {name} int 1\nLOOKUP_TABLE default\n')
            np.savetxt(stream,values.astype(np.int64),fmt='%d')
        stream.write('COLOR_SCALARS bold_pca_rgb 3\n')
        np.savetxt(stream,colors/255.,fmt='%.6f')
    tmp.replace(target)
    save(target.with_suffix('.json'),dict(subject=sid,fold=fold,held_out=True,
         fibers=n,sampling='seed42 fixed2000 rows, first held-out subject',
         h5_rows=rows.tolist(),source_streamline_indices=sources.tolist(),
         visualization_only=True,scalar_colors='PCA of combined two-endpoint BOLD, not model input'))


def jobs(run):
    output = [dict(key='gpu_preflight',fold=0,phase='preflight',variant='gpu',
                   marker=run/'gpu_preflight.json',deps=[])]
    for fold in range(1,6):
        for backbone in BACKBONES:
            marker = stage_dir(run,fold,'geometry',backbone)/'COMPLETE.json'
            output.append(dict(key=f'f{fold}_{backbone}_geometry',fold=fold,phase='geometry',
                variant=backbone,marker=marker,deps=[run/'gpu_preflight.json']))
            for mode in MODES + (['evidence'] if backbone=='tractcloud' else []):
                output.append(dict(key=f'f{fold}_{backbone}_{mode}',fold=fold,phase='auxiliary',
                    variant=backbone+':'+mode,marker=stage_dir(run,fold,'auxiliary',backbone+':'+mode)/'COMPLETE.json',deps=[marker]))
        for name in STANDALONE:
            output.append(dict(key=f'f{fold}_{name}',fold=fold,phase='standalone',variant=name,
                marker=stage_dir(run,fold,'standalone',name)/'COMPLETE.json',deps=[run/'gpu_preflight.json']))
    return output


def summary(run):
    import numpy as np
    keys = [b+':'+m for b in BACKBONES for m in ['geometry']+MODES]
    keys += ['tractcloud:evidence'] + STANDALONE
    rows = {}
    for key in keys:
        results = []
        for fold in range(1,6):
            if key in STANDALONE:
                d = stage_dir(run,fold,'standalone',key)
            else:
                backbone,mode = key.split(':')
                d = stage_dir(run,fold,'geometry',backbone) if mode=='geometry' else stage_dir(run,fold,'auxiliary',key)
            p = d/'COMPLETE.json'
            if p.exists():
                results.append(load(p))
        row = dict(completed_folds=len(results),folds=results,aggregate={})
        if results:
            for selection in ['final','best']:
                row['aggregate'][selection] = {}
                for metric in ['accuracy','weighted_f1','macro_f1','macro_auc','nll','brier','ece_15bins']:
                    v = [r[selection][metric] for r in results]
                    row['aggregate'][selection][metric] = dict(mean=float(np.mean(v)),
                        std=float(np.std(v,ddof=1)) if len(v)>1 else None,folds=len(v))
        rows[key] = row
    implemented = all(r['completed_folds']==5 for r in rows.values())
    result = dict(updated_beijing=now(),rows=rows,missing_sources=MISSING,
        implemented_complete=implemented,complete=implemented and not MISSING,
        primary='fixed-final epoch; do not mix with validation-selected best',
        table1_complete=all(rows[b+':'+m]['completed_folds']==5 for b in BACKBONES for m in ['geometry']+MODES))
    save(run/'benchmark_summary.json',result)
    return result


def preflight(run, device):
    import torch
    import torch.nn.functional as F
    from benchmark_models import Backbone, Auxiliary, Standalone
    from auxiliary_training import seed
    ids, _ = verified_inputs()
    ids = ids[:1]
    size = 512 if device.type=='cuda' else 32
    reports = {}
    for name in BACKBONES:
        seed(42)
        base = Backbone(name).to(device)
        b = tensors(next(Pool(ids,name,'concat').batches(size)),device)
        loss = F.cross_entropy(base(b),b['y'])
        loss.backward()
        assert torch.isfinite(loss)
        base.zero_grad(set_to_none=True)
        base.eval()
        with torch.no_grad():
            b['z'] = base(b).clone()
        for mode in MODES + (['evidence'] if name=='tractcloud' else []):
            model = Auxiliary(base,mode).to(device)
            model.eval()
            with torch.no_grad():
                assert torch.allclose(model(b).softmax(1),model.direct(b),atol=1e-4,rtol=1e-4),(name,mode)
            frozen = {k:v.detach().clone() for k,v in base.state_dict().items()}
            model.train()
            loss = F.cross_entropy(model(b),b['y'])
            if mode=='evidence':
                loss += .1*model.aux.auxiliary_loss(b['y'])
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.Adam(params,lr=1e-4)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
            opt.step()
            assert all(torch.equal(v,base.state_dict()[k]) for k,v in frozen.items())
            reports[name+':'+mode] = dict(finite_loss=float(loss.detach()),frozen_buffers_unchanged=True,cached_matches_direct=True)
            del model,opt
        del base,b
        gc.collect()
    # Standalone CNN memory check uses train512, evaluation512 to honor2GiB cap.
    for name in STANDALONE:
        model = Standalone(name).to(device)
        b = tensors(next(Pool(ids,name,'standalone').batches(size)),device)
        opt = torch.optim.Adam(model.parameters(),lr=1e-4)
        loss = F.cross_entropy(model(b),b['y'])
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        reports[name] = dict(finite_loss=float(loss.detach()),parameters_updated=True)
        del model,opt,b
        gc.collect()
        if device.type=='cuda':
            torch.cuda.empty_cache()
    save(run/('gpu_preflight.json' if device.type=='cuda' else 'cpu_preflight.json'),
         dict(passed=True,device=str(device),models=reports,
              peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None,
              peak_reserved_MiB=torch.cuda.max_memory_reserved()/1024**2 if device.type=='cuda' else None,
              test_weights_discarded=True,finished_beijing=now()))


def main():
    soft,hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert hard>=8192
    resource.setrlimit(resource.RLIMIT_NOFILE,(max(soft,8192),hard))
    p = argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=ROOT)
    p.add_argument('--worker',action='store_true')
    p.add_argument('--fold',type=int)
    p.add_argument('--phase')
    p.add_argument('--variant')
    a = p.parse_args()
    import torch
    torch.set_num_threads(4)
    if a.worker:
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        torch.cuda.set_per_process_memory_fraction(2048*1024**2/torch.cuda.get_device_properties(0).total_memory,0)
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cuda.matmul.allow_tf32=False
        if a.phase=='preflight':
            preflight(a.run,torch.device('cuda:0'))
        else:
            worker(a.run,a.fold,a.phase,a.variant)
    else:
        supervise(a.run)


# Shared-GPU supervisor is copied verbatim from the verified previous run with
# only preparation/completion marker names changed; appended below at build time.


def supervise(run):
    # Same project lock as the old controller; no overlapping supervisors.
    run.mkdir(parents=True, exist_ok=True)
    locks = Path('/data01/zixi/ISBI/code/.gpu_locks')
    locks.mkdir(parents=True, exist_ok=True)
    handles = [(run/'supervisor.lock').open('a'), (locks/'train200_project.lock').open('a')]
    for handle in handles:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    active, failed = {}, []

    def stop(signum, frame):
        for child, gl, out, job in active.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child, gl, out, job in active.values():
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            gl.close()
            out.close()
        save(run/'status.json', dict(phase='stopped', signal=signum, updated_beijing=now()))
        raise SystemExit(128+signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    prepare(run)
    if not (run/'cpu_preflight.json').exists():
        import torch
        preflight(run, torch.device('cpu'))
        gc.collect()
    while True:
        for key, (child, gl, out, job) in list(active.items()):
            code = child.poll()
            if code is None:
                continue
            gl.close()
            out.close()
            del active[key]
            if code or not job['marker'].exists():
                failed.append(dict(job=key, exit_code=code))
                print('JOB_FAILED', key, code, flush=True)
            else:
                print('JOB_COMPLETE', key, flush=True)
        all_jobs = jobs(run)
        completed = [j for j in all_jobs if j['marker'].exists()]
        if len(completed) == len(all_jobs):
            report = summary(run)
            assert report['implemented_complete']
            save(run/'ALL_AVAILABLE_EXPERIMENTS_COMPLETE.json', dict(complete=True, full_paper_complete=not bool(MISSING), missing_sources=MISSING, subjects=200, folds=5,
                 fixed_schedule_30plus20=True, finished_beijing=now()))
            save(run/'status.json', dict(phase='complete_available_missing_sources' if MISSING else 'complete', completed_jobs=len(completed),
                 total_jobs=len(all_jobs), failed=failed, updated_beijing=now()))
            return
        failed_keys = {x['job'] for x in failed}
        pending = [j for j in all_jobs if not j['marker'].exists() and j['key'] not in active and j['key'] not in failed_keys]
        ready = [j for j in pending if all(p.exists() for p in j['deps'])]
        # Advance folds in order; dependent jobs are skipped until ready.
        inventory, owned = gpu_inventory(), owned_gpu_uuids()
        for gpu in sorted(inventory, key=lambda g: g['free'], reverse=True):
            if len(active) >= 2 or not ready:
                break
            if gpu['index'] not in [1, 2] or len(owned | {gpu['uuid']}) > 2:
                continue
            if any(Path(v[1].name).name == gpu['uuid']+'.lock' for v in active.values()):
                continue
            if gpu['free'] < GPU_MIN_FREE_MIB:
                continue
            gl = (locks/(gpu['uuid']+'.lock')).open('a')
            try:
                fcntl.flock(gl, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                gl.close()
                continue
            # Recheck immediately before launch, inside the GPU lock.
            current = next(g for g in gpu_inventory() if g['uuid'] == gpu['uuid'])
            if (current['free'] < GPU_MIN_FREE_MIB
                    or len(owned_gpu_uuids() | {gpu['uuid']}) > 2):
                gl.close()
                continue
            job = ready.pop(0)
            log = run/'worker_logs'/(job['key']+'.log')
            log.parent.mkdir(exist_ok=True)
            out = log.open('ab', buffering=0)
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                 '--run', str(run), '--worker', '--fold', str(job['fold']),
                 '--phase', job['phase'], '--variant', job['variant']],
                 stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['uuid']),
                 start_new_session=True, close_fds=True)
            active[job['key']] = child, gl, out, job
            owned.add(gpu['uuid'])
            save(run/'launches'/(job['key']+'.json'), dict(pid=child.pid, gpu=gpu,
                 job=job['key'], started_beijing=now(), shared_gpu_allowed=True,
                 allocator_limit_MiB=GPU_ALLOCATOR_LIMIT_MIB, minimum_free_MiB=GPU_MIN_FREE_MIB))
            print('START_JOB', job['key'], 'GPU', gpu['index'], 'PID', child.pid, flush=True)
        summary(run)
        if not active and not ready and failed:
            save(run/'status.json', dict(phase='failed_requires_review', failed=failed, updated_beijing=now()))
            raise RuntimeError('Failed dependencies; inspect worker_logs before resuming')
        save(run/'status.json', dict(phase='running' if active else 'waiting_for_GPU_memory',
             active=[dict(job=k, pid=v[0].pid, gpu_uuid=Path(v[1].name).name[:-5]) for k, v in active.items()],
             completed_jobs=len(completed), total_jobs=len(all_jobs), failed=failed,
             max_gpus=2, allowed_gpu_indices=[1, 2], gpu_inventory=inventory,
             shared_gpu_allowed=True, minimum_free_MiB=GPU_MIN_FREE_MIB,
             allocator_limit_MiB=GPU_ALLOCATOR_LIMIT_MIB,
             ready_jobs=[j['key'] for j in ready], updated_beijing=now()))
        time.sleep(30)

if __name__ == "__main__":
    main()
