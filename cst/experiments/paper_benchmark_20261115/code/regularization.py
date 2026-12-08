"""Subject-disjoint inner selection and outer refit for Evidence regularization.

Outer fivefold split is identical to the old 200-person experiment. Outer labels
never enter epoch/config selection. Every fold refits geometry and auxiliaries
on all 160 outer-training subjects after locking its inner-selected settings.
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse
import collections
import datetime
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

from train200 import save, sha, verified_inputs, gpu_inventory, owned_gpu_uuids

HUB = Path('/data01/zixi/ISBI/result/chcp200_msmt_wm3mm_20261109')
SHARED = HUB/'model_input_cache_v1'
ROOT = Path('/data01/zixi/ISBI/result/chcp200_evidence_regularization_5fold_20261112')
# Runtime admission limits, separate from the model/training hyperparameters.
GPU_ALLOCATOR_LIMIT_MIB = 2048
GPU_CONTEXT_ALLOWANCE_MIB = 1024
GPU_HEADROOM_MIB = 2048
GPU_MIN_FREE_MIB = GPU_ALLOCATOR_LIMIT_MIB + GPU_CONTEXT_ALLOWANCE_MIB + GPU_HEADROOM_MIB
VARIANTS = {
    'evidence_original': dict(method='dirichlet_evidence', auxiliary_weight=.1, max_correction=2.),
    'evidence_loss003': dict(method='dirichlet_evidence', auxiliary_weight=.03, max_correction=2.),
    'evidence_cap1': dict(method='dirichlet_evidence', auxiliary_weight=.1, max_correction=1.),
    'evidence_loss003_cap1': dict(method='dirichlet_evidence', auxiliary_weight=.03, max_correction=1.),
    'paper_direct_sum': dict(method='paper_direct_sum', auxiliary_weight=0., max_correction=None),
}
PROTOCOL = dict(
    subjects=200, outer_folds=5, outer_seed=42, inner_seed_base=20261112,
    outer_train_subjects=160, inner_train_subjects=128, inner_validation_subjects=32,
    outer_test_subjects=40, maximum_gpus_total=2, allowed_gpu_indices=[1, 2],
    geometry_max_epochs=30, auxiliary_max_epochs=20,
    geometry_patience=5, auxiliary_patience=3, min_delta=.001,
    selection_metric='macro_f1', optimizer='AdamW', learning_rate=1e-4,
    weight_decay=.001, batch_size=512, validation_batch_size=2048,
    dropout_evidence=.3, gradient_clip_norm_auxiliary=5.,
    training_diagnostic_sample=100000, inner_early_stopping=True,
    scheduler='CosineAnnealingLR with original maximum horizon, including refits',
    outer_evaluation='Once per locked final model; never used for selection',
    final_arms=['evidence_original', 'evidence_selected', 'paper_direct_sum'],
    evidence_variants=VARIANTS, no_fold_rejection=True,
    prior_outer_fold1_was_inspected=True,
    caveat='Reuse of an already-inspected cohort is exploratory, not a new untouched external test',
)


def now():
    return str(datetime.datetime.utcnow() + datetime.timedelta(hours=8))


def load(path):
    return json.loads(Path(path).read_text())


def link(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        assert path.resolve() == target.resolve(), str(path)
    else:
        assert not path.exists(), str(path)
        path.symlink_to(target, target_is_directory=True)


def setup(run):
    """No CUDA: audit all raw signatures, cache bytes, splits, and FD capacity."""
    import numpy as np
    from sklearn.model_selection import KFold, train_test_split
    run.mkdir(parents=True, exist_ok=True)
    code_hashes = {str(p.relative_to(run/'code')): sha(p) for p in (run/'code').rglob('*.py')}
    cfg = dict(PROTOCOL, input_hub=str(HUB), code_sha256=code_hashes)
    if (run/'config.json').exists():
        assert load(run/'config.json') == cfg, 'Code/config changed; use a new run'
    save(run/'config.json', cfg)
    ids, records = verified_inputs()
    splits = []
    for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=42).split(ids), 1):
        outer_train = [ids[i] for i in tr]
        outer_test = [ids[i] for i in te]
        inner_train, inner_val = train_test_split(outer_train, test_size=32,
                                                 random_state=PROTOCOL['inner_seed_base'] + fold)
        inner_train, inner_val = sorted(inner_train), sorted(inner_val)
        assert len(inner_train) == 128 and len(inner_val) == 32 and len(outer_test) == 40
        assert not set(inner_train) & set(inner_val)
        assert not set(outer_train) & set(outer_test)
        assert set(inner_train) | set(inner_val) == set(outer_train)
        split = dict(fold=fold, outer_train_subjects=outer_train, outer_test_subjects=outer_test,
                     inner_train_subjects=inner_train, inner_validation_subjects=inner_val,
                     input_manifest_sha256=sha(HUB/'input_manifest200.json'))
        splits.append(split)
        f = run/f'fold_{fold}'
        save(f/'split.json', split)
        for phase, train, val in [('inner', inner_train, inner_val), ('refit', outer_train, [])]:
            for sub in ['base', 'auxiliary']:
                d = f/phase/sub
                d.mkdir(parents=True, exist_ok=True)
                save(d/'split.json', dict(fold=fold, train_subjects=train,
                     validation_subjects=val, outer_test_subjects=outer_test,
                     protocol_phase=phase, selection_uses_outer_test=False))
            link(f/phase/'base/cache', SHARED/'geometry')
            link(f/phase/'auxiliary/signal_cache', SHARED/'signals')
    seen = collections.Counter(s for x in splits for s in x['outer_test_subjects'])
    assert len(seen) == 200 and set(seen.values()) == {1}
    save(run/'fivefold_split.json', dict(folds=splits, each_subject_tested_once=True,
                                        subject_disjoint=True))
    ready = run/'INPUTS_READY.json'
    binding = dict(input_manifest_sha256=sha(HUB/'input_manifest200.json'),
                   split_sha256=sha(run/'fivefold_split.json'), code_sha256=code_hashes)
    if ready.exists():
        assert load(ready)['binding'] == binding
        return
    checks = []
    for number, sid in enumerate(ids, 1):
        save(run/'status.json', dict(phase='auditing_input_caches_CPU', subject=sid,
             checked=number-1, total=200, gpus=0, updated_beijing=now()))
        g, s = SHARED/'geometry'/sid, SHARED/'signals'/sid
        gm, sm = load(g/'manifest.json'), load(s/'manifest.json')
        assert gm['source'] == sm['source'] == records[sid]['signature']
        assert gm['production_h5_sha256'] == records[sid]['sha256'] and sm['bitwise_verified']
        for key, digest in gm['cache_sha256'].items():
            assert sha(g/(key+'.npy')) == digest, (sid, key)
        for key in ['table', 'index']:
            assert sha(s/(key+'.npy')) == sm[key+'_sha256'], (sid, key)
        assert gm['rows'] == sm['rows'] == records[sid]['rows']
        checks.append(dict(subject=sid, geometry_manifest_sha256=sha(g/'manifest.json'),
                           signal_manifest_sha256=sha(s/'manifest.json')))
    # Exercise all 200-subject memmaps, not just a tiny-input FD smoke test.
    maps = []
    for sid in ids:
        maps.extend(np.load(SHARED/'geometry'/sid/(k+'.npy'), mmap_mode='r')
                    for k in ['xyz', 'labels', 'neighbors'])
        maps.extend(np.load(SHARED/'signals'/sid/(k+'.npy'), mmap_mode='r')
                    for k in ['table', 'index'])
    fd_count = len(list(Path('/proc/self/fd').iterdir()))
    assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] >= 8192 and len(maps) == 1000
    del maps
    gc.collect()
    save(ready, dict(complete=True, subjects=200, binding=binding, checked_caches=checks,
                     cpu_gpu_count=0, real_200_subject_fd_test=dict(passed=True, fd_count=fd_count),
                     completed_beijing=now()))


def components():
    import numpy as np
    import torch
    import torch.nn.functional as F
    import geometry_training as b
    import auxiliary_training as a
    return np, torch, F, b, a


def metric_key(metrics):
    return metrics['macro_f1'], metrics['weighted_f1'], metrics['accuracy']


def choose_evidence(results):
    # Fixed ordering resolves exact ties; outer-test metrics are not an argument.
    return max((k for k in VARIANTS if k.startswith('evidence_')),
               key=lambda k: metric_key(results[k]))


def should_improve(score, previous):
    return previous is None or score > previous + PROTOCOL['min_delta']


def geometry_pool(base_run, ids):
    np, torch, F, b, a = components()

    class UniformDiagnosticPool(b.Pool):
        def batches(self, batch, shuffle, random_seed, limit=None):
            rng = np.random.default_rng(random_seed)
            order = (rng.choice(self.length, min(limit, self.length), replace=False).astype(np.int32)
                     if limit is not None else np.arange(self.length, dtype=np.int32))
            if shuffle:
                rng.shuffle(order)
            for start in range(0, len(order), batch):
                ix = order[start:start+batch]
                if len(ix) == 1 and start:
                    continue
                if len(order)-start-batch == 1:
                    ix = order[start:]
                owners = np.searchsorted(self.offsets[1:], ix, side='right')
                tgt = np.empty((len(ix), 3, 25), np.float32)
                nei = np.empty((len(ix), 20, 3, 25), np.float32)
                ep, y = np.empty((len(ix), 6), np.float32), np.empty(len(ix), np.int64)
                for owner in np.unique(owners):
                    pos = np.flatnonzero(owners == owner)
                    rows, s = ix[pos]-self.offsets[owner], self.subjects[owner]
                    xyz = s['xyz'][rows]
                    tgt[pos] = xyz.transpose(0, 2, 1)
                    nei[pos] = s['xyz'][s['neighbors'][rows]].transpose(0, 1, 3, 2)
                    ep[pos] = xyz[:, [0, -1], :].reshape(-1, 6)
                    y[pos] = s['labels'][rows]
                yield tgt, nei, ep, y
    return UniformDiagnosticPool(base_run, ids)


def class_weights(ids, device):
    np, torch, F, b, a = components()
    counts = np.sum([load(SHARED/'geometry'/s/'manifest.json')['class_counts'] for s in ids], axis=0)
    assert (counts > 0).all()
    return torch.tensor(counts.sum()/(4*counts), dtype=torch.float32, device=device)


def make_model(variant, base):
    np, torch, F, b, a = components()
    cfg = VARIANTS[variant]
    model = a.model_for(cfg['method'], base)
    if cfg['method'] == 'dirichlet_evidence':
        model.max_correction = cfg['max_correction']
    return model


def atomic_torch_save(obj, path):
    import torch
    temp = path.with_name(path.name+'.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def preflight(run, device):
    """Real-input forward/backward, all variants, no trained weights retained."""
    np, torch, F, b, a = components()
    torch.set_num_threads(4)
    ids, _ = verified_inputs()
    f = run/'fold_1/inner/base'
    # CUDA check covers the real training batch and largest geometry eval batch.
    batch = 512 if device.type == 'cuda' else 64
    arrays = next(geometry_pool(f, [ids[0]]).batches(batch, False, 42))
    target, nei, ep, y = [torch.from_numpy(x).to(device) for x in arrays]
    s = SHARED/'signals'/ids[0]
    table, index = np.load(s/'table.npy', mmap_mode='r'), np.load(s/'index.npy', mmap_mode='r')
    bold = torch.from_numpy(table[index[:len(y)]].astype(np.float32)).to(device)
    b.seed(42)
    base = b.Neighbor3DLogits(4, 20).to(device)
    loss = F.cross_entropy(base(target, nei), y)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in base.parameters())
    opt = torch.optim.AdamW(base.parameters(), lr=1e-4)
    opt.step()
    base.zero_grad(set_to_none=True)
    del opt
    base.eval()
    with torch.inference_mode():
        z = base(target, nei).clone()
        if device.type == 'cuda':
            evaluation_logits = base(target.repeat(4, 1, 1), nei.repeat(4, 1, 1, 1))
            assert evaluation_logits.shape == (2048, 4) and torch.isfinite(evaluation_logits).all()
            del evaluation_logits
    frozen = {k: v.detach().clone() for k, v in base.state_dict().items()}
    methods = {}
    for variant in VARIANTS:
        a.seed(42)
        model = make_model(variant, base).to(device)
        # Nonzero output weights exercise the correction cap, rather than only zero initialization.
        if VARIANTS[variant]['method'] == 'dirichlet_evidence':
            with torch.no_grad():
                model.evidence_head[-1].weight.normal_(0, .02)
        model.eval()
        with torch.inference_mode():
            cached = model.forward_cached(z, ep, bold).softmax(1)
            direct = model(target, nei, ep, bold).exp()
        assert torch.allclose(cached, direct, atol=1e-4, rtol=1e-4), variant
        model.train()
        assert not model.frozen.training
        params = [p for p in model.parameters() if p.requires_grad]
        before = [p.detach().clone() for p in params]
        out = model.forward_cached(z, ep, bold)
        loss = F.cross_entropy(out, y)
        if VARIANTS[variant]['method'] == 'dirichlet_evidence':
            loss = loss + VARIANTS[variant]['auxiliary_weight'] * model.auxiliary_loss(y)
            assert model.last_correction.abs().max() <= VARIANTS[variant]['max_correction']
        opt = torch.optim.AdamW(params, lr=1e-4)
        opt.zero_grad()
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
        opt.step()
        assert any(not torch.equal(p, old) for p, old in zip(params, before))
        assert all(torch.equal(v, base.state_dict()[k]) for k, v in frozen.items())
        methods[variant] = dict(finite_loss=float(loss.detach()), cached_matches_direct=True,
                                 frozen_geometry_unchanged=True, parameters_updated=True)
    p = run/('cpu_preflight.json' if device.type == 'cpu' else 'gpu_preflight.json')
    memory = (dict(peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2,
                   peak_reserved_MiB=torch.cuda.max_memory_reserved()/1024**2,
                   allocator_limit_MiB=GPU_ALLOCATOR_LIMIT_MIB,
                   training_batch=512, geometry_evaluation_batch=2048)
              if device.type == 'cuda' else {})
    save(p, dict(passed=True, device=str(device), methods=methods, gpu_memory=memory,
                 soft_open_files_limit=resource.getrlimit(resource.RLIMIT_NOFILE)[0],
                 test_weights_discarded=True, completed_beijing=now()))


def train_one(run, fold, phase, variant=None, device=None):
    np, torch, F, b, a = components()
    device = device or torch.device('cuda:0')
    geometry = variant is None
    f = run/f'fold_{fold}'
    base_run, aux_run = f/phase/'base', f/phase/'auxiliary'
    split = load(base_run/'split.json')
    selection = load(f/'selection.json') if phase == 'refit' else None
    resolved = (selection['selected_evidence'] if variant == 'evidence_selected' else variant)
    d = base_run/'geometry' if geometry else aux_run/variant
    d.mkdir(parents=True, exist_ok=True)
    maximum = PROTOCOL['geometry_max_epochs' if geometry else 'auxiliary_max_epochs']
    epochs = (maximum if phase == 'inner' else
              selection['geometry_epoch'] if geometry else selection['inner_results'][resolved]['epoch'])
    weights = class_weights(split['train_subjects'], device)
    b.seed(42)
    base = b.Neighbor3DLogits(4, 20).to(device)
    cfg = dict(validation_batch_size=2048, source_B_run=str(base_run))
    if geometry:
        model = base
        train = geometry_pool(base_run, split['train_subjects'])
        val = geometry_pool(base_run, split['validation_subjects']) if phase == 'inner' else None
    else:
        base.load_state_dict(torch.load(base_run/'geometry/best.pth', map_location=device, weights_only=True))
        base.eval()
        # Validate the cached logits against this actual GPU before using the fast path.
        save(d/'gpu_cache_validation.json', a.validate_gpu_cache(base, aux_run, cfg, device))
        model = make_model(resolved, base).to(device)
        frozen = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
        train = a.Pool(aux_run, split['train_subjects'], cfg)
        val = a.Pool(aux_run, split['validation_subjects'], cfg) if phase == 'inner' else None
    parameters = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        dict(params=[p for p in parameters if p.ndim >= 2], weight_decay=.001),
        dict(params=[p for p in parameters if p.ndim < 2], weight_decay=0.)], lr=1e-4)
    # Fixed maximum horizon makes refit epoch k match the inner run's LR at epoch k.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=maximum)
    fingerprint = hashlib.sha256(json.dumps(dict(
        config=load(run/'config.json'), split=split, phase=phase, variant=variant,
        resolved_variant=resolved, selection=selection,
        base_sha256=None if geometry else sha(base_run/'geometry/best.pth')),
        sort_keys=True).encode()).hexdigest()
    history, best, bad, start, stopped = [], None, 0, 1, False
    resume = d/'latest_resume.pth'
    if resume.exists():
        ck = torch.load(resume, map_location=device, weights_only=False)
        assert ck['fingerprint'] == fingerprint
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        history, best, bad, start, stopped = ck['history'], ck['best'], ck['bad'], ck['epoch']+1, ck['stopped']
    for epoch in range(start, epochs+1):
        if stopped:
            break
        b.seed((42000 if geometry else 42) + epoch)
        model.train()
        began, steps, loss_sum, cls_sum, aux_sum = time.time(), 0, 0., 0., 0.
        save(d/'status.json', dict(phase='training', epoch=epoch, max_epochs=epochs,
             fold=fold, protocol_phase=phase, variant=variant or 'geometry', updated_beijing=now()))
        for arrays in train.batches(512, True, (42000 if geometry else 42)+epoch):
            tensors = [torch.from_numpy(x).to(device) for x in arrays]
            if geometry:
                tgt, nei, ep, y = tensors
                out = model(tgt, nei)
            else:
                z, ep, bold, y = tensors
                out = model.forward_cached(z, ep, bold)
            cls = F.cross_entropy(out, y, weight=weights)
            aux = (model.auxiliary_loss(y) if not geometry and VARIANTS[resolved]['method'] == 'dirichlet_evidence'
                   else torch.zeros((), device=device))
            loss = cls + (0. if geometry else VARIANTS[resolved]['auxiliary_weight']) * aux
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not geometry:
                torch.nn.utils.clip_grad_norm_(parameters, 5.)
            opt.step()
            steps += 1
            loss_sum += float(loss.detach())
            cls_sum += float(cls.detach())
            aux_sum += float(aux.detach())
            if steps == 1 or steps % 1000 == 0:
                save(d/'status.json', dict(phase='training', epoch=epoch, batch=steps,
                     max_epochs=epochs, mean_loss=loss_sum/steps, updated_beijing=now(),
                     gpu_memory=dict(allocated_MiB=torch.cuda.memory_allocated()/1024**2,
                         reserved_MiB=torch.cuda.memory_reserved()/1024**2,
                         peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2,
                         allocator_limit_MiB=GPU_ALLOCATOR_LIMIT_MIB) if device.type == 'cuda' else {}))
                print('BATCH', fold, phase, variant or 'geometry', epoch, steps, loss_sum/steps, flush=True)
        evaluate = (lambda pool, limit=None: b.evaluate(model, pool, device, weights, 2048, limit)
                    if geometry else a.evaluate(model, pool, device, weights, cfg, limit))
        save(d/'status.json', dict(phase='inner_validation' if phase == 'inner' else 'training_diagnostic',
                                   epoch=epoch, updated_beijing=now()))
        validation = evaluate(val) if val is not None else None
        diagnostic = evaluate(train, 100000)
        record = dict(epoch=epoch, training_eval=diagnostic, training_eval_full=False,
                      training_eval_fixed_random_subset=True, validation=validation,
                      online_classification_loss=cls_sum/steps, online_evidence_loss=aux_sum/steps,
                      online_total_loss=loss_sum/steps, seconds=time.time()-began)
        history.append(record)
        if phase == 'inner':
            if should_improve(validation['macro_f1'], None if best is None else best['macro_f1']):
                best = dict(epoch=epoch, **validation)
                bad = 0
                atomic_torch_save(model.state_dict(), d/'best.pth')
            else:
                bad += 1
            stopped = bad >= PROTOCOL['geometry_patience' if geometry else 'auxiliary_patience']
        scheduler.step()
        save(d/'metrics.json', dict(history=history, best=best, variant=variant or 'geometry',
             resolved_variant=resolved, phase=phase, outer_test_used=False,
             selection_metric='macro_f1', early_stopped=stopped))
        atomic_torch_save(dict(fingerprint=fingerprint, epoch=epoch, model=model.state_dict(),
             optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), history=history,
             best=best, bad=bad, stopped=stopped), resume)
        if not geometry:
            assert not model.frozen.training and all(torch.equal(v, base.state_dict()[k].cpu()) for k, v in frozen.items())
        print('EPOCH_COMPLETE', fold, phase, variant or 'geometry', epoch,
              json.dumps(validation if validation is not None else {'training_eval': diagnostic}), flush=True)
    assert history
    if phase == 'inner':
        assert best is not None and (stopped or len(history) == maximum)
        model.load_state_dict(torch.load(d/'best.pth', map_location=device, weights_only=True))
    else:
        assert len(history) == epochs and not stopped
        atomic_torch_save(model.state_dict(), d/'best.pth')  # fixed refit final, no outer selection
    model.eval()
    if geometry:
        subjects = split['train_subjects'] + (split['validation_subjects'] if phase == 'inner' else split['outer_test_subjects'])
        save(d/'status.json', dict(phase='building_frozen_geometry_cache', subjects=len(subjects)))
        b.frozen_cache(model, base_run, subjects, device, sha(d/'best.pth'))
        if phase == 'refit':
            outer = outer_evaluate(model, f, phase, device, weights, geometry=True)
            save(f/'outer_dmri.json', outer)
    elif phase == 'refit':
        outer = outer_evaluate(model, f, phase, device, weights, geometry=False)
        save(d/'outer_metrics.json', dict(variant=variant, resolved_variant=resolved,
             selected_epoch=epochs,
             evaluation='Outer held-out subjects; fixed refit final checkpoint', **outer))
    save(d/'COMPLETE.json', dict(complete=True, trained_epochs=len(history), best_inner=best,
         phase=phase, variant=variant or 'geometry', resolved_variant=resolved,
         weights_sha256=sha(d/'best.pth'), finished_beijing=now()))
    save(d/'status.json', dict(phase='complete', trained_epochs=len(history), updated_beijing=now()))


def outer_evaluate(model, f, phase, device, weights, geometry):
    """Outer test accessed only after selection.json has been locked."""
    np, torch, F, b, a = components()
    from sklearn.metrics import roc_auc_score
    assert phase == 'refit' and (f/'selection.json').exists()
    ids = load(f/'split.json')['outer_test_subjects']
    cfg = dict(source_B_run=str(f/phase/'base'), validation_batch_size=2048)
    overall = np.zeros((4, 4), np.int64)
    truths, probabilities, by_subject = [], [], []
    nll, brier, loss_sum, denom = 0., 0., 0., 0.
    bins_n, bins_p, bins_correct = np.zeros(15), np.zeros(15), np.zeros(15)
    model.eval()
    with torch.inference_mode():
        for sid in ids:
            pool = (geometry_pool(f/phase/'base', [sid]) if geometry else
                    a.Pool(f/phase/'auxiliary', [sid], cfg))
            conf = np.zeros((4, 4), np.int64)
            for arrays in pool.batches(2048, False, 42):
                tensors = [torch.from_numpy(x).to(device) for x in arrays]
                if geometry:
                    tgt, nei, ep, y = tensors
                    out = model(tgt, nei)
                else:
                    z, ep, bold, y = tensors
                    out = model.forward_cached(z, ep, bold)
                assert torch.isfinite(out).all()
                p = out.softmax(1)
                loss_sum += float(F.cross_entropy(out, y, weight=weights, reduction='sum'))
                denom += float(weights[y].sum())
                nll += float(F.cross_entropy(out, y, reduction='sum'))
                brier += float(((p - F.one_hot(y, 4))**2).sum())
                t, prob = y.cpu().numpy(), p.cpu().numpy()
                pred = prob.argmax(1)
                conf += np.bincount(4*t+pred, minlength=16).reshape(4, 4)
                confidence = prob.max(1)
                ix = np.minimum((confidence*15).astype(int), 14)
                bins_n += np.bincount(ix, minlength=15)
                bins_p += np.bincount(ix, weights=confidence, minlength=15)
                bins_correct += np.bincount(ix, weights=(pred == t), minlength=15)
                truths.append(t)
                probabilities.append(prob)
            overall += conf
            m = confusion_metrics(conf)
            by_subject.append(dict(subject=sid, **m))
            del pool
    truth, prob = np.concatenate(truths), np.concatenate(probabilities)
    auc = [float(roc_auc_score(truth == c, prob[:, c])) if np.any(truth == c) and np.any(truth != c) else None
           for c in range(4)]
    result = confusion_metrics(overall)
    result.update(loss=loss_sum/denom, macro_auc=float(np.mean([v for v in auc if v is not None])),
                  per_class_auc=auc, nll=nll/len(truth), brier=brier/len(truth),
                  ece_15bins=float(np.abs(bins_correct-bins_p).sum()/len(truth)),
                  subject_mean_accuracy=float(np.mean([m['accuracy'] for m in by_subject])),
                  subject_mean_macro_f1=float(np.mean([m['macro_f1'] for m in by_subject])),
                  subjects=by_subject, outer_subjects=ids, selection_sha256=sha(f/'selection.json'))
    return result


def confusion_metrics(conf):
    import numpy as np
    support, predicted, tp = conf.sum(1), conf.sum(0), conf.diagonal()
    f1 = np.divide(2*tp, support+predicted, out=np.zeros(4), where=support+predicted > 0)
    return dict(samples=int(conf.sum()), accuracy=float(tp.sum()/conf.sum()),
                weighted_f1=float(np.dot(support, f1)/support.sum()), macro_f1=float(f1.mean()),
                per_class_f1=f1.tolist(), per_class_recall=np.divide(tp, support, out=np.zeros(4), where=support > 0).tolist(),
                per_class_precision=np.divide(tp, predicted, out=np.zeros(4), where=predicted > 0).tolist(),
                class_totals=support.tolist(), correct_by_class=tp.tolist(), confusion=conf.tolist())


def lock_selection(f):
    if (f/'selection.json').exists():
        return
    results = {name: load(f/'inner/auxiliary'/name/'COMPLETE.json')['best_inner'] for name in VARIANTS}
    assert all(x['epoch'] >= 1 for x in results.values())
    save(f/'selection.json', dict(selected_evidence=choose_evidence(results),
         geometry_epoch=load(f/'inner/base/geometry/COMPLETE.json')['best_inner']['epoch'],
         inner_results=results, chosen_using='inner macro F1, tie-break weighted F1 then accuracy',
         min_delta=PROTOCOL['min_delta'], outer_test_used=False, locked_beijing=now()))


def jobs(run):
    output = [dict(key='gpu_preflight', fold=0, phase='preflight', variant='gpu',
                   marker=run/'gpu_preflight.json', deps=[])]
    for fold in range(1, 6):
        f = run/f'fold_{fold}'
        ig = f/'inner/base/geometry/COMPLETE.json'
        rg = f/'refit/base/geometry/COMPLETE.json'
        output.append(dict(key=f'f{fold}_inner_geometry', fold=fold, phase='inner', variant='geometry',
                           marker=ig, deps=[run/'gpu_preflight.json']))
        for name in VARIANTS:
            output.append(dict(key=f'f{fold}_inner_{name}', fold=fold, phase='inner', variant=name,
                               marker=f/'inner/auxiliary'/name/'COMPLETE.json', deps=[ig]))
        inner_markers = [f/'inner/auxiliary'/name/'COMPLETE.json' for name in VARIANTS]
        if all(p.exists() for p in inner_markers):
            lock_selection(f)
        output.append(dict(key=f'f{fold}_refit_geometry', fold=fold, phase='refit', variant='geometry',
                           marker=rg, deps=[f/'selection.json']))
        for name in PROTOCOL['final_arms']:
            output.append(dict(key=f'f{fold}_refit_{name}', fold=fold, phase='refit', variant=name,
                               marker=f/'refit/auxiliary'/name/'COMPLETE.json', deps=[rg]))
    return output


def summary(run):
    import numpy as np
    folds = []
    for fold in range(1, 6):
        f = run/f'fold_{fold}'
        item = dict(fold=fold, complete=False, methods={})
        if (f/'selection.json').exists():
            item['inner_selection'] = load(f/'selection.json')
        if (f/'outer_dmri.json').exists():
            item['methods']['dmri'] = load(f/'outer_dmri.json')
        for name in PROTOCOL['final_arms']:
            p = f/'refit/auxiliary'/name/'outer_metrics.json'
            if p.exists() and (p.parent/'COMPLETE.json').exists():
                item['methods'][name] = load(p)
        item['complete'] = len(item['methods']) == 4
        folds.append(item)
    paired = [x for x in folds if x['complete']]
    aggregate = {}
    if paired:
        for method in ['dmri'] + PROTOCOL['final_arms']:
            aggregate[method] = {}
            for metric in ['accuracy', 'weighted_f1', 'macro_f1', 'macro_auc', 'nll', 'brier', 'ece_15bins',
                           'subject_mean_accuracy', 'subject_mean_macro_f1']:
                values = [x['methods'][method][metric] for x in paired]
                aggregate[method][metric] = dict(mean=float(np.mean(values)),
                     std=float(np.std(values, ddof=1)) if len(values) > 1 else None, folds=len(values))
    report = dict(updated_beijing=now(), completed_paired_folds=len(paired), total_folds=5,
                  complete=len(paired) == 5, folds=folds, aggregate=aggregate,
                  primary='Outer held-out results for inner-selected Evidence versus matched dMRI/DirectSum/original Evidence',
                  class_order=['face', 'hand', 'leg', 'trunk'], caveat=PROTOCOL['caveat'])
    save(run/'comparison_summary.json', report)
    return report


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
    setup(run)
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
            assert report['complete']
            save(run/'ALL_5_FOLDS_COMPLETE.json', dict(complete=True, subjects=200, folds=5,
                 nested_selection_and_refit=True, finished_beijing=now()))
            save(run/'status.json', dict(phase='complete', completed_jobs=len(completed),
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


def main():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert hard >= 8192
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 8192), hard))
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, default=ROOT)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--fold', type=int)
    p.add_argument('--phase', choices=['inner', 'refit', 'preflight'])
    p.add_argument('--variant')
    args = p.parse_args()
    if args.worker:
        import torch
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        torch.set_num_threads(4)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(GPU_ALLOCATOR_LIMIT_MIB * 1024**2 / total, 0)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        if args.phase == 'preflight':
            preflight(args.run, torch.device('cuda:0'))
        else:
            train_one(args.run, args.fold, args.phase,
                      None if args.variant == 'geometry' else args.variant)
    else:
        supervise(args.run)


if __name__ == '__main__':
    main()
