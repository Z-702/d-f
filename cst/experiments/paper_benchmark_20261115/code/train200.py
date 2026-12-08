"""200 subjects, five disjoint folds, shared 30-epoch geometry + two 20-epoch arms.

Reuse the previously audited geometry and auxiliary trainers/model definitions.
Only this supervisor may schedule GPUs; all child processes see one device.
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
from pathlib import Path
import argparse
import collections
import datetime
import fcntl
import hashlib
import json
import signal
import subprocess
import sys
import time
import traceback

HUB = Path('/data01/zixi/ISBI/result/chcp200_msmt_wm3mm_20261109')
METHODS = ['paper_direct_sum', 'dirichlet_evidence']


def now():
    return str(datetime.datetime.utcnow() + datetime.timedelta(hours=8))


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024**2), b''):
            h.update(b)
    return h.hexdigest()


def link(path, target):
    path, target = Path(path), Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        assert path.resolve() == target.resolve(), str(path)
    else:
        assert not path.exists(), str(path)
        path.symlink_to(target, target_is_directory=target.is_dir())


def config(run):
    return json.loads((run/'config.json').read_text())


def fold_dir(run, fold):
    return run/('fold_'+str(fold))


def verified_inputs():
    marker = json.loads((HUB/'ALL_200_VERIFIED.json').read_text())
    manifest_path = HUB/'input_manifest200.json'
    m = json.loads(manifest_path.read_text())
    assert marker['complete'] and sha(manifest_path) == marker['input_manifest_sha256']
    ids = sorted(marker['subjects'])
    assert len(ids) == len(set(ids)) == m['subjects'] == len(m['records']) == 200
    files = sorted((HUB/'h5').glob('*.h5'))
    assert len(files) == 200 and {p.name.split('_')[0] for p in files} == set(ids)
    records = {v['subject']: v for v in m['records']}
    for sid in ids:
        record = records[sid]
        p = Path(record['signature']['path'])
        s = p.stat()
        assert s.st_size == record['signature']['size'] and s.st_mtime_ns == record['signature']['mtime_ns']
        assert record['timepoints'] == 288 and record['sampling_method'] == 'adaptive_surface_GM_r4_5_6_min3_all_mean_v1'
    return ids, records


def prepare(run):
    import h5py
    import numpy as np
    from sklearn.model_selection import KFold
    cfg = config(run)
    ids, records = verified_inputs()
    save(run/'status.json', dict(phase='preparing_200_subject_cache', updated_beijing=now(), gpus=0))
    splits = []
    for fold, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=42).split(ids), 1):
        train, val = [ids[i] for i in tr], [ids[i] for i in va]
        assert len(train)==160 and len(val)==40 and not set(train)&set(val)
        split = dict(seed=42, fold=fold, subjects=200, train_subjects=train,
                     validation_subjects=val, input_manifest_sha256=sha(HUB/'input_manifest200.json'),
                     evaluation='Subject-disjoint fivefold cross-validation; best-validation summaries are secondary to fixed-final-epoch results')
        splits.append(split)
        f = fold_dir(run, fold)
        for d in [f/'base', f/'auxiliary']:
            d.mkdir(parents=True, exist_ok=True)
            if (d/'split.json').exists():
                assert json.loads((d/'split.json').read_text()) == split
            save(d/'split.json', split)
        link(f/'base/cache', run/'cache')
        link(f/'auxiliary/signal_cache', run/'signal_cache')
        aux = dict(data_root=str(HUB), source_B_run=str(f/'base'), subjects=200, fold=fold,
                   methods=METHODS, epochs=20, batch_size=512, validation_batch_size=2048,
                   seed=42, optimizer='AdamW', learning_rate=1e-4, weight_decay=.001,
                   gradient_clip_norm=5, auxiliary_evidence_loss_weight=.1,
                   full_training_eval_every=5, training_eval_sample=100000,
                   early_stopping_enabled=False, cuda_memory_fraction=.35)
        aux['code_sha256']=cfg['code_sha256']
        save(f/'auxiliary/config.json', aux)
        save(f/'base/config.json', dict(subjects=200, fold=fold, base_epochs=30,
                                      seed=42, optimizer='AdamW', learning_rate=1e-4,
                                      weight_decay=.001, early_stopping=False,
                                      code_sha256=cfg['code_sha256']))
    counts = collections.Counter(s for x in splits for s in x['validation_subjects'])
    assert set(counts)==set(ids) and set(counts.values())=={1}
    save(run/'fivefold_split.json', dict(subjects=200, folds=splits,
                                       each_subject_validated_once=True, seed=42))
    for number, sid in enumerate(ids, 1):
        g, s = run/'cache'/sid, run/'signal_cache'/sid
        g.mkdir(parents=True, exist_ok=True)
        s.mkdir(parents=True, exist_ok=True)
        record = records[sid]
        if (g/'manifest.json').exists() and (s/'manifest.json').exists():
            gm=json.loads((g/'manifest.json').read_text())
            sm=json.loads((s/'manifest.json').read_text())
            assert gm['source']==record['signature'] and gm['production_h5_sha256']==record['sha256']
            for key, digest in gm['cache_sha256'].items(): assert sha(g/(key+'.npy'))==digest
            for key in ['table','index']: assert sha(s/(key+'.npy'))==sm[key+'_sha256']
            continue
        save(run/'status.json', dict(phase='preparing_200_subject_cache', subject=sid,
                                    prepared=number-1, total=200, gpus=0, updated_beijing=now()))
        with h5py.File(record['signature']['path'], 'r') as h:
            n=len(h['labels'])
            assert n==record['rows'] and h['features'].shape==(n,25,3)
            assert h['neighbor_indices'].shape==(n,20)
            arrays=dict(xyz=h['features'][:].astype(np.float32),
                        neighbors=h['neighbor_indices'][:].astype(np.int32),
                        labels=h['labels'][:].astype(np.int64), source_ids=h['source_streamline_indices'][:])
            assert h['endpoint_fmri_timeseries'].shape==(n,2,288)
            signals=h['endpoint_fmri_timeseries'][:]
            assert signals.dtype==np.float16
        checks={}
        for key, a in arrays.items():
            temp=g/(key+'.tmp')
            with temp.open('wb') as out: np.save(out,a,allow_pickle=False)
            temp.replace(g/(key+'.npy'))
            checks[key]=sha(g/(key+'.npy'))
        save(g/'manifest.json', dict(source=record['signature'], rows=n, cache_sha256=checks,
                                    production_h5_sha256=record['sha256'],
                                    class_counts=np.bincount(arrays['labels'],minlength=4).tolist()))
        rows=np.ascontiguousarray(signals.reshape(-1,288))
        _, first, inverse=np.unique(rows.view(np.dtype((np.void,576))).ravel(), return_index=True, return_inverse=True)
        table=rows[first].copy()
        index=inverse.reshape(-1,2).astype(np.int32)
        for begin in range(0,n,4096):
            assert table[index[begin:begin+4096]].tobytes()==signals[begin:begin+4096].tobytes()
        for key,a in [('table',table),('index',index)]:
            temp=s/(key+'.tmp')
            with temp.open('wb') as out: np.save(out,a,allow_pickle=False)
            temp.replace(s/(key+'.npy'))
        save(s/'manifest.json', dict(source=record['signature'], rows=n, bitwise_verified=True,
                                    unique_signals=len(table), table_sha256=sha(s/'table.npy'),
                                    index_sha256=sha(s/'index.npy'), source_ids_sha256=checks['source_ids']))
        print('PREPARED_SUBJECT',number,200,sid,n,flush=True)
    save(run/'INPUTS_READY.json', dict(complete=True, subjects=200,
         input_manifest_sha256=sha(HUB/'input_manifest200.json'), split_sha256=sha(run/'fivefold_split.json'),
         shared_cache_is_model_independent=True, prepared_beijing=now()))


def worker(run, fold, stage):
    import numpy as np
    import torch
    import geometry_training as b
    import auxiliary_training as a
    torch.set_num_threads(4)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.35,0)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    f=fold_dir(run,fold)
    base_run=f/'base'
    split=json.loads((base_run/'split.json').read_text())
    cfg=json.loads((f/'auxiliary/config.json').read_text())
    train, val=split['train_subjects'],split['validation_subjects']
    device=torch.device('cuda:0')
    if stage=='geometry':
        b.seed(42)
        model=b.Neighbor3DLogits(4,20).to(device)
        counts=np.sum([json.loads((base_run/'cache'/sid/'manifest.json').read_text())['class_counts'] for sid in train],axis=0)
        assert (counts>0).all()
        weights=torch.tensor(counts.sum()/(4*counts),dtype=torch.float32,device=device)
        fingerprint=hashlib.sha256(json.dumps(dict(config=json.loads((base_run/'config.json').read_text()),split=split),sort_keys=True).encode()).hexdigest()
        if not (base_run/'geometry/COMPLETE.json').exists():
            best=b.train_stage('geometry',model,b.Pool(base_run,train),b.Pool(base_run,val),
                               device,weights,base_run,30,fingerprint)
            checkpoint=torch.load(base_run/'geometry/latest_resume.pth',map_location='cpu',weights_only=False)
            assert checkpoint['epoch']==len(checkpoint['history'])==30 and not checkpoint['stopped']
            torch.save(checkpoint['model'],base_run/'geometry/final_epoch30.pth')
            save(base_run/'geometry/COMPLETE.json',best)
        model.load_state_dict(torch.load(base_run/'geometry/best.pth',map_location=device,weights_only=True))
        model.eval()
        b.frozen_cache(model,base_run,train+val,device,sha(base_run/'geometry/best.pth'))
        assert len(list((base_run/'frozen_logits').glob('*.json')))==200
        save(f/'auxiliary/inputs_ready.json',dict(complete=True,subjects=200,fold=fold,
             base_sha256=sha(base_run/'geometry/best.pth'),
             shared_signals_sha256=sha(run/'INPUTS_READY.json'),
             geometry_snapshot='best validation weighted F1 after all30 epochs'))
        save(base_run/'status.json',dict(phase='complete',fold=fold,trained_epochs=30,gpus=0))
    else:
        assert stage in METHODS
        a.train(f/'auxiliary',stage,cfg)
        d=f/'auxiliary'/stage
        m=json.loads((d/'metrics.json').read_text())
        assert len(m['history'])==20 and m['history'][-1]['epoch']==20
        checkpoint=torch.load(d/'latest_resume.pth',map_location='cpu',weights_only=False)
        assert checkpoint['epoch']==20 and not checkpoint['stopped']
        torch.save(checkpoint['model'],d/'final_epoch20.pth')
    save(f/(stage+'_DONE.json'),dict(complete=True,fold=fold,stage=stage,
         epochs=30 if stage=='geometry' else 20,finished_beijing=now()))


def summary(run):
    import numpy as np
    folds=[]
    for fold in range(1,6):
        f=fold_dir(run,fold)
        item=dict(fold=fold,complete=False,methods={})
        for name,p in [('dmri',f/'base/geometry/metrics.json')]+[(m,f/'auxiliary'/m/'metrics.json') for m in METHODS]:
            if p.exists():
                d=json.loads(p.read_text())
                item['methods'][name]=dict(completed_epochs=len(d['history']),best=d['best'],final=d['history'][-1]['validation'])
                if name=='dmri':item['methods'][name]['frozen_selected_checkpoint']=d['best']
        item['complete']=all((f/(s+'_DONE.json')).exists() for s in ['geometry']+METHODS)
        folds.append(item)
    complete=[x for x in folds if x['complete']]
    result=dict(updated_beijing=now(),total_folds=5,completed_paired_folds=len(complete),
                complete=len(complete)==5,folds=folds,
                comparison='Same subject splits and shared fold-specific geometry. Auxiliary fixed-final epoch primary; validation-selected best secondary. dMRI aggregate uses the exact selected frozen checkpoint shared by both arms; raw epoch30 is retained separately in each fold.',aggregate={})
    if complete:
        for selection in ['final','best']:
            result['aggregate'][selection]={}
            for method in ['dmri']+METHODS:
                values={}
                for metric in ['accuracy','weighted_f1','macro_f1','macro_auc']:
                    v=[x['methods'][method]['frozen_selected_checkpoint' if method=='dmri' else selection][metric] for x in complete]
                    values[metric]=dict(mean=float(np.mean(v)),std=float(np.std(v,ddof=1)),folds=len(v))
                result['aggregate'][selection][method]=values
    save(run/'comparison_summary.json',result)
    return result


def gpu_inventory():
    p=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu',
                      '--format=csv,noheader,nounits'],text=True,capture_output=True,check=True)
    result=[]
    for line in p.stdout.splitlines():
        i,u,used,free,util=[s.strip() for s in line.split(',')]
        result.append(dict(index=int(i),uuid=u,used=int(used),free=int(free),util=int(util)))
    return result


def owned_gpu_uuids():
    p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],
                     text=True,capture_output=True,check=True)
    result=set()
    for line in p.stdout.splitlines():
        try:
            pid,uuid=[s.strip() for s in line.split(',')]
            if Path('/proc/'+pid).stat().st_uid==os.getuid(): result.add(uuid)
        except (ValueError,FileNotFoundError,PermissionError):continue
    return result


def supervise(run):
    cfg=config(run)
    lock=(run/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # One project controller across run directories. Prevent accidental duplicate jobs.
    project_lock=Path('/data01/zixi/ISBI/code/.gpu_locks/train200_project.lock')
    project_lock.parent.mkdir(exist_ok=True)
    pl=project_lock.open('a')
    fcntl.flock(pl,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active={}
    def stop(signum,frame):
        for child,_,_ in active.values():
            if child.poll() is None: os.killpg(child.pid,signal.SIGTERM)
        for child,gl,out in active.values():
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            gl.close();out.close()
        save(run/'status.json',dict(phase='stopped',signal=signum,updated_beijing=now()))
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    prepare(run)
    jobs=[(fold,stage) for fold in range(1,6) for stage in ['geometry']+METHODS]
    failed=[]
    while True:
        for key,(child,gl,out) in list(active.items()):
            code=child.poll()
            if code is None:continue
            gl.close();out.close();del active[key]
            fold,stage=key
            if code or not (fold_dir(run,fold)/(stage+'_DONE.json')).exists():
                failed.append(dict(fold=fold,stage=stage,exit_code=code))
                print('JOB_FAILED',fold,stage,code,flush=True)
            else:print('JOB_COMPLETE',fold,stage,flush=True)
            summary(run)
        completed=[key for key in jobs if (fold_dir(run,key[0])/(key[1]+'_DONE.json')).exists()]
        if len(completed)==15:
            report=summary(run)
            assert report['complete'] and report['completed_paired_folds']==5
            save(run/'ALL_5_FOLDS_COMPLETE.json',dict(complete=True,subjects=200,folds=5,
                 geometry_epochs=30,auxiliary_epochs=20,methods=METHODS,finished_beijing=now()))
            save(run/'status.json',dict(phase='complete',completed_jobs=15,failed=failed,max_gpus=2,updated_beijing=now()))
            return
        failed_keys={(x['fold'],x['stage']) for x in failed}
        pending=[key for key in jobs if key not in completed and key not in active and key not in failed_keys]
        ready=[key for key in pending if key[1]=='geometry' or (fold_dir(run,key[0])/'geometry_DONE.json').exists()]
        # Finish each fold's paired auxiliaries promptly; otherwise start another backbone.
        ready.sort(key=lambda key:(key[1]=='geometry',key[0],key[1]))
        inventory=gpu_inventory()
        owned=owned_gpu_uuids()
        for gpu in inventory:
            if len(active)>=2 or not ready:break
            if gpu['index'] not in cfg['allowed_gpu_indices']:continue
            if any(Path(x[1].name).name==gpu['uuid']+'.lock' for x in active.values()):continue
            if len(owned|{gpu['uuid']})>2:continue
            if gpu['used']>=2048 or gpu['free']<12288 or gpu['util']>10:continue
            gl=(project_lock.parent/(gpu['uuid']+'.lock')).open('a')
            try:fcntl.flock(gl,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:gl.close();continue
            fold,stage=ready.pop(0)
            log=fold_dir(run,fold)/(stage+'.worker.log')
            out=log.open('ab',buffering=0)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'])
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--run',str(run),
                                    '--worker','--fold',str(fold),'--stage',stage],
                                   stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                                   env=env,start_new_session=True,close_fds=True)
            active[(fold,stage)]=(child,gl,out)
            owned.add(gpu['uuid'])
            save(fold_dir(run,fold)/(stage+'.launch.json'),dict(pid=child.pid,gpu=gpu,stage=stage,
                 fold=fold,started_beijing=now(),epochs=30 if stage=='geometry' else 20))
            print('START_JOB',fold,stage,'GPU',gpu['index'],'PID',child.pid,flush=True)
        summary(run)
        if not active and not ready and failed:
            save(run/'status.json',dict(phase='failed_requires_review',failed=failed,updated_beijing=now()))
            raise RuntimeError('One or more stage jobs failed; see per-fold worker logs')
        save(run/'status.json',dict(phase='running' if active else 'waiting_for_idle_GPU',
             active=[dict(fold=k[0],stage=k[1],pid=v[0].pid,gpu_uuid=Path(v[1].name).name[:-5]) for k,v in active.items()],
             completed_jobs=len(completed),total_jobs=15,failed=failed,max_gpus=2,
             allowed_gpu_indices=cfg['allowed_gpu_indices'],updated_beijing=now()))
        time.sleep(30)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--worker',action='store_true')
    p.add_argument('--fold',type=int,choices=range(1,6))
    p.add_argument('--stage',choices=['geometry']+METHODS)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    run=Path(args.run)
    if args.worker: worker(run,args.fold,args.stage)
    elif args.prepare_only: prepare(run)
    else: supervise(run)


if __name__=='__main__':
    try:main()
    except Exception:
        print(traceback.format_exc(),flush=True)
        if '--worker' not in sys.argv and '--run' in sys.argv:
            run=Path(sys.argv[sys.argv.index('--run')+1])
            detail=dict(phase='controller_failed',error=traceback.format_exc(),updated_beijing=now())
            save(run/'fatal_error.json',detail)
            save(run/'status.json',detail)
        raise
