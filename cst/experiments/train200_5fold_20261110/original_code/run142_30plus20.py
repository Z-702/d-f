"""Finish the original 30-epoch geometry schedule, then train two fresh 20-epoch auxiliaries."""
import os
os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMPY_MADVISE_HUGEPAGE='0')
import ctypes
ctypes.CDLL(None).prctl(41,1,0,0,0)
import sys,json,time,hashlib,subprocess,fcntl,signal,datetime,argparse
from pathlib import Path

def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def geometry_worker(run):
    import torch,numpy as np
    import run142_endpoint_B as b
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.35,0)
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    root=run/'base';cfg=json.loads((root/'config.json').read_text());split=json.loads((root/'split.json').read_text())
    ids=split['train_subjects'];val=split['validation_subjects'];device=torch.device('cuda:0')
    counts=np.sum([json.loads((root/'cache'/sid/'manifest.json').read_text())['class_counts'] for sid in ids],axis=0)
    weights=torch.tensor(counts.sum()/(4*counts),dtype=torch.float32,device=device)
    fp=hashlib.sha256(json.dumps(dict(config=cfg,split=split),sort_keys=True).encode()).hexdigest()
    b.seed(42);model=b.Neighbor3DLogits(4,20).to(device)
    if not (root/'geometry/COMPLETE.json').exists():
        result=b.train_stage('geometry',model,b.Pool(root,ids),b.Pool(root,val),device,weights,root,30,fp)
        x=torch.load(root/'geometry/latest_resume.pth',map_location='cpu',weights_only=False)
        assert x['epoch']==30 and len(x['history'])==30 and not x['stopped']
        torch.save(x['model'],root/'geometry/final_epoch30.pth')
        b.save(root/'geometry/COMPLETE.json',result)
    model.load_state_dict(torch.load(root/'geometry/best.pth',map_location=device,weights_only=True));model.eval()
    result=json.loads((root/'geometry/COMPLETE.json').read_text())
    b.save(root/'comparison.json',dict(geometry=result,class_order=['face','hand','leg','trunk']))
    b.save(root/'status.json',dict(phase='caching_frozen_geometry_logits',trained_epochs=30,selected_epoch=result['epoch']))
    b.frozen_cache(model,root,ids+val,device,b.sha(root/'geometry/best.pth'))
    assert len(list((root/'frozen_logits').glob('*.json')))==142
    b.save(root/'status.json',dict(phase='complete',trained_epochs=30,selected_epoch=result['epoch'],gpus=0))

def bind_signals(run):
    plan=json.loads((run/'pipeline_config.json').read_text());source=Path(plan['signal_source_run']);root=run/'base';aux=run/'auxiliary'
    split=json.loads((aux/'split.json').read_text());base_hash=sha(root/'geometry/best.pth')
    for sid in split['train_subjects']+split['validation_subjects']:
        previous=json.loads((source/'signal_cache'/sid/'manifest.json').read_text());geom=json.loads((root/'cache'/sid/'manifest.json').read_text());logit=json.loads((root/'frozen_logits'/(sid+'.json')).read_text())
        assert previous['bitwise_verified'] and previous['source']==geom['source'] and previous['rows']==geom['rows']
        assert previous['source_ids_sha256']==geom['cache_sha256']['source_ids'] and logit['base_sha256']==base_hash
        d=aux/'signal_cache'/sid;d.mkdir(parents=True,exist_ok=True)
        for name in ['table','index']:
            src=source/'signal_cache'/sid/(name+'.npy');assert sha(src)==previous[name+'_sha256']
            p=d/(name+'.npy')
            if not p.exists():p.symlink_to(src)
            else:assert p.resolve()==src.resolve()
        updated=dict(previous,base_sha256=base_hash,logits_sha256=logit['sha256'])
        save(d/'manifest.json',updated)
    save(aux/'signal_rebinding.json',dict(subjects=142,source=str(source),signal_values_unchanged=True,base_sha256=base_hash,selected_geometry_epoch=json.loads((root/'geometry/COMPLETE.json').read_text())['epoch']))

def inventory():
    p=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    result=[]
    for line in p.stdout.splitlines():
        i,u,used,free,util=[x.strip() for x in line.split(',')];result.append(dict(index=int(i),uuid=u,used=int(used),free=int(free),util=int(util)))
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--geometry-worker',action='store_true');a=parser.parse_args();run=Path(a.run)
    if a.geometry_worker:geometry_worker(run);return
    lock=(run/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    child=None
    def stop(signum,frame):
        if child is not None and child.poll() is None:child.terminate();child.wait()
        save(run/'status.json',dict(phase='paused',signal=signum));raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    if not (run/'base/status.json').exists() or json.loads((run/'base/status.json').read_text()).get('phase')!='complete':
        while True:
            launched=False
            for g in inventory():
                idle=g['used']<2048 and g['free']>=12288 and g['util']<=10
                shared=g['index']==3 and g['free']>=12288
                if not (idle or shared):continue
                folder=Path('/data01/zixi/ISBI/code/.gpu_locks');folder.mkdir(exist_ok=True);gl=(folder/(g['uuid']+'.lock')).open('a')
                try:fcntl.flock(gl,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:gl.close();continue
                with (run/'base/worker.log').open('ab',buffering=0) as out:
                    child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--run',str(run),'--geometry-worker'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g['index'])))
                    record=dict(phase='geometry_30epochs',pid=child.pid,gpu=g['index'],resume_from_epoch=12,target_epoch=30,max_gpus=2,started_beijing=str(datetime.datetime.now()))
                    save(run/'status.json',record);save(run/'base/launch.json',record);print('START_GEOMETRY',json.dumps(record),flush=True)
                    code=child.wait()
                gl.close();child=None;launched=True
                if code:save(run/'status.json',dict(phase='geometry_failed',exit_code=code));raise SystemExit(code)
                break
            if launched:break
            save(run/'status.json',dict(phase='waiting_for_geometry_gpu',max_gpus=2));time.sleep(30)
    save(run/'status.json',dict(phase='binding_existing_BOLD_to_new_geometry_cache',gpus=0));bind_signals(run)
    with (run/'auxiliary/nohup.log').open('ab',buffering=0) as out:
        child=subprocess.Popen([sys.executable,'-u',str(run/'code/run142_full_vs_evidence.py'),'--run',str(run/'auxiliary')],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        save(run/'auxiliary/launch.json',dict(pid=child.pid,run_dir=str(run/'auxiliary'),max_gpus=2,started_beijing=str(datetime.datetime.now())))
        save(run/'status.json',dict(phase='auxiliary_20epochs',pid=child.pid,max_gpus=2));print('START_AUXILIARY',child.pid,flush=True);code=child.wait()
    state=json.loads((run/'auxiliary/status.json').read_text())
    if code or state.get('failed'):save(run/'status.json',dict(phase='auxiliary_failed',exit_code=code,detail=state));raise SystemExit(code or 1)
    for method in ['paper_direct_sum','dirichlet_evidence']:
        state=json.loads((run/'auxiliary'/method/'status.json').read_text());assert state['completed_epochs']==20
    save(run/'status.json',dict(phase='complete',geometry_epochs=30,auxiliary_epochs=20,max_gpus=2))

if __name__=='__main__':main()
