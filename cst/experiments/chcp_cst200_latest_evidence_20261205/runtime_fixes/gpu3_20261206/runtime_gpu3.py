"""Schedule unchanged CST workers on authorized physical GPU1/2/3, <=2 total.

Adopt the already-running first-fold worker without interrupting its epoch.
Only the old supervisor is replaced; training code, protocol, data and RNG stay.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
from pathlib import Path
import argparse,fcntl,json,resource,signal,subprocess,sys,time,traceback

RUN=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(RUN/'code'))
import run_cst as core

POLICY=Path(__file__).with_name('runtime_policy.json')
ADOPTION=Path(__file__).with_name('adoption.json')
ALLOWED=(1,2,3)

def process(pid):
    p=Path('/proc')/str(pid)
    try:
        stat=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,owner=p.stat().st_uid,state=stat[0],start_ticks=stat[19],
                    argv=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v])
    except (FileNotFoundError,ProcessLookupError):return None

class Adopted:
    def __init__(self,record,run,binding):
        self.record=record;self.pid=record['pid'];self.run=run;self.binding=binding
    def poll(self):
        p=process(self.pid)
        if p and p['start_ticks']==self.record['start_ticks'] and p['state']!='Z':return None
        marker=self.run/f"fold_{self.record['fold']}/COMPLETE.json"
        if marker.exists():
            m=core.read(marker)
            if m['complete'] and m['binding']==self.binding:return 0
        return 1
    def terminate(self):
        if self.poll() is None:os.kill(self.pid,signal.SIGTERM)

def inventory():
    q=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free',
                               '--format=csv,noheader,nounits'],text=True)
    return [(int(i),u.strip(),int(f)) for i,u,f in (x.split(',') for x in q.splitlines()) if int(i) in ALLOWED]

def status(run,phase,**fields):
    fields.update(allowed_gpu_indices=list(ALLOWED),max_gpus_total=2,max_gpu_workers_total=2,
                  min_free_mib=5120,allocator_mib=2048,runtime_policy=str(POLICY))
    core.status(run,phase,**fields)

def validate(run):
    policy=core.read(POLICY)
    assert policy['allowed_gpu_indices']==list(ALLOWED) and policy['max_gpus_total']==2
    assert policy['wrapper_sha256']==core.digest(Path(__file__))
    plan,binding=core.configure(run)
    assert binding==policy['unchanged_training_binding']
    assert core.read(run/'INPUTS_READY.json')['binding']==binding
    assert core.read(run/'cpu_preflight.json')['passed'] and core.read(run/'integration_test.json')['passed']
    records=core.read(ADOPTION)['workers']
    for a in records:
        assert a['gpu_index'] in ALLOWED
        p=process(a['pid'])
        if p is not None and p['state']!='Z':
            assert p['owner']==os.getuid() and p['start_ticks']==a['start_ticks']
            assert p['argv']==a['argv']
            assert '--worker' in p['argv'] and str(run/'code/run_cst.py') in p['argv']
            assert p['argv'][-2:]==[str(a['fold']),a['uuid']]
    return plan,binding,records

def controller(run):
    plan,binding,records=validate(run); active={};failures=[]
    def stop(sig,_):
        for p,_,_,_ in active.values():p.terminate()
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    with (run/'controller.lock').open('a') as local,(core.LOCKS/'train200_project.lock').open('a') as project:
        fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for a in records:
            p=Adopted(a,run,binding)
            if p.poll() is None:
                lock=(core.LOCKS/(a['uuid']+'.lock')).open('a')
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                log=(run/f"fold_{a['fold']}.log").open('a')
                active[a['uuid']]=(p,lock,log,a['fold'])
                print('ADOPTED_LIVE_WORKER',a['pid'],a['fold'],a['gpu_index'],flush=True)
            elif p.poll()!=0:
                print('ADOPTED_WORKER_EXITED_WITHOUT_COMPLETION; use epoch resume',a['pid'],flush=True)
        # Protect the adopted card while waiting for global admission. Monitor
        # and release its reservation on exit, so another legitimate controller
        # cannot schedule a third worker or get stuck behind a stale reservation.
        while True:
            try:
                fcntl.flock(project,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                for uuid,(p,lock,log,n) in list(active.items()):
                    code=p.poll()
                    if code is not None:
                        lock.close();log.close();del active[uuid]
                        if code:failures.append(dict(fold=n,pid=p.pid,exit=code))
                status(run,'waiting_for_project_gpu_lock',completed_folds=core.summarize(run,binding),
                    active={u:dict(pid=p.pid,fold=n,adopted=True) for u,(p,_,_,n) in active.items()},
                    failures=failures,gpu_inventory=inventory(),
                    note='Current fold continues; additional workers wait for shared project admission')
                time.sleep(25)
        busy={n for _,_,_,n in active.values()}
        todo=[n for n in range(1,6) if n not in busy and not (run/f'fold_{n}/COMPLETE.json').exists()]
        while todo or active:
            for uuid,(p,lock,log,n) in list(active.items()):
                code=p.poll()
                if code is not None:
                    lock.close();log.close();del active[uuid]
                    if code:failures.append(dict(fold=n,pid=p.pid,exit=code))
            devices=inventory()
            for i,uuid,free in sorted(devices,key=lambda x:x[2],reverse=True):
                if failures or not todo or free<5120 or uuid in active or len(active)>=2:continue
                lock=(core.LOCKS/(uuid+'.lock')).open('a')
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:lock.close();continue
                current={u:f for _,u,f in inventory()}
                own=core.owned_processes(); owned=set().union(*own.values()) if own else set()
                if current[uuid]<5120 or uuid in owned or len(own)>=2 or len(set(active)|owned|{uuid})>2:
                    lock.close();continue
                n=todo.pop(0);log=(run/f'fold_{n}.log').open('a')
                command=[sys.executable,'-u',str(run/'code/run_cst.py'),str(run),'--worker',str(n),uuid]
                p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid))
                active[uuid]=(p,lock,log,n)
                core.save(run/f'launch_fold_{n}.json',dict(pid=p.pid,gpu=i,uuid=uuid,started_beijing=core.now(),
                    runtime_policy=str(POLICY),unchanged_training_binding=binding))
                print('START_WORKER',n,i,p.pid,flush=True)
            done=core.summarize(run,binding)
            status(run,'training' if active else 'waiting_for_GPU',completed_folds=done,pending=todo,
                active={u:dict(pid=p.pid,fold=n,adopted=isinstance(p,Adopted)) for u,(p,_,_,n) in active.items()},
                failures=failures,gpu_inventory=inventory())
            if failures and not active:raise RuntimeError(failures)
            if todo or active:time.sleep(25)
        assert core.summarize(run,binding)==5;status(run,'complete',completed_folds=5)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--validate-only',action='store_true');args=cli.parse_args()
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard) if hard!=-1 else 8192,hard))
    if args.validate_only:
        plan,binding,records=validate(RUN)
        print(json.dumps(dict(passed=True,binding=binding,adopt_workers=records,inventory=inventory())))
    else:
        try:controller(RUN)
        except Exception:status(RUN,'failed',error=traceback.format_exc());raise
