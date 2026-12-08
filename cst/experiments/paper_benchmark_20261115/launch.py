"""Launch the authorized benchmark after passing the disposable CPU test."""
from pathlib import Path
import os
import json
import fcntl
import subprocess
import datetime
import time

RUN=Path('/data01/zixi/ISBI/result/chcp200_paper_benchmark_20261115')
ENTRY=str(RUN/'code/paper_benchmark.py')


def main():
    assert json.loads((RUN/'protocol_smoke_test.json').read_text())['passed']
    existing=[]
    for p in Path('/proc').iterdir():
        try:
            if p.name.isdigit() and p.stat().st_uid==os.getuid():
                args=(p/'cmdline').read_bytes().split(b'\0')
                if any(a.endswith((b'regularization.py',b'train200.py',b'paper_benchmark.py')) for a in args):
                    existing.append(dict(pid=int(p.name),args=[a.decode(errors='replace') for a in args if a]))
        except OSError:
            pass
    assert not existing, existing
    with Path('/data01/zixi/ISBI/code/.gpu_locks/train200_project.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_UN)
    cmd=['nohup','/data01/zixi/ISBI/code/.venv/bin/python','-u',ENTRY,'--run',str(RUN)]
    with (RUN/'nohup.log').open('ab',buffering=0) as log:
        proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
             start_new_session=True,close_fds=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    launch=dict(pid=proc.pid,command=cmd,started_beijing=str(datetime.datetime.now()),
        run=str(RUN),log=str(RUN/'nohup.log'),maximum_gpus_total=2,allowed_gpu_indices=[1,2],
        shared_gpu_allowed=True,allocator_limit_MiB=2048,minimum_free_MiB=5120,
        soft_open_files_limit=8192,available_rows=13,scheduled_gpu_stages=66,
        pending_source='paper-specific supervised DMVFC variant',paper_table1_rows=10,
        geometry_epochs=30,auxiliary_epochs=20,optimizer='Adam',no_early_stopping=True)
    (RUN/'launch.json').write_text(json.dumps(launch,indent=2)+'\n')
    time.sleep(2)
    assert proc.poll() is None,(RUN/'nohup.log').read_text()[-4000:]
    print(json.dumps(launch),flush=True)


if __name__=='__main__':
    main()
