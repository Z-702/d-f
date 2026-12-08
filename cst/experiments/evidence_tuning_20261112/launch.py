"""Server-side launch only after the CPU protocol smoke test passes."""
from pathlib import Path
import datetime
import fcntl
import json
import os
import subprocess
import time

RUN = Path('/data01/zixi/ISBI/result/chcp200_evidence_regularization_5fold_20261112')
OLD_ENTRY = '/data01/zixi/ISBI/result/chcp200_direct_evidence_30plus20_5fold_20261110/code/train200.py'
ENTRY = str(RUN/'code/regularization.py')


def main():
    assert json.loads((RUN/'protocol_smoke_test.json').read_text())['passed']
    for p in Path('/proc').iterdir():
        try:
            if p.name.isdigit() and p.stat().st_uid == os.getuid():
                args = (p/'cmdline').read_bytes().split(b'\0')
                assert OLD_ENTRY.encode() not in args, 'Old controller/worker still running'
                assert ENTRY.encode() not in args, 'New controller already running'
        except (OSError, ProcessLookupError):
            continue
    # Exercise the actual cross-run controller lock before starting a new process.
    with Path('/data01/zixi/ISBI/code/.gpu_locks/train200_project.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_UN)
    command = ['nohup', '/data01/zixi/ISBI/code/.venv/bin/python', '-u', ENTRY, '--run', str(RUN)]
    with (RUN/'nohup.log').open('ab', buffering=0) as out:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out,
                stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    launch = dict(pid=child.pid, command=command, log=str(RUN/'nohup.log'),
                  started_beijing=str(datetime.datetime.now()), maximum_gpus_total=2,
                  allowed_gpu_indices=[1, 2], soft_open_files_limit=8192,
                  protocol='200 subjects, fivefold inner selection +160-person outer refit',
                  old_controller_stopped=True, shared_gpu_allowed=True,
                  allocator_limit_MiB=2048, minimum_free_MiB=5120)
    if (RUN/'launch.json').exists():
        launch['previous_pid'] = json.loads((RUN/'launch.json').read_text())['pid']
    (RUN/'launch.json').write_text(json.dumps(launch, indent=2)+'\n')
    time.sleep(2)
    assert child.poll() is None, (RUN/'nohup.log').read_text()[-4000:]
    print(json.dumps(launch), flush=True)


if __name__ == '__main__':
    main()
