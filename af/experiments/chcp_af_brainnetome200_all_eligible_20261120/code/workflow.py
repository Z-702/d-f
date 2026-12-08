"""One detached controller, with training gated on the exact 200 verified inputs."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import traceback

import prepare_brainnetome as prep


def status(run, phase, **fields):
    data = dict(phase=phase, pid=os.getpid(), updated=str(datetime.now()), gpus=0, **fields)
    prep.save(run/"workflow_status.json", data)
    print(data, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--training", action="store_true")
    args = p.parse_args()
    run = args.run
    if args.preflight or args.training:
        import train_brainnetome as training
        training.setup_cpu()
        if args.preflight:
            training.preflight(run)
        else:
            training.train(run)
        return
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch = dict(pid=os.getpid(), started=str(datetime.now()), run=str(run),
            entry=str(Path(__file__).resolve()), cpu_workers=prep.WORKERS, gpus=0, log=str(run/"nohup.log"))
        prep.save(run/"launch.json", launch)
        prep.save(run/"training_status.json", dict(phase="queued_for_200_verified_subjects", gpus=0))
        try:
            status(run, "preflight")
            items, binding = prep.plan(run)
            case = next(x for x in items if x["subject"] == "3001")
            prep.subject(run, case, binding)
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--run", str(run)]
            subprocess.run([*cmd, "--preflight"], check=True)
            status(run, "preparing", target=200, reuse_native=sum("reuse" in x for x in items))
            prep.prepare(run, items, binding)
            assert prep.read(run/"ALL_200_BRAINNETOME_VERIFIED.json")["complete"]
            status(run, "training")
            subprocess.run([*cmd, "--training"], check=True)
            assert prep.read(run/"ALL_5_FOLDS_COMPLETE.json")["complete"]
            status(run, "complete")
        except Exception:
            status(run, "failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
