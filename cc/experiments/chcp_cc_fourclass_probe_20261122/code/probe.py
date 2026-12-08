"""Measure four Brainnetome endpoint classes on whole-CC tracking and task BOLD."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from datetime import datetime
import fcntl
from pathlib import Path
import os
import sys
import traceback

BASE=Path("/data01/zixi/ISBI/result")
sys.path.insert(0,str(BASE/"chcp_cc_motor_pilot_20261121/code"))
import cc_track as tracking
import cc_motor_pilot as cc
from cc_track import AF_RUN, af, read, save, digest

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import gamma

cc.BUNDLES=tracking.BUNDLES=("CC",)
SUBJECTS=("3001","3132","3183")
AREAS=("A4ul","A4ll","A1/2/3ulhf","A1/2/3ll")
ACTS=("lh","rh","lf","rf")
DESIGN=(*ACTS,"t","cue")
OFFSETS=np.arange(4,22)


def isolate_motor(sid,bold):
    root=af.RAW/sid/"MNINonLinear/Results/tfMRI_Motor_AP"
    n=288
    tr=.71
    times=np.arange(n)*tr
    fine=np.arange(0,n*tr+40,.1)
    hr_time=np.arange(0,40,.1)
    h=gamma.pdf(hr_time,6)-gamma.pdf(hr_time,16)/6
    h/=h.max()
    tasks,windows=[],[]
    for action in DESIGN:
        events=np.loadtxt(root/"EVs"/(action+".txt"),ndmin=2)
        box=np.zeros(len(fine))
        for onset,length,amplitude in events:
            box[(fine>=onset)&(fine<onset+length)]+=amplitude
        tasks.append(np.interp(times,fine,.1*fftconvolve(box,h)[:len(fine)]))
        windows.append([onset/tr+OFFSETS for onset,_,_ in events
                        if onset/tr+OFFSETS[-1]<=n-1])
    assert all(len(w)==2 for w in windows[:len(ACTS)])
    tasks=np.column_stack(tasks)
    motion=np.loadtxt(root/"Movement_Regressors.txt",ndmin=2)
    assert motion.shape[0]==n and np.isfinite(motion).all()
    m=(motion-motion.mean(0))/np.maximum(motion.std(0),1e-8)
    columns=np.arange(1,int(np.floor(2*n*tr/128))+1)
    dct=np.cos(np.pi*(np.arange(n)[:,None]+.5)*columns/n)
    nuisance=np.c_[np.ones(n),np.linspace(-1,1,n),m,dct]
    clean=tasks-nuisance@np.linalg.lstsq(nuisance,tasks,rcond=None)[0]
    assert np.linalg.matrix_rank(clean)==len(DESIGN)
    beta=np.linalg.lstsq(clean,bold.T,rcond=None)[0]
    noise=bold.T-clean@beta
    profiles=[]
    for i in range(len(ACTS)):
        conditioned=noise+clean[:,i:i+1]*beta[i]
        segments=[]
        for indices in windows[i]:
            start=np.floor(indices).astype(int)
            stop=np.minimum(start+1,n-1)
            fraction=(indices-start)[:,None]
            segments.append(conditioned[start]*(1-fraction)+conditioned[stop]*fraction)
        profiles.append(np.mean(segments,axis=0).T)
    features=np.stack(profiles,axis=1).astype(np.float32)
    assert features.shape==(len(bold),4,18) and np.isfinite(features).all()
    return features


def scan(run,sid,source,binding):
    r=cc.obtain(run,sid,source,binding)
    folder=run/"subjects"/sid
    with np.load(folder/"eligible_fibers.npz",allow_pickle=False) as z:
        names=z["CC_parcels"]
        selected=np.column_stack([(names==[a+"_L",a+"_R"]).all(1) for a in AREAS])
        assert np.max(np.sum(selected,axis=1),initial=0)<=1
        mask=selected.any(1)
        profiles={}
        for side in "LR":
            index=np.unique(z["CC_"+side+"_bold_index"][mask])
            signal=z[side+"_BOLD"][index]
            if len(index):
                profiles[side]=list(isolate_motor(sid,signal).shape)
            else:
                profiles[side]=[0,4,18]
    return dict(subject=sid,tracked=r["bundles"]["CC"]["tracked"],
                four_classes=dict(zip(AREAS,selected.sum(0).tolist())),separate_task_profiles=profiles)


def main(run):
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=run/"protocol.json"
        manifest=AF_RUN/"input_manifest.json"
        proof=read(AF_RUN/"ALL_200_BRAINNETOME_VERIFIED.json")
        assert proof["complete"] and digest(manifest)==proof["manifest_sha256"]
        source=read(manifest)["subjects"]
        assert set(SUBJECTS)<=set(source)
        protocol=dict(subjects=list(SUBJECTS),candidate="whole CC",tracks=tracking.N_TRACKS,
              classes=list(AREAS),motor_conditions=list(ACTS),source_sha256=digest(manifest),
              code_sha256=digest(Path(__file__)),gpus=0)
        if path.exists():
            assert read(path)==protocol
        else:
            save(path,protocol)
        save(run/"launch.json",dict(pid=os.getpid(),started=str(datetime.now()),gpus=0))
        passed,failed={},{}
        with ProcessPoolExecutor(max_workers=3) as pool:
            futures={pool.submit(scan,run,s,source[s],digest(path)):s for s in SUBJECTS}
            for f in as_completed(futures):
                sid=futures[f]
                try:
                    passed[sid]=f.result()
                    print(passed[sid],flush=True)
                except Exception:
                    failed[sid]=traceback.format_exc()
                    print(sid,failed[sid],flush=True)
                save(run/"status.json",dict(phase="processing",verified=len(passed),failed=len(failed),total=len(SUBJECTS)))
        save(run/"summary.json",dict(complete=not failed,subjects=passed,failed=failed,finished=str(datetime.now())))
        save(run/"status.json",dict(phase="complete" if not failed else "needs_review",
                                     verified=len(passed),failed=len(failed),total=len(SUBJECTS)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    main(p.parse_args().run)
