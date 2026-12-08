"""Track CC candidates from the existing CHCP MSMT-CSD and TractSeg data."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

import nibabel as nib

RESULT = Path("/data01/zixi/ISBI/result")
AF_RUN = RESULT/"chcp_af_brainnetome200_all_eligible_20261120"
sys.path.insert(0,str(AF_RUN/"code"))
from prepare_brainnetome import SHARED, af, read, save, digest, check_shared

BUNDLES = ("CC_4","CC_5")
N_TRACKS = 6000
TRACK_CPUS = 2


def track(run,sid):
    folder=run/"subjects"/sid
    folder.mkdir(parents=True,exist_ok=True)
    source=af.BASE/"tracking_work"/sid
    peaks=source/"msmt_fod/peaks.nii.gz"
    components=("TOM","endings_segmentations","bundle_segmentations")
    required=[peaks]
    for component in components:
        link=folder/component
        real=source/"tractseg"/component
        if not link.exists():
            link.symlink_to(real,target_is_directory=True)
        assert link.resolve()==real.resolve()
        for bundle in BUNDLES:
            suffixes=("_b","_e") if component=="endings_segmentations" else ("",)
            required.extend(real/(bundle+s+".nii.gz") for s in suffixes)
    inputs=[af.sig(p) for p in required]
    marker=folder/"tracking_complete.json"
    with (folder/"tracking.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if marker.exists():
            record=read(marker)
            assert record["inputs"]==inputs
            assert all(record["bundles"][k]["sha256"]==digest(folder/"tracts"/(k+".tck")) for k in BUNDLES)
            return record
        cmd=[af.TRACK,"-i",str(peaks),"-o",str(folder),"--tracking_dir","tracts",
             "--bundles",",".join(BUNDLES),"--nr_fibers",str(N_TRACKS),
             "--tracking_format","tck","--nr_cpus",str(TRACK_CPUS)]
        env=dict(os.environ,PATH=af.MR+":"+os.environ.get("PATH",""),OMP_NUM_THREADS="1",
                 MRTRIX_RNG_SEED=str(20261121+int(sid)))
        with (folder/"tracking.log").open("ab",buffering=0) as log:
            subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
        report={}
        for k in BUNDLES:
            p=folder/"tracts"/(k+".tck")
            n=int(nib.streamlines.load(str(p),lazy_load=True).header["count"])
            assert 0<n<=N_TRACKS,(sid,k,n)
            report[k]=dict(count=n,sha256=digest(p))
        record=dict(subject=sid,inputs=inputs,bundles=report,requested_tracks=N_TRACKS)
        save(marker,record)
        return record


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--subject",required=True)
    args=parser.parse_args()
    ids,_,_=check_shared(SHARED)
    assert args.subject in ids
    print(track(args.run,args.subject),flush=True)
