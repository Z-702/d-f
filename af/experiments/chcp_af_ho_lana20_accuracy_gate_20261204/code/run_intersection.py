"""Gate Evidence with the verified HO pSTG label and HO–LanA Broca intersection."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import sys
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import nibabel as nib
import numpy as np

ROOT = Path("/data01/zixi/ISBI/result")
HO = ROOT / "chcp_af_ho200_accuracy_gate_20261203"
LANA = ROOT / "chcp_af_lana_wm3mm200_20261130"
DK = ROOT / "chcp_af_dk200_bold4_20261129"
sys.path.insert(0, str(HO / "code"))
import run_ho_gate as core

THRESHOLD = .20
CORE_CODE = Path(core.__file__).resolve()
read, save, digest = core.read, core.save, core.digest


def configure(run, wrapper):
    source = HO / "protocol.json"
    old = read(source)
    inputs = HO / "HO_INPUTS_200_COMPLETE.json"
    ho = read(inputs)
    finished = read(HO / "ALL_5_FOLDS_COMPLETE.json")
    assert finished["complete"] and finished["binding"] == digest(source)
    assert finished["summary_sha256"] == digest(HO / "comparison_summary.json")
    assert ho["complete"] and ho["binding"] == digest(source)
    lp = LANA / "INPUTS_200_VERIFIED.json"
    lana = read(lp)
    assert lana["complete"] and set(old["subjects"]) == set(lana["records"]) == set(ho["subjects"])
    assert len(old["subjects"]) == len(set(old["subjects"])) == 200
    assert sorted(s for f in old["folds"] for s in f["test"]) == sorted(old["subjects"])
    config = dict(old)
    config.update(label_definition="Broca=HO25 IFGop/IFGtri intersect LanA fsaverage left >= .20 on native "
                  "FreeSurfer vertices; pSTG=unchanged HO25; reuse matched endpoint rows and distances",
                  lana_broca_threshold=THRESHOLD,
                  primary="pooled held-out Accuracy, Real-BOLD Gate versus matched intersection-label dMRI",
                  input_hashes={str(p):digest(p) for p in (wrapper, CORE_CODE, source, inputs, lp,
                                                        DK/"BOLD_200_COMPLETE.json")})
    dest = run/"protocol.json"
    if dest.exists():
        assert read(dest) == config
    else:
        save(dest,config)
    return config,digest(dest)


def prep_subject(run, sid, ho_record, anatomy_hash, binding):
    file = run / "labels" / f"{sid}.npz"
    marker = file.with_suffix(".json")
    if marker.exists():
        x = read(marker)
        assert x["binding"] == binding and x["sha256"] == digest(file)
        return x
    ho = HO / "labels" / f"{sid}.npz"
    anatomy = DK / "anatomy" / sid / "L/labels.npz"
    surface = LANA / "subjects" / sid / "lh.LanA_probability.mgh"
    assert digest(ho) == ho_record["sha256"] and digest(anatomy) == anatomy_hash
    lana = np.asanyarray(nib.load(surface).dataobj).reshape(-1)
    assert np.isfinite(lana).all() and 0 <= lana.min() <= lana.max() <= 1
    with np.load(ho,allow_pickle=False) as z,np.load(anatomy,allow_pickle=False) as a:
        rows = z["rows"]
        old = z["labels"]
        broca = z["broca_native"]
        pstg = z["pstg_native"]
        assert len(lana)==len(broca)==len(pstg)
        assert np.array_equal(rows,a["source_streamline"][rows])
        side = a["frontal_side"][rows]
        assert np.isin(side,[0,1]).all() and (a["endpoint_distance_mm"][rows]<=3).all()
        vertices = np.take_along_axis(a["vertex"][rows],np.column_stack((side,1-side)),axis=1)
    broca_target=broca&(lana>=THRESHOLD)
    assert broca_target.any() and np.array_equal((old&1)>0,broca[vertices[:,0]])
    assert np.array_equal((old&2)>0,pstg[vertices[:,1]])
    y=(old&2)+broca_target[vertices[:,0]].astype(np.int8)
    assert np.array_equal(y&2,old&2) and not (((y&1)>0)&((old&1)==0)).any()
    temp = file.with_suffix(".tmp.npz")
    np.savez_compressed(temp,rows=rows,labels=y,broca_native=broca_target,pstg_native=pstg)
    temp.replace(file)
    result = dict(subject=sid,rows=len(rows),binding=binding,sha256=digest(file),
                  lana_surface_sha256=digest(surface),counts=np.bincount(y,minlength=4).tolist(),
                  old_counts=np.bincount(old,minlength=4).tolist(),
                  broca_removed=int((((old&1)>0)&((y&1)==0)).sum()),
                  broca_roi_vertices=int(broca_target.sum()),pstg_roi_vertices=int(pstg.sum()))
    save(marker,result)
    return result


def prepare(run, plan, binding, status):
    marker = run/"HO_INPUTS_200_COMPLETE.json"
    if marker.exists():
        q=read(marker)
        assert q["complete"] and q["binding"]==binding and set(q["subjects"])==set(plan["subjects"])
        return q
    labels=run/"labels"
    labels.mkdir(exist_ok=True)
    before=read(HO/"HO_INPUTS_200_COMPLETE.json")["subjects"]
    anatomy=read(DK/"BOLD_200_COMPLETE.json")["records"]
    records={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(prep_subject,run,s,before[s],anatomy[s]["anatomy_sha256"]["L"],binding)
              for s in plan["subjects"]]
        for job in as_completed(jobs):
            q=job.result()
            records[q["subject"]]=q
            if len(records)%10==0:
                status(run,"preparing_intersection",prepared=len(records),total=200)
    assert len(records)==200 and sum(r["rows"] for r in records.values())==1018287
    counts=np.sum([r["counts"] for r in records.values()],axis=0)
    assert counts[1]+counts[3]==234565 and counts[2]+counts[3]==126437
    assert all(x["counts"][1]+x["counts"][3]>0 and x["counts"][2]+x["counts"][3]>0 for x in records.values())
    for f in plan["folds"]:
        for role in core.ROLES:
            assert min(np.sum([records[s]["counts"] for s in f[role]],axis=0))>0
    q=dict(complete=True,binding=binding,count=200,rows=int(counts.sum()),counts=counts.tolist(),
           subjects=records,unchanged_pstg_hits=int(counts[2]+counts[3]),
           broca_hits=int(counts[1]+counts[3]),removed_broca_hits=sum(x["broca_removed"] for x in records.values()))
    save(marker,q)
    return q


if __name__=="__main__":
    entry = Path(__file__).resolve()
    core.configure = configure
    core.prepare = prepare
    # Dispatch child workers through the same definition and bind the original training code above.
    core.__file__ = str(entry)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--worker",nargs=2)
    args=parser.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    if args.worker:
        core.work(args.run,int(args.worker[0]),args.worker[1])
    else:
        with (args.run/"controller.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                core.controller(args.run)
            except Exception:
                core.status(args.run,"failed",error=traceback.format_exc())
                raise
