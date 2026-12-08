"""Prepare three verified threshold sets once and run sequential HO–LanA Gate benchmarks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from sklearn.metrics import f1_score

ROOT = Path("/data01/zixi/ISBI/result")
HO = ROOT / "chcp_af_ho200_accuracy_gate_20261203"
REFERENCE = ROOT / "chcp_af_ho_lana20_both_accuracy_gate_20261204"
LANA = ROOT / "chcp_af_lana_wm3mm200_20261130"
LANA_CHECKS = ROOT / "chcp_af_ho_lana20_accuracy_gate_20261204"
PILOT = ROOT / "chcp_af_ho_lana_bold_pilot5_20261203"
sys.path[:0] = [str(HO/"code"),str(PILOT/"code")]
import run_ho_gate as core
from ho_pilot import DK, RAW, HO_NII, HO_XML, atlas

read, save, digest = core.read, core.save, core.digest
TRAINER = Path(core.__file__).resolve()
SCRIPT = Path(__file__).resolve()
VARIANTS = {"ho20_lana30": (20,.30,201264,100053),
            "ho25_lana30": (25,.30,184837,86630),
            "ho20_lana20": (20,.20,255430,127606)}


def configure(run, entry):
    src = REFERENCE/"protocol.json"
    ref = read(REFERENCE/"ALL_5_FOLDS_COMPLETE.json")
    assert ref["complete"] and ref["binding"] == digest(src)
    assert ref["summary_sha256"] == digest(REFERENCE/"comparison_summary.json")
    original = read(src)
    h, l, _, _ = VARIANTS[run.name]
    original.update(threshold=h,lana_broca_threshold=l,lana_pstg_threshold=l,
                    label_definition=f"both native surface endpoints use HO {h}% and LanA >= {l:.2f}",
                    threshold_search="fixed exploratory variants from a prior 200-person BOLD screening",
                    primary="paired held-out Real-BOLD Gate versus dMRI on these labels",
                    input_hashes={str(p):digest(p) for p in
                                  (entry,TRAINER,src,HO_NII,HO_XML,HO/"HO_INPUTS_200_COMPLETE.json",
                                   LANA_CHECKS/"HO_INPUTS_200_COMPLETE.json",DK/"BOLD_200_COMPLETE.json")})
    path = run/"protocol.json"
    if path.exists():
        assert read(path) == original
    else:
        save(path,original)
    return original,digest(path)


def prep_subject(campaign, sid, inv, volumes, anatomy_digest, seed_labels, lana_digest, bindings):
    targets = {name:campaign/name/"labels"/f"{sid}.npz" for name in VARIANTS}
    if all(p.with_suffix(".json").exists() for p in targets.values()):
        existing = {m:read(p.with_suffix(".json")) for m,p in targets.items()}
        assert all(x["binding"]==bindings[m] and x["sha256"]==digest(targets[m])
                   for m,x in existing.items())
        return sid,existing
    p = HO/"labels"/f"{sid}.npz"
    anat = DK/"anatomy"/sid/"L/labels.npz"
    lan = LANA/"subjects"/sid/"lh.LanA_probability.mgh"
    assert digest(p)==seed_labels and digest(anat)==anatomy_digest and digest(lan)==lana_digest
    with np.load(p,allow_pickle=False) as z,np.load(anat,allow_pickle=False) as a:
        rows, anchor_broca, anchor_pstg = [z[k] for k in ("rows","broca_native","pstg_native")]
        assert np.array_equal(rows,a["source_streamline"][rows])
        side=a["frontal_side"][rows]
        assert np.isin(side,[0,1]).all() and (a["endpoint_distance_mm"][rows]<=3).all()
        endpoint = np.take_along_axis(a["vertex"][rows],np.column_stack((side,1-side)),axis=1)
    t1=RAW/sid/"T1w"
    mesh=RAW/sid/"MNINonLinear/Native"/f"{sid}.L.midthickness.native.surf.gii"
    xyz=nib.load(mesh).agg_data("pointset")
    allowed=np.zeros(len(xyz),dtype=bool)
    allowed[nib.freesurfer.read_label(str(t1/sid/"label/lh.cortex.label"))]=True
    allowed &= xyz[:,0]<0
    s_coordinates=nib.affines.apply_affine(inv,xyz).T
    maps={name:map_coordinates(volumes[name],s_coordinates,order=1,mode="constant")
          for name in ("IFGop","IFGtri","pSTG")}
    frontal=np.maximum(maps["IFGop"],maps["IFGtri"])
    posterior=maps["pSTG"]
    assert np.array_equal(anchor_broca,allowed&(frontal>=25))
    assert np.array_equal(anchor_pstg,allowed&(posterior>=25))
    function=np.asanyarray(nib.load(lan).dataobj).reshape(-1)
    assert len(function)==len(xyz) and np.isfinite(function).all() and 0<=function.min()<=function.max()<=1
    rec={}
    for name,(h,l,_,_) in VARIANTS.items():
        keep=allowed & (function>=l)
        broca,pstg=keep&(frontal>=h),keep&(posterior>=h)
        code=broca[endpoint[:,0]].astype(np.int8)+2*pstg[endpoint[:,1]]
        out=targets[name]
        tmp=out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,rows=rows,labels=code,broca_native=broca,pstg_native=pstg)
        tmp.replace(out)
        rec[name]=dict(subject=sid,rows=len(rows),binding=bindings[name],sha256=digest(out),
                       counts=np.bincount(code,minlength=4).tolist())
        save(out.with_suffix(".json"),rec[name])
    return sid,rec


def verified_inputs(run, plan, binding, status):
    marker=read(run/"HO_INPUTS_200_COMPLETE.json")
    assert marker["complete"] and marker["binding"]==binding
    assert marker["rows"]==1018287 and set(marker["subjects"])==set(plan["subjects"])
    return marker


def prepare_all(campaign):
    plans,bindings={},{}
    for name in VARIANTS:
        run=campaign/name
        (run/"labels").mkdir(parents=True,exist_ok=True)
        plans[name],bindings[name]=configure(run,SCRIPT)
    ids=plans[next(iter(VARIANTS))]["subjects"]
    assert len(ids)==len(set(ids))==200
    if all((campaign/m/"HO_INPUTS_200_COMPLETE.json").exists() for m in VARIANTS):
        for m in VARIANTS:
            verified_inputs(campaign/m,plans[m],bindings[m],core.status)
        return
    ho=read(HO/"HO_INPUTS_200_COMPLETE.json")["subjects"]
    bold=read(DK/"BOLD_200_COMPLETE.json")["records"]
    lan=read(LANA_CHECKS/"HO_INPUTS_200_COMPLETE.json")["subjects"]
    assert set(ho)==set(bold)==set(lan)==set(ids)
    aff,volumes,_=atlas()
    inv=np.linalg.inv(aff)
    records={m:{} for m in VARIANTS}
    core.status(campaign,"preparing_all_labels",prepared=0,total=200)
    with ThreadPoolExecutor(max_workers=4) as pool:
        subjects=[pool.submit(prep_subject,campaign,sid,inv,volumes,bold[sid]["anatomy_sha256"]["L"],
                              ho[sid]["sha256"],lan[sid]["lana_surface_sha256"],bindings) for sid in ids]
        for n,task in enumerate(subjects,1):
            sid,rec=task.result()
            for mode,x in rec.items():
                records[mode][sid]=x
            if n%20==0:
                core.status(campaign,"preparing_all_labels",prepared=n,total=200)
    for mode,recs in records.items():
        counts=np.sum([x["counts"] for x in recs.values()],axis=0).tolist()
        expected=VARIANTS[mode][2:]
        assert (counts[1]+counts[3],counts[2]+counts[3])==expected
        assert sum(counts)==1018287
        for f in plans[mode]["folds"]:
            for role in core.ROLES:
                assert min(np.sum([recs[s]["counts"] for s in f[role]],axis=0))>0
        out=campaign/mode/"HO_INPUTS_200_COMPLETE.json"
        save(out,dict(complete=True,binding=bindings[mode],count=200,rows=sum(counts),
                      counts=counts,broca_hits=expected[0],pstg_hits=expected[1],subjects=recs))


def completed_record(run):
    marker=read(run/"ALL_5_FOLDS_COMPLETE.json")
    path=run/"comparison_summary.json"
    assert marker["complete"] and marker["summary_sha256"]==digest(path)
    summary=read(path)
    assert len(summary["folds"])==5
    weighted={name:{model:[] for model in core.ARMS} for name in ("four_class","Broca","pSTG")}
    seen=set()
    for fold in summary["folds"]:
        x=run/f'fold_{fold["fold"]}'/"held_out.npz"
        assert digest(x)==fold["prediction_sha256"]
        with np.load(x,allow_pickle=False) as z:
            subject=set(np.unique(z["subject"]))
            assert len(subject)==40 and not (seen&subject)
            seen.update(subject)
            y=z["labels"]
            for model in core.ARMS:
                pred=z[model].argmax(1)
                for label,bit in (("four_class",3),*core.ENDS.items()):
                    weighted[label][model].append(float(f1_score(y&bit,pred&bit,average="weighted")))
    assert len(seen)==200 and sum(f["rows"] for f in summary["folds"])==1018287
    for name in weighted:
        for model,values in weighted[name].items():
            summary["summary"][name][model]["weighted_f1"]={
                "mean":float(np.mean(values)), "sd":float(np.std(values,ddof=1))}
    labels=read(run/"HO_INPUTS_200_COMPLETE.json")
    return dict(labels=labels["counts"],metrics=summary["summary"],paired=summary["paired_accuracy"])


def campaign(run):
    prepare_all(run)
    results={"ho25_lana20_baseline":completed_record(REFERENCE)}
    for name in VARIANTS:
        task=run/name
        if not (task/"ALL_5_FOLDS_COMPLETE.json").is_file():
            core.status(run,"running_variant",active=name,completed=list(results)[1:])
            with (task/"nohup.log").open("a") as log:
                process=subprocess.Popen([sys.executable,"-u",str(SCRIPT),str(task),"--variant"],
                                         stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                def stop(signum, _):
                    process.terminate()
                    raise SystemExit(128+signum)
                signal.signal(signal.SIGTERM,stop)
                assert process.wait()==0, f"variant {name} failed"
        results[name]=completed_record(task)
        save(run/"comparison_summary.json",dict(ordered_variants=list(VARIANTS),results=results,
                                                  complete=len(results)==1+len(VARIANTS)))
    save(run/"ALL_VARIANTS_COMPLETE.json",dict(complete=True,variants=list(VARIANTS),
          summary_sha256=digest(run/"comparison_summary.json")))
    core.status(run,"complete",completed=list(VARIANTS))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--variant",action="store_true")
    parser.add_argument("--worker",nargs=2)
    args=parser.parse_args()
    run=args.run.resolve()
    run.mkdir(parents=True,exist_ok=True)
    core.configure,core.prepare = configure,verified_inputs
    core.__file__=str(SCRIPT)
    if args.worker:
        core.work(run,int(args.worker[0]),args.worker[1])
    else:
        with (run/"controller.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                (core.controller if args.variant else campaign)(run)
            except Exception:
                core.status(run,"failed",error=traceback.format_exc())
                raise
