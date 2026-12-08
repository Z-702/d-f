"""Apply LanA >=20% to both HO25 endpoints and run the matched Accuracy Gate."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from pathlib import Path
import sys
import traceback

SINGLE = Path("/data01/zixi/ISBI/result/chcp_af_ho_lana20_accuracy_gate_20261204")
sys.path.insert(0, str(SINGLE / "code"))
from run_intersection import DK, LANA, THRESHOLD, core, digest, nib, np, read, save

CORE_SOURCE = Path(core.__file__).resolve()


def configure(run, wrapper):
    source = SINGLE/"protocol.json"
    marker = SINGLE/"HO_INPUTS_200_COMPLETE.json"
    plan = read(source)
    old = read(marker)
    assert old["complete"] and old["binding"]==digest(source)
    assert len(plan["subjects"]) == 200 and set(plan["subjects"]) == set(old["subjects"])
    assert plan["lana_broca_threshold"] == THRESHOLD
    plan.update(label_definition="Broca=HO25 IFGop/IFGtri intersect native LanA >=20%; "
                "pSTG=HO25 posterior STG intersect native LanA >=20%; same valid AF endpoint rows",
                lana_pstg_threshold=THRESHOLD,
                input_hashes={str(x):digest(x) for x in (wrapper, CORE_SOURCE, source, marker,
                                                       DK/"BOLD_200_COMPLETE.json")})
    path=run/"protocol.json"
    if path.exists():
        assert read(path)==plan
    else:
        save(path,plan)
    return plan,digest(path)


def filter_pstg(run, sid, old, anatomy_hash, binding):
    out = run/"labels"/f"{sid}.npz"
    marker = out.with_suffix(".json")
    if marker.exists():
        record=read(marker)
        assert record["binding"]==binding and record["sha256"]==digest(out)
        return record
    source = SINGLE/"labels"/f"{sid}.npz"
    anat = DK/"anatomy"/sid/"L/labels.npz"
    lana = LANA/"subjects"/sid/"lh.LanA_probability.mgh"
    assert digest(source)==old["sha256"] and digest(anat)==anatomy_hash
    assert digest(lana)==old["lana_surface_sha256"]
    prob = np.asanyarray(nib.load(lana).dataobj).reshape(-1)
    with np.load(source,allow_pickle=False) as a,np.load(anat,allow_pickle=False) as ep:
        rows, y0, broca, pstg=[a[k] for k in ("rows","labels","broca_native","pstg_native")]
        assert np.array_equal(rows,ep["source_streamline"][rows]) and len(prob)==len(pstg)
        side=ep["frontal_side"][rows]
        assert np.isin(side,(0,1)).all() and (ep["endpoint_distance_mm"][rows]<=3).all()
        post_vertex=ep["vertex"][rows,1-side]
        assert np.array_equal((y0&2)>0,pstg[post_vertex])
    temporal=pstg&(prob>=THRESHOLD)
    y=(y0&1)+2*temporal[post_vertex].astype(np.int8)
    assert np.array_equal(y&1,y0&1) and not (((y&2)>0)&((y0&2)==0)).any()
    temp=out.with_suffix(".tmp.npz")
    np.savez_compressed(temp,rows=rows,labels=y,broca_native=broca,pstg_native=temporal)
    temp.replace(out)
    rec=dict(subject=sid,binding=binding,sha256=digest(out),rows=len(rows),
             counts=np.bincount(y,minlength=4).tolist(),changed_pstg=int(np.count_nonzero(y!=y0)))
    save(marker,rec)
    return rec


def prepare(run, plan, binding, status):
    out = run/"HO_INPUTS_200_COMPLETE.json"
    if out.exists():
        x=read(out)
        assert x["complete"] and x["binding"]==binding and set(x["subjects"])==set(plan["subjects"])
        return x
    (run/"labels").mkdir(exist_ok=True)
    prior=read(SINGLE/"HO_INPUTS_200_COMPLETE.json")["subjects"]
    dk=read(DK/"BOLD_200_COMPLETE.json")["records"]
    records={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(filter_pstg,run,s,prior[s],dk[s]["anatomy_sha256"]["L"],binding)
              for s in plan["subjects"]]
        for job in as_completed(jobs):
            x=job.result()
            records[x["subject"]]=x
            if len(records)%10==0:
                status(run,"preparing_both_intersections",prepared=len(records),total=200)
    counts=np.sum([a["counts"] for a in records.values()],axis=0).tolist()
    assert len(records)==200 and counts==[695651,211950,88071,22615]
    assert all(x["counts"][1]+x["counts"][3]>0 and x["counts"][2]+x["counts"][3]>0
               for x in records.values())
    for f in plan["folds"]:
        for role in core.ROLES:
            assert min(np.sum([records[s]["counts"] for s in f[role]],axis=0))>0
    x=dict(complete=True,binding=binding,count=200,subjects=records,counts=counts,rows=sum(counts),
           broca_hits=counts[1]+counts[3],pstg_hits=counts[2]+counts[3],
           removed_pstg_hits=sum(x["changed_pstg"] for x in records.values()))
    save(out,x)
    return x


if __name__=="__main__":
    core.configure,core.prepare = configure,prepare
    core.__file__=str(Path(__file__).resolve())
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
