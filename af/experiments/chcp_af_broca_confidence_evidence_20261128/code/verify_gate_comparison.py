"""Independently check held-out scores and estimate subject-cluster paired intervals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

PHASE1=Path("/data01/zixi/ISBI/result/chcp_af_broca_temperature_phase1_20261128")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, logits):
    pred=logits.argmax(1)
    margin=logits[:,1]-logits[:,0]
    return dict(accuracy=accuracy_score(y,pred),
                balanced_accuracy=balanced_accuracy_score(y,pred),
                macro_f1=f1_score(y,pred,average="macro"),
                rank_auc_from_raw_margin=roc_auc_score(y,margin))


def aggregate_bootstrap(matrix,index):
    # Shape is [subjects, class, {reference_correct, comparison_correct, total}].
    pool=matrix[index].sum(axis=1)
    recall_diff=(pool[:,:,1]-pool[:,:,0])/pool[:,:,2]
    acc_diff=(pool[:,:,1]-pool[:,:,0]).sum(axis=1)/pool[:,:,2].sum(axis=1)
    return dict(accuracy_ci95=np.quantile(acc_diff,[.025,.975]).tolist(),
                balanced_accuracy_ci95=np.quantile(recall_diff.mean(axis=1),[.025,.975]).tolist(),
                recall_ci95_by_class=np.quantile(recall_diff,[.025,.975],axis=0).T.tolist())


def verify(run):
    plan=read(run/"protocol.json")
    result=read(run/"comparison_summary.json")
    if result["complete"]:
        assert read(run/"ALL_5_FOLDS_COMPLETE.json")["summary_sha256"]==digest(run/"comparison_summary.json")
    conditions=("dmri_calibrated","gate_zero","gate_real")
    mapping={}
    strata={arm:[] for arm in conditions[1:]}
    for fold in result["folds"]:
        n=fold["fold"]
        folder=run/f"fold_{n}"
        data=folder/"held_out.npz"
        assert fold["prediction_sha256"]==digest(data)
        split=next(x for x in plan["folds"] if x["fold"]==n)
        with np.load(data,allow_pickle=False) as z:
            y,s=z["labels"],z["subject"]
            assert {plan["subjects"][i] for i in np.unique(s)}==set(split["test_subjects"])
            assert not ({plan["subjects"][i] for i in np.unique(s)}&set(split["calibration_subjects"]))
            preds={}
            for arm in conditions:
                logits=z[arm]
                check=metrics(y,logits)
                assert all(np.isclose(v,fold["models"][arm][k],atol=1e-8,rtol=0) for k,v in check.items())
                preds[arm]=logits.argmax(1)==y
            raw_path=PHASE1/f"fold_{n}/held_out.npz"
            if raw_path.exists():
                with np.load(raw_path,allow_pickle=False) as upstream:
                    assert np.array_equal(y,upstream["labels"]) and np.array_equal(s,upstream["subject"])
                    raw=upstream["dmri_T1"]
                    margin=np.abs(raw[:,1]-raw[:,0])
                for arm in conditions[1:]:
                    correct=preds[conditions[0]]
                    final=preds[arm]
                    bins=(margin<np.log(4.),(margin>=np.log(4.))&(margin<4.),margin>=4.)
                    strata[arm].append([(int(m.sum()),int((m&~correct&final).sum()),
                                         int((m&correct&~final).sum())) for m in bins])
            for sid in np.unique(s):
                assert sid not in mapping
                take=s==sid
                mapping[int(sid)]=dict(total=np.bincount(y[take],minlength=2).tolist(),
                                       **{k:np.bincount(y[take&v],minlength=2).tolist() for k,v in preds.items()})
        for arm in ("gate_zero","gate_real"):
            p=read(folder/arm/"complete.json")
            assert len(p["history"])==plan["epochs"] and p["weights_sha256"]==digest(folder/arm/"weights.pt")
    subjects=len(mapping)
    assert subjects==40*len(result["folds"])
    if result["complete"]:
        assert subjects==200 and sum(sum(v["total"]) for v in mapping.values())==sum(plan["counts"])
    idx=np.random.default_rng(20261128).integers(0,subjects,(5000,subjects))
    output=dict(subjects=subjects,folds=[x["fold"] for x in result["folds"]],complete=result["complete"],contrasts={})
    output["raw_confidence_strata"]={arm:{"completed_upstream_folds":len(data),
         "bins_under_80_80_to_98_2_and_over_98_2":np.sum(data,axis=0).tolist() if data else [],
         "columns":["total","corrected","spoiled"]} for arm,data in strata.items()}
    for ref,arm in (("dmri_calibrated","gate_real"),("dmri_calibrated","gate_zero"),("gate_zero","gate_real")):
        m=np.array([[r[ref],r[arm],r["total"]] for r in mapping.values()]).transpose(0,2,1)
        total=m.sum(axis=0)
        delta=total[:,1]-total[:,0]
        stats=dict(accuracy_delta=float(delta.sum()/total[:,2].sum()),
                   balanced_accuracy_delta=float(np.mean(delta/total[:,2])),
                   recall_delta_by_class=(delta/total[:,2]).tolist(),net_correct=int(delta.sum()),
                   **aggregate_bootstrap(m,idx))
        output["contrasts"][f"{arm}_minus_{ref}"]=stats
    (run/"paired_subject_verification.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    verify(p.parse_args().run)
