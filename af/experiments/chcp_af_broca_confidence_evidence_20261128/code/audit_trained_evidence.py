"""Inspect original Phase 1 Evidence on its saved held-out logits."""
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

VOLUME=Path("/data01/zixi/ISBI/result/chcp_af_broca_volume200_20261126")
PHASE=VOLUME.parent/"chcp_af_broca_temperature_phase1_20261128"
sys.path.insert(0,str(VOLUME/"code"))
import train_volume200 as original


def run_fold(fold,plan,subjects,trainer,torch):
    source=PHASE/f"fold_{fold}"
    model_path=source/"evidence"/"weights.pt"
    proof=original.read(source/"evidence"/"complete.json")
    assert original.digest(model_path)==proof["weights_sha256"]
    pool=original.Pool(torch,[VOLUME/"inputs"/s/"features.npz" for s in subjects])
    with np.load(source/"held_out.npz",allow_pickle=False) as data:
        raw,cal,fused=(data[k] for k in ("dmri_T1","dmri_temperature","evidence_temperature"))
        y,groups=(data[k] for k in ("labels","subject"))
    indices=np.array([plan["subjects"].index(s) for s in subjects])
    assert np.array_equal(indices[pool.subject.numpy()],groups) and np.array_equal(y,pool.y.numpy())
    model=original.language.bilateral.evidence(trainer,trainer.original.Neighbor3DLogits(2,k=20))
    model.load_state_dict(torch.load(model_path,map_location="cpu",weights_only=True))
    model.eval()
    rng=np.random.default_rng(20261128+fold)
    perm=np.arange(len(y))
    for j in np.unique(groups):
        g=np.flatnonzero(groups==j)
        perm[g]=rng.permutation(g)
    assert np.array_equal(groups[perm],groups)
    raw_z=torch.from_numpy(cal)
    base=cal.argmax(1)==y
    raw_confidence=1./(1+np.exp(-np.minimum(np.abs(raw[:,1]-raw[:,0]),80)))
    modes={}
    unaltered=None

    for name in ("stored_real","shuffle_within_subject","zero_at_inference"):
        chunks=[]
        gates=[]
        with torch.inference_mode():
            for batch in trainer.index_batches(torch.arange(len(y))):
                z,coord,signal=pool.evidence(batch,raw_z)
                if name=="shuffle_within_subject":
                    signal=pool.b[perm[batch.numpy()]]
                elif name=="zero_at_inference":
                    signal=torch.zeros_like(signal)
                chunks.append(model.forward_cached(z,coord,signal))
                evidence=model._alpha-1.
                strength=evidence.sum(1)
                prior=model.log_prior_strength.exp().clamp(.1,100.)
                gates.append(strength/(strength+model._alpha.shape[1]*prior))
        zz=torch.cat(chunks).numpy()
        p=zz.argmax(1)
        absmargin=zz[:,1]-zz[:,0]
        g=torch.cat(gates).numpy()
        if name=="stored_real":
            np.testing.assert_allclose(zz,fused,rtol=1e-5,atol=2e-6)
            unaltered=p
        hit=p==y
        fix=~base&hit
        harm=base&~hit
        modes[name]=dict(accuracy=float(hit.mean()),balanced_accuracy=float(balanced_accuracy_score(y,p)),
                         auc=float(roc_auc_score(y,absmargin)),corrected=int(fix.sum()),
                         spoiled=int(harm.sum()),net=int(fix.sum()-harm.sum()),
                         different_labels_vs_stored_real=int((p!=unaltered).sum()),
                         mean_reliability=float(g.mean()),
                         reliability_median_on_corrected=float(np.median(g[fix])),
                         reliability_median_on_spoiled=float(np.median(g[harm])),
                         median_reliability_on_high_confidence_spoiled=float(np.median(g[harm & (raw_confidence>=.982)])))
    return dict(fold=fold,rows=len(y),modes=modes,
                dmri_accuracy=float(base.mean()),
                high_confidence_saturated_softmax=int((raw_confidence>=.982).sum()))


def main():
    trainer,torch=original.language.bilateral.torch_modules()
    plan=original.read(PHASE/"protocol.json")
    cases=[]
    for f in (1,2):
        split=plan["folds"][f-1]
        keep=set(split["test_subjects"])
        chosen=[sid for sid in plan["subjects"] if sid in keep]
        result=run_fold(f,plan,chosen,trainer,torch)
        print(result,flush=True)
        cases.append(result)
    original.save(Path.cwd()/"original_evidence_signal_audit.json",
                  dict(folds=cases,inference_perturbation_only=True,
                       training_conditions="both endpoint coordinates and true two-endpoint Story/Math BOLD",
                       controls="within-subject permutation of whole endpoint BOLD pairs; all-zero BOLD at inference",
                       calibration_test_folds_already_viewed=True,gpus=0))


if __name__=="__main__":
    main()
