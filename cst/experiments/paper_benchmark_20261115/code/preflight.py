"""Disposable real-input GPU checks. Never writes or reuses trained weights."""
import os
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import json
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
import geometry_training as b
import auxiliary_training as a
from train200 import verified_inputs,save


def main():
    run=Path(__file__).resolve().parent.parent
    ids,records=verified_inputs()
    splits=list(KFold(5,shuffle=True,random_state=42).split(ids))
    seen=[]
    for tr,va in splits:
        assert len(tr)==160 and len(va)==40 and not set(tr)&set(va)
        seen.extend(ids[i] for i in va)
    assert len(seen)==len(set(seen))==200
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.35,0)
    device=torch.device('cuda:0')
    sid=ids[0]
    with h5py.File(records[sid]['signature']['path'],'r') as h:
        xyz=h['features'][:].astype(np.float32)
        ix=np.arange(512)
        nei=h['neighbor_indices'][:512]
        bold=torch.from_numpy(h['endpoint_fmri_timeseries'][:512].astype(np.float32)).to(device)
        y=torch.from_numpy(h['labels'][:512].astype(np.int64)).to(device)
    tgt=torch.from_numpy(xyz[ix].transpose(0,2,1).copy()).to(device)
    neighbors=torch.from_numpy(xyz[nei].transpose(0,1,3,2).copy()).to(device)
    ep=torch.from_numpy(xyz[ix][:,[0,-1],:].reshape(512,6).copy()).to(device)
    b.seed(42)
    base=b.Neighbor3DLogits(4,20).to(device)
    opt=torch.optim.AdamW(base.parameters(),lr=1e-4)
    loss=F.cross_entropy(base(tgt,neighbors),y)
    assert torch.isfinite(loss)
    loss.backward();opt.step();base.eval()
    geometry_loss=float(loss.detach())
    with torch.inference_mode():z=base(tgt,neighbors).detach().clone()
    report=dict(passed=True,subjects=200,folds=5,training_subjects_per_fold=160,
                validation_subjects_per_fold=40,each_subject_validated_once=True,
                real_subject=sid,batch_size=512,gpu=torch.cuda.get_device_name(0),
                torch_version=torch.__version__,geometry_loss=geometry_loss,methods={})
    frozen={k:v.detach().clone() for k,v in base.state_dict().items()}
    for method in ['paper_direct_sum','dirichlet_evidence']:
        a.seed(42)
        model=a.model_for(method,base).to(device)
        model.eval()
        with torch.inference_mode():
            cached=model.forward_cached(z,ep,bold).softmax(1)
            direct=model(tgt,neighbors,ep,bold).exp()
        assert torch.allclose(cached,direct,atol=1e-4,rtol=1e-4),(method,'cached prediction mismatch')
        model.train();assert not model.frozen.training
        params=[p for p in model.parameters() if p.requires_grad]
        before=[p.detach().clone() for p in params]
        optimizer=torch.optim.AdamW(params,lr=1e-4)
        out=model.forward_cached(z,ep,bold)
        loss=F.cross_entropy(out,y)
        if method=='dirichlet_evidence':loss=loss+.1*model.auxiliary_loss(y)
        assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
        torch.nn.utils.clip_grad_norm_(params,5);optimizer.step()
        assert any(not torch.equal(p.detach(),old) for p,old in zip(params,before))
        assert all(torch.equal(v,base.state_dict()[k]) for k,v in frozen.items())
        report['methods'][method]=dict(loss=float(loss.detach()),frozen_backbone_unchanged=True,
                                      finite_gradients=True,parameters_updated=True,cached_equals_direct=True)
    report['peak_allocated_MiB']=torch.cuda.max_memory_allocated()/1024**2
    report['disposable_steps_not_used_for_training']=True
    save(run/'preflight.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
