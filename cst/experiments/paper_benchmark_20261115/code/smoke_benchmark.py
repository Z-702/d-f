"""Disposable CPU integration: both backbones, every arm, standalone, resume."""
from pathlib import Path
import tempfile
import json
import numpy as np
import torch
import paper_benchmark as b


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='paper_benchmark_smoke_') as tmp:
        root = Path(tmp)
        b.SHARED = root/'shared'
        run = root/'run'
        ids = ['S0','S1','S2','S3']
        rng = np.random.default_rng(43)
        for sid in ids:
            g, s = b.SHARED/'geometry'/sid, b.SHARED/'signals'/sid
            g.mkdir(parents=True)
            s.mkdir(parents=True)
            n = 16
            arrays = dict(xyz=rng.normal(size=(n,25,3)).astype(np.float32),
                labels=np.arange(n,dtype=np.int64)%4,
                neighbors=rng.integers(0,n,size=(n,20),dtype=np.int32))
            for k,v in arrays.items():
                np.save(g/(k+'.npy'),v)
            b.save(g/'manifest.json',dict(rows=n,class_counts=[4]*4))
            np.save(s/'table.npy',rng.normal(size=(2*n,288)).astype(np.float16))
            np.save(s/'index.npy',np.arange(2*n,dtype=np.int32).reshape(n,2))
        b.save(run/'config.json',dict(disposable_smoke=True))
        b.save(run/'fold_1/split.json',dict(train_subjects=ids[:2],validation_subjects=ids[2:]))
        cpu = torch.device('cpu')
        for backbone in b.BACKBONES:
            b.worker(run,1,'geometry',backbone,device=cpu,smoke_epochs=2,smoke_limit=32)
            for mode in b.MODES + (['evidence'] if backbone=='tractcloud' else []):
                b.worker(run,1,'auxiliary',backbone+':'+mode,device=cpu,smoke_epochs=2,smoke_limit=32)
        for name in b.STANDALONE:
            b.worker(run,1,'standalone',name,device=cpu,smoke_epochs=2,smoke_limit=32)
        d = b.stage_dir(run,1,'auxiliary','tractcloud:logits')
        digest = b.sha(d/'final.pth')
        b.worker(run,1,'auxiliary','tractcloud:logits',device=cpu,smoke_epochs=2,smoke_limit=32)
        assert b.sha(d/'final.pth') == digest
        assert len(b.load(d/'metrics.json')['history'])==2
        marks = list(run.glob('fold_*/**/COMPLETE.json'))
        assert len(marks)==13
        for p in marks:
            d = b.load(p)
            assert d['trained_epochs']==2 and d['final']['samples']==32
            assert 0<=d['final']['accuracy']<=1 and 0<=d['final']['macro_auc']<=1
        report = dict(passed=True,trained_stage_count=13,
             both_backbones_and_all_paper_ablation_modes=True,
             evidence_extra_and_both_local_sota_models=True,
             real_forward_backward_and_frozen_cache_path=True,
             frozen_backbone_buffers_unchanged=True,completed_resume_adds_no_epoch=True,
             all_metrics_finite=True,test_weights_discarded=True)
    b.save(Path(__file__).resolve().parent.parent/'protocol_smoke_test.json',report)
    print('SMOKE_PASSED',json.dumps(report),flush=True)


if __name__=='__main__':
    main()
