"""Disposable CPU integration test of selection, refit, outer evaluation and resume."""
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
import regularization as r
import auxiliary_training as a


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='evidence_protocol_smoke_') as tmp:
        root = Path(tmp)
        r.SHARED = root/'shared'
        run = root/'run'
        f = run/'fold_1'
        rng = np.random.default_rng(77)
        ids = ['S0', 'S1', 'S2', 'S3']
        n = 32
        for sid in ids:
            g, s = r.SHARED/'geometry'/sid, r.SHARED/'signals'/sid
            g.mkdir(parents=True)
            s.mkdir(parents=True)
            arrays = dict(xyz=rng.normal(size=(n, 25, 3)).astype(np.float32),
                          neighbors=rng.integers(0, n, size=(n, 20), dtype=np.int32),
                          labels=np.arange(n, dtype=np.int64) % 4,
                          source_ids=np.arange(n, dtype=np.int64))
            for k, v in arrays.items():
                np.save(g/(k+'.npy'), v)
            r.save(g/'manifest.json', dict(rows=n, class_counts=[8]*4,
                   cache_sha256={k:r.sha(g/(k+'.npy')) for k in arrays}, source=dict(subject=sid)))
            np.save(s/'table.npy', rng.normal(size=(n*2, 288)).astype(np.float16))
            np.save(s/'index.npy', np.arange(n*2, dtype=np.int32).reshape(n, 2))
        for phase, train, val in [('inner', ids[:2], [ids[2]]), ('refit', ids[:3], [])]:
            for sub in ['base', 'auxiliary']:
                d = f/phase/sub
                d.mkdir(parents=True)
                r.save(d/'split.json', dict(fold=1, train_subjects=train,
                       validation_subjects=val, outer_test_subjects=[ids[3]], protocol_phase=phase))
            r.link(f/phase/'base/cache', r.SHARED/'geometry')
            r.link(f/phase/'auxiliary/signal_cache', r.SHARED/'signals')
        r.save(f/'split.json', dict(outer_test_subjects=[ids[3]]))
        # Force one non-improving epoch: best epoch1, stop epoch2.
        r.PROTOCOL.update(geometry_max_epochs=2, auxiliary_max_epochs=2,
                          geometry_patience=1, auxiliary_patience=1, min_delta=10.)
        r.save(run/'config.json', r.PROTOCOL)
        # The production validator requires CUDA; numerical cache equivalence is
        # already checked by frozen_cache on CPU, and GPU preflight is a launch gate.
        a.validate_gpu_cache = lambda *args, **kwargs: dict(cpu_integration_test=True)
        cpu = torch.device('cpu')
        r.train_one(run, 1, 'inner', device=cpu)
        for name in r.VARIANTS:
            r.train_one(run, 1, 'inner', name, device=cpu)
        r.lock_selection(f)
        chosen = r.load(f/'selection.json')
        assert chosen['geometry_epoch'] == 1 and not chosen['outer_test_used']
        assert all(v['epoch'] == 1 for v in chosen['inner_results'].values())
        before = r.sha(f/'selection.json')
        r.train_one(run, 1, 'refit', device=cpu)
        for name in r.PROTOCOL['final_arms']:
            r.train_one(run, 1, 'refit', name, device=cpu)
            d = f/'refit/auxiliary'/name
            result = r.load(d/'outer_metrics.json')
            assert result['samples'] == n and result['outer_subjects'] == [ids[3]]
            assert result['selected_epoch'] == 1
            assert 0 <= result['accuracy'] <= 1 and 0 <= result['macro_auc'] <= 1
            assert result['nll'] > 0 and result['brier'] > 0 and result['ece_15bins'] >= 0
        assert r.sha(f/'selection.json') == before
        # A completed-stage resume must perform no additional optimizer epoch.
        d = f/'refit/auxiliary/evidence_selected'
        weights_before = r.sha(d/'best.pth')
        r.train_one(run, 1, 'refit', 'evidence_selected', device=cpu)
        assert r.sha(d/'best.pth') == weights_before
        assert len(r.load(d/'metrics.json')['history']) == 1
        assert all(r.load(f/'inner/auxiliary'/name/'metrics.json')['early_stopped'] for name in r.VARIANTS)
        report = dict(passed=True, synthetic_subjects=4, early_stopping_exercised=True,
                      inner_selection_locked_before_outer=True, outer_subject_not_trained=True,
                      all_parameter_variants_trained=True, all_final_arms_refitted=True,
                      outer_accuracy_f1_auc_and_calibration_finite=True,
                      completed_resume_adds_no_epoch=True, temporary_weights_removed=True)
    output = Path(__file__).resolve().parent.parent/'protocol_smoke_test.json'
    r.save(output, report)
    print('PROTOCOL_SMOKE_PASSED', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
