"""Audit-only source fingerprint migration BEFORE any model training exists."""
from pathlib import Path
import json
import hashlib
import datetime

RUN = Path('/data01/zixi/ISBI/result/chcp200_evidence_regularization_5fold_20261112')
ARCHIVE = RUN/'runtime_fixes/shared_gpu_20261112'


def main():
    status = json.loads((RUN/'status.json').read_text())
    assert status['phase'] == 'stopped'
    assert not list(RUN.glob('fold_*/**/*.pth'))
    assert not (RUN/'gpu_preflight.json').exists()
    assert not list(RUN.glob('fold_*/**/metrics.json'))
    before = json.loads((ARCHIVE/'before_config.json').read_text())
    hashes = {str(p.relative_to(RUN/'code')):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (RUN/'code').rglob('*.py')}
    changed = [k for k in hashes if hashes[k] != before['code_sha256'][k]]
    assert set(hashes) == set(before['code_sha256']) and changed == ['regularization.py'], changed
    # Actual optimization/model formulas are untouched: scheduler policy,
    # disposable preflight footprint, and memory telemetry are the only edits.
    config = dict(before, code_sha256=hashes)
    assert {k:v for k,v in config.items() if k!='code_sha256'} == {k:v for k,v in before.items() if k!='code_sha256'}
    (RUN/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    ready = json.loads((RUN/'INPUTS_READY.json').read_text())
    old_binding = dict(ready['binding'])
    ready['binding']['code_sha256'] = hashes
    assert ready['binding']['input_manifest_sha256'] == old_binding['input_manifest_sha256']
    assert ready['binding']['split_sha256'] == old_binding['split_sha256']
    (RUN/'INPUTS_READY.json').write_text(json.dumps(ready,indent=2)+'\n')
    audit = dict(user_authorization='Share GPU with other users when free memory is sufficient',
                 changed_source=changed, model_and_training_hyperparameters_unchanged=True,
                 no_trained_weights_or_metrics_at_migration=True,
                 old_code_sha256=before['code_sha256'], new_code_sha256=hashes,
                 input_and_split_fingerprints_unchanged=True,
                 policy=dict(allowed_gpu_indices=[1,2], maximum_gpus_total=2,
                     shared_gpu_allowed=True, minimum_free_MiB=5120,
                     pytorch_allocator_limit_MiB=2048, runtime_allowance_MiB=1024,
                     additional_headroom_MiB=2048, utilization_threshold=None),
                 when_beijing=str(datetime.datetime.now()))
    (ARCHIVE/'migration.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if not k.endswith('sha256')}))


if __name__ == '__main__':
    main()
