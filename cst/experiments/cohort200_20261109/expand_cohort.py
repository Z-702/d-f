"""Reuse the existing adaptive CHCP pipeline; publish exactly 142 + 58 subjects.

Run only on node02. Original preprocessing/model definitions are not modified.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import h5py
import numpy as np

ORIGINAL = Path('/data01/zixi/ISBI/result/chcp144_msmt_wm3mm_20261103')
OPS = Path('/data01/zixi/ISBI/operations/chcp200_expand_20261109')
HUB = Path('/data01/zixi/ISBI/result/chcp200_msmt_wm3mm_20261109')
DOWNLOADS = Path('/data01/zixi/ISBI/operations/chcp_candidates223_20261107')
METHOD = 'adaptive_surface_GM_r4_5_6_min3_all_mean_v1'
KNOWN_FAILED = {'3076', '3112'}
TARGET = 200
WORKERS = 2


def now():
    return str(datetime.datetime.utcnow() + datetime.timedelta(hours=8))


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def signature(path):
    s = path.stat()
    return dict(path=str(path.resolve()), size=s.st_size, mtime_ns=s.st_mtime_ns)


def pipeline():
    sys.path.insert(0, str(ORIGINAL / 'code'))
    import chcp144_adaptive_pipeline as adaptive
    return adaptive.pipeline


def eligible():
    """Use published downloader audits, with no Rest/PA requirement for this model."""
    candidates = []
    allowed = set((DOWNLOADS / 'candidate_ids223.txt').read_text().split())
    for p in (DOWNLOADS / 'cohort_qc').glob('*.json'):
        try:
            d = json.loads(p.read_text())
            sid = d['subject']
            keys = ['T1w', 'dMRI', 'Space', 'Motor_AP', 'Motor_EV']
            if (sid in allowed and sid not in KNOWN_FAILED
                    and all(d.get('passed', {}).get(k) for k in keys)
                    and d.get('motor_AP', {}).get('volume', {}).get('ok')
                    and not d.get('current_motor_pipeline_issues', [])):
                candidates.append((not d.get('cohort223_strict_ready', False),
                                   not d.get('complete_AP_Rest_inputs', False), sid))
        except (OSError, ValueError, KeyError):
            continue
    return [v[2] for v in sorted(candidates)]


def verify(sid, expected_t=None):
    """Verify actual tensors and manifest hash; cache only for unchanged files."""
    mpath = ORIGINAL / 'training' / sid / 'manifest.json'
    m = json.loads(mpath.read_text())
    path = Path(m['h5_path'])
    expected_path = ORIGINAL / 'training' / sid / (sid + '_gm_cst_mni_fmri_ap.h5')
    assert path == expected_path and path.is_file(), sid
    assert m['subject'] == sid and m['modalities'] == ['dmri', 'motor_ap']
    assert m['sampling_method'] == METHOD
    assert m['class_order'] == ['face', 'hand', 'leg', 'trunk']
    assert m['neighbor_indices_recomputed_on_retained_rows'] is True
    sig = signature(path)
    marker = OPS / 'verified' / (sid + '.json')
    if marker.exists():
        cached = json.loads(marker.read_text())
        if cached['signature'] == sig and cached['sha256'] == m['h5_sha256']:
            assert expected_t is None or cached['timepoints'] == expected_t
            return cached
    assert sha(path) == m['h5_sha256'], 'H5 checksum mismatch: ' + sid
    with h5py.File(path, 'r') as f:
        n = len(f['labels'])
        assert n == m['training_rows'] and n > 20
        assert f['features'].shape == (n, 25, 3)
        assert f['neighbor_indices'].shape == (n, 20)
        assert f['endpoint_fmri_timeseries'].shape[:2] == (n, 2)
        t = f['endpoint_fmri_timeseries'].shape[2]
        assert expected_t is None or t == expected_t, 'Inconsistent BOLD length: ' + sid
        assert f.attrs['sampling_method'] == METHOD
        source_ids = f['source_streamline_indices'][:]
        assert len(np.unique(source_ids)) == n and np.all((source_ids >= 0) & (source_ids < 200000))
        counts = np.zeros(4, np.int64)
        for start in range(0, n, 4096):
            stop = min(start + 4096, n)
            y = f['labels'][start:stop]
            xyz = f['features'][start:stop]
            bold = f['endpoint_fmri_timeseries'][start:stop].astype(np.float32)
            nei = f['neighbor_indices'][start:stop]
            assert np.isin(y, [0, 1, 2, 3]).all() and np.isfinite(xyz).all()
            assert np.isfinite(bold).all() and (bold.std(2) > 1e-8).all()
            assert f['endpoint_fmri_valid'][start:stop].all()
            assert ((nei >= 0) & (nei < n)).all()
            assert not (nei == np.arange(start, stop)[:, None]).any()
            counts += np.bincount(y.astype(np.int64), minlength=4)
        assert counts.tolist() == m['class_counts_after']
    assert signature(path) == sig, 'Input changed during validation: ' + sid
    result = dict(subject=sid, signature=sig, sha256=m['h5_sha256'],
                  rows=n, timepoints=t, class_counts=counts.tolist(),
                  sampling_method=METHOD, verified_beijing=now())
    save(marker, result)
    return result


def publish_one(sid):
    target = ORIGINAL / 'training' / sid / (sid + '_gm_cst_mni_fmri_ap.h5')
    for link, destination in [(HUB / 'h5' / target.name, target),
                              (HUB / 'training' / sid, target.parent)]:
        if link.is_symlink():
            assert link.resolve() == destination.resolve()
        else:
            assert not link.exists()
            link.symlink_to(destination, target_is_directory=destination.is_dir())


def process_one(sid, timepoints):
    """Call the user's unchanged adaptive entry point, not its fixed-144 main."""
    try:
        p = pipeline()
        result = p.process(sid)
        if result['success']:
            result['validation'] = verify(sid, timepoints)
        save(OPS / 'subjects' / (sid + '.json'), result)
        return result
    except Exception:
        result = dict(subject=sid, success=False, error=traceback.format_exc())
        save(OPS / 'subjects' / (sid + '.json'), result)
        return result


def status(baseline, added, active, failed, phase, **extra):
    included = baseline + added
    assert len(included) == len(set(included)) <= TARGET
    d = dict(phase=phase, pid=os.getpid(), updated_beijing=now(), target=TARGET,
             baseline=142, baseline_verified=len(baseline), added=len(added),
             complete=len(included), remaining=TARGET-len(included),
             active_subjects=sorted(active), failed=failed, known_excluded=sorted(KNOWN_FAILED),
             workers=WORKERS, threads_per_worker=4, gpus=0,
             model_input_directory=str(HUB / 'h5'), completed_ids=included,
             added_ids=added, input_sampling_method=METHOD, **extra)
    save(OPS / 'status.json', d)
    save(HUB / 'status.json', d)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    for p in [OPS/'code', OPS/'verified', OPS/'subjects', HUB/'h5', HUB/'training']:
        p.mkdir(parents=True, exist_ok=True)
    locks = []
    for path in [OPS/'controller.lock', ORIGINAL/'pipeline.lock']:
        lock = path.open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    fixed = json.loads((OPS/'plan.json').read_text())
    baseline = fixed['baseline_ids']
    assert len(baseline) == len(set(baseline)) == 142
    for relative, expected in fixed['pipeline_sha256'].items():
        assert sha(ORIGINAL/'code'/relative) == expected, 'Pipeline code changed: ' + relative
    p = pipeline()
    assert p.ROOT == ORIGINAL
    assert len(eligible()) >= 196
    if args.check_only:
        print('CHECK_OK: original adaptive pipeline imported; 142 fixed inputs; 2 CPU workers', flush=True)
        return
    baseline_verified = []
    timepoints = None
    for sid in baseline:
        result = verify(sid, timepoints)
        assert result['sha256'] == fixed['baseline_expected_sha256'][sid], sid
        timepoints = result['timepoints']
        publish_one(sid)
        baseline_verified.append(sid)
        status(baseline_verified, [], [], {}, 'verifying_existing_142', current_subject=sid)
        print('BASELINE_VERIFIED', sid, len(baseline_verified), flush=True)
    added = []
    failed = {}
    for f in sorted((OPS/'subjects').glob('*.json')):
        result = json.loads(f.read_text())
        sid = result['subject']
        if result['success']:
            verify(sid, timepoints)
            assert sid not in baseline and sid not in added
            added.append(sid)
            publish_one(sid)
        else:
            failed[sid] = result.get('error', 'pipeline returned failure')
    assert len(added) <= 58
    save(OPS/'baseline_verified.json', dict(subjects=baseline, complete=True, timepoints=timepoints))
    active = {}
    last_wait_log = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as pool:
        while len(baseline) + len(added) < TARGET:
            active_ids = set(active.values())
            available = [s for s in eligible() if s not in set(baseline+added) | active_ids | set(failed)]
            while available and len(active) < WORKERS and len(baseline)+len(added)+len(active) < TARGET:
                sid = available.pop(0)
                future = pool.submit(process_one, sid, timepoints)
                active[future] = sid
                print('START_SUBJECT', sid, now(), flush=True)
            phase = 'processing_additional_subjects' if active else 'waiting_for_downloaded_eligible_subjects'
            status(baseline, added, active.values(), failed, phase,
                   available_eligible_not_started=len(available), timepoints=timepoints)
            if not active:
                if time.time()-last_wait_log >= 300:
                    print('WAIT_FOR_DOWNLOADS', len(baseline)+len(added), '/200', now(), flush=True)
                    last_wait_log=time.time()
                time.sleep(30)
                continue
            done, _ = concurrent.futures.wait(active, timeout=30,
                                               return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                sid = active.pop(future)
                try:
                    result = future.result()
                except Exception:
                    result = dict(subject=sid, success=False, error=traceback.format_exc())
                    save(OPS/'subjects'/(sid+'.json'), result)
                if result['success']:
                    publish_one(sid)
                    added.append(sid)
                    print('SUBJECT_COMPLETE', sid, 'TOTAL', len(baseline)+len(added), flush=True)
                else:
                    failed[sid] = result.get('error', 'unknown failure')
                    print('SUBJECT_FAILED', sid, failed[sid], flush=True)
    included = baseline + added
    assert len(added) == 58 and len(included) == len(set(included)) == TARGET
    status(baseline, added, [], failed, 'final_validation')
    records = [verify(sid, timepoints) for sid in included]
    links = list((HUB/'h5').glob('*.h5'))
    assert len(links) == TARGET
    assert {x.name.split('_')[0] for x in links} == set(included)
    (HUB/'subjects200.txt').write_text('\n'.join(included)+'\n')
    (HUB/'additional58.txt').write_text('\n'.join(added)+'\n')
    save(HUB/'input_manifest200.json', dict(subjects=TARGET, original_subjects=142,
         added_subjects=58, modalities=['dmri','motor_ap'], timepoints=timepoints,
         geometry_points=25, neighbors=20, records=records, verified_beijing=now()))
    save(HUB/'ALL_200_VERIFIED.json', dict(complete=True, subjects=included,
         added_ids=added, input_manifest_sha256=sha(HUB/'input_manifest200.json'),
         finished_beijing=now()))
    status(baseline, added, [], failed, 'complete_200_verified', timepoints=timepoints)
    print('ALL_200_VERIFIED', str(HUB), now(), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        save(OPS/'fatal_error.json', dict(time_beijing=now(), error=traceback.format_exc()))
        if (OPS/'status.json').exists():
            d = json.loads((OPS/'status.json').read_text())
            d.update(phase='controller_failed', updated_beijing=now(), error=traceback.format_exc())
            save(OPS/'status.json', d)
            save(HUB/'status.json', d)
        raise
