"""Independent EvLab IFG/PostTemp labels; subject-disjoint Motor screening, CPU only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import traceback

import nibabel as nib
import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import gamma
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path('/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip')
HUB = Path('/data01/zixi/ISBI/result/chcp200_msmt_wm3mm_20261109')
CONDITIONS = ['cue', 'lf', 'lh', 'rf', 'rh', 't']
LABELS = {'LH_IFG': 2, 'LH_PostTemp': 5}
SEED = 42


def now():
    return str(datetime.datetime.now())


def save(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def signature(p):
    s = Path(p).stat()
    return {'path': str(p), 'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}


def axis_hash(axis):
    h = hashlib.sha256()
    for a in [axis.name.astype('U'), axis.vertex, axis.voxel]:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def atlas_setup(run):
    atlas = run / 'atlas/allParcels_language_SN220.nii'
    names = (run / 'atlas/allParcels_language_SN220.txt').read_text().splitlines()
    assert names[1] == 'LH_IFG' and names[4] == 'LH_PostTemp', names
    im = nib.load(str(atlas))
    data = np.asarray(im.dataobj)
    assert data.ndim == 3 and np.isfinite(data).all()
    assert np.array_equal(data, np.rint(data))
    records = []
    for name, value in LABELS.items():
        mask = data == value
        ijk = np.argwhere(mask)
        xyz = nib.affines.apply_affine(im.affine, ijk)
        assert len(ijk) > 100 and xyz[:, 0].mean() < 0
        if name == 'LH_IFG':
            assert xyz[:, 1].mean() > 0
        else:
            assert xyz[:, 1].mean() < -15
        dest = run / 'atlas' / (name + '_MNI_mask.nii.gz')
        if not dest.exists():
            nib.save(nib.Nifti1Image(mask.astype(np.uint8), im.affine), str(dest))
        records.append(dict(name=name, atlas_id=value, voxels=len(ijk), centroid_MNI=xyz.mean(0).tolist()))
    result = dict(source='https://www.evlab.mit.edu/resources-all/download-parcels',
        atlas_sha256=sha(atlas), shape=list(im.shape), affine=im.affine.tolist(),
        unique_values=np.unique(data).tolist(), labels=records,
        interpretation='Independent external language parcels; IFG and PostTemp are operational Broca/Wernicke candidates, not exact individual functional boundaries.')
    save(run / 'atlas/verified_labels.json', result)
    return result


def task_design(folder, t, tr):
    dt = .1
    fine = np.arange(0, t * tr + 40, dt)
    ht = np.arange(0, 40, dt)
    hrf = gamma.pdf(ht, 6) - gamma.pdf(ht, 16) / 6
    hrf /= hrf.max()
    design, events = [], {}
    for condition in CONDITIONS:
        ev = np.loadtxt(folder / 'EVs' / (condition + '.txt'), ndmin=2)
        assert ev.shape[1] == 3 and np.isfinite(ev).all()
        assert (ev[:, :2] >= 0).all()
        neural = np.zeros(len(fine))
        for onset, duration, amplitude in ev:
            neural[(fine >= onset) & (fine < onset + duration)] += amplitude
        response = fftconvolve(neural, hrf)[:len(neural)] * dt
        design.append(np.interp(np.arange(t) * tr, fine, response))
        events[condition] = ev.tolist()
    return np.asarray(design).T, events


def signal_features(signal, coords, motion, task, events, tr):
    signal = np.asarray(signal, np.float64)
    t = len(signal)
    assert np.isfinite(signal).all() and abs(signal.mean()) > 1e-8
    psc = 100 * (signal / signal.mean() - 1)
    motion = np.asarray(motion, np.float64)
    assert motion.shape[0] == t and np.isfinite(motion).all()
    motion = motion - motion.mean(0)
    motion /= np.maximum(motion.std(0), 1e-8)
    nuisance = [np.ones(t), np.linspace(-1, 1, t)]
    nuisance.extend(motion.T)
    for k in range(1, int(np.floor(2 * t * tr / 128)) + 1):
        nuisance.append(np.cos(np.pi * (np.arange(t) + .5) * k / t))
    nuisance = np.asarray(nuisance).T
    cleaned = psc - nuisance @ np.linalg.lstsq(nuisance, psc, rcond=None)[0]
    sd = cleaned.std()
    assert sd > 1e-8
    ztrace = cleaned / sd
    design = np.c_[task, nuisance]
    beta = np.linalg.lstsq(design, psc, rcond=None)[0][:6]
    output = {'coords': np.asarray(coords), 'trace_z': ztrace,
              'glm_psc': beta[1:], 'glm_z': beta[1:] / sd}
    grid = np.arange(-6, 37) * tr
    times = np.arange(t) * tr
    for i, condition in enumerate(CONDITIONS[1:]):
        epochs = []
        for onset, duration, amplitude in events[condition]:
            if onset + grid[0] < 0 or onset + grid[-1] > times[-1]:
                continue
            epoch = np.interp(onset + grid, times, ztrace)
            epoch -= epoch[grid < 0].mean()
            epochs.append(epoch)
        assert epochs, ('No complete block', condition)
        output['epoch_' + condition] = np.mean(epochs, axis=0)
        output['beta_' + condition] = np.array([beta[i + 1] / sd])
    return output


def extract_subject(run_string, sid, binding):
    run = Path(run_string)
    destination = run / 'subjects' / sid
    marker = destination / 'complete.json'
    if marker.exists():
        old = json.loads(marker.read_text())
        if old.get('binding') == binding and old.get('cache_sha256') == sha(destination / 'features.npz'):
            return old
        raise RuntimeError('Existing cache binding changed: ' + sid)
    atlas_im = nib.load(str(run / 'atlas/allParcels_language_SN220.nii'))
    atlas = np.asarray(atlas_im.dataobj)
    mni = DATA / sid / 'MNINonLinear'
    surf_path = mni / 'fsaverage_LR32k' / (sid + '.L.midthickness.32k_fs_LR.surf.gii')
    xyz = nib.load(str(surf_path)).agg_data('pointset')
    ijk = np.floor(nib.affines.apply_affine(np.linalg.inv(atlas_im.affine), xyz) + .5).astype(int)
    inside = ((ijk >= 0) & (ijk < np.asarray(atlas.shape))).all(1)
    vertex_labels = np.zeros(len(xyz), np.int16)
    vertex_labels[inside] = atlas[tuple(ijk[inside].T)]
    payload = {}
    report = dict(subject=sid, binding=binding, gpus=0, runs={}, inputs=[signature(surf_path)],
                  label_names=list(LABELS), atlas_ids=list(LABELS.values()))
    localizer = mni / 'Results/tfMRI_Language/tfMRI_Language_hp200_s4_level2.feat' / (sid + '_tfMRI_Language_level2_zstat_STORY-MATH_hp200_s4.dscalar.nii')
    for direction in ['AP', 'PA']:
        name = 'tfMRI_Motor_' + direction
        folder = mni / 'Results' / name
        p = folder / (name + '_Atlas.dtseries.nii')
        try:
            ci = nib.load(str(p))
            axis = ci.header.get_axis(1)
            series = ci.header.get_axis(0)
            assert ci.shape[0] == 288 and abs(series.step - .71) < .001
            assert series.start == 0
            motion_path = folder / 'Movement_Regressors.txt'
            motion = np.loadtxt(motion_path)
            task, events = task_design(folder, ci.shape[0], series.step)
            left = np.flatnonzero(axis.name == 'CIFTI_STRUCTURE_CORTEX_LEFT')
            vertices = axis.vertex[left]
            assert np.all(vertices >= 0) and vertices.max() < len(xyz)
            column_labels = vertex_labels[vertices]
            masks = {name: left[column_labels == value] for name, value in LABELS.items()}
            assert all(len(v) >= 30 for v in masks.values()), {k:len(v) for k,v in masks.items()}
            data = np.asanyarray(ci.dataobj)
            roi_sets = {'atlas': masks}
            localizer_info = {'available': False}
            if localizer.is_file():
                loc = nib.load(str(localizer))
                assert axis_hash(loc.header.get_axis(1)) == axis_hash(axis), 'Localizer axis mismatch'
                scores = np.asarray(loc.dataobj).reshape(-1)
                selected = {}
                localizer_info = {'available': True, 'selection': 'top10percent_positive_within_external_parcel', 'regions': {}}
                for roi, indices in masks.items():
                    valid = indices[np.isfinite(scores[indices]) & (scores[indices] > 0)]
                    k = max(20, int(np.ceil(.1 * len(indices))))
                    if len(valid) < k:
                        selected = {}
                        localizer_info['selection_failed'] = roi
                        break
                    chosen = valid[np.argsort(scores[valid], kind='stable')[-k:]]
                    selected[roi] = chosen
                    localizer_info['regions'][roi] = dict(vertices=k, median_z=float(np.median(scores[chosen])), minimum_z=float(scores[chosen].min()))
                if selected:
                    roi_sets['language_top10'] = selected
            run_report = dict(ok=True, shape=list(ci.shape), TR=float(series.step), axis_sha256=axis_hash(axis),
                              localizer=localizer_info, roi_sets={}, events=events)
            for selection, rois in roi_sets.items():
                features = []
                region_records = []
                prepared = {}
                for roi, indices in rois.items():
                    signals = np.asarray(data[:, indices], dtype=np.float64)
                    valid = np.isfinite(signals).all(0) & (signals.std(0) > 1e-8) & (signals.mean(0) > 0)
                    assert valid.sum() >= 20, ('Too few valid vertices', roi)
                    prepared[roi] = (indices[valid], signals[:, valid], len(indices))
                budget = min(128, min(len(v[0]) for v in prepared.values()))
                rng = np.random.default_rng(20261118 + int(sid)*10 + int(selection == 'language_top10'))
                for roi, (indices, signals, candidate_count) in prepared.items():
                    chosen = np.sort(rng.choice(len(indices), size=budget, replace=False))
                    indices = indices[chosen]
                    mean = signals[:, chosen].mean(1)
                    points = xyz[axis.vertex[indices]]
                    centroid = points.mean(0)
                    feature = signal_features(mean, centroid, motion, task, events, series.step)
                    features.append(feature)
                    region_records.append(dict(roi=roi, vertices=budget, candidate_vertices=candidate_count,
                        centroid_MNI=centroid.tolist(), signal_mean=float(mean.mean()), signal_std=float(mean.std()),
                        sampled_vertices=axis.vertex[indices].tolist(), sampled_columns=indices.tolist()))
                for key in features[0]:
                    payload[selection + '__' + direction + '__' + key] = np.asarray([f[key] for f in features], np.float32)
                run_report['roi_sets'][selection] = region_records
            report['runs'][direction] = run_report
            report['inputs'] += [signature(p), signature(motion_path)]
            report['inputs'] += [signature(folder / 'EVs' / (c + '.txt')) for c in CONDITIONS]
            if localizer_info['available']:
                report['inputs'].append(signature(localizer))
        except Exception:
            report['runs'][direction] = {'ok': False, 'error': traceback.format_exc()}
    assert payload, 'No usable Motor run: ' + sid
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / 'features.npz', **payload)
    report['cache_sha256'] = sha(destination / 'features.npz')
    report['finished_beijing'] = now()
    save(marker, report)
    return report


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, solver='liblinear', max_iter=2000, random_state=SEED))


def metrics(y, p):
    pred = (p >= .5).astype(int)
    return dict(accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average='macro')), auc=float(roc_auc_score(y, p)))


def cv_predict(x_train, x_test, y, subject_indices, fold_map):
    probability = np.full(len(y), np.nan)
    records = []
    for fold in range(5):
        test = np.array([fold_map[int(s)] == fold for s in subject_indices])
        train = ~test
        assert train.any() and test.any()
        assert not (set(subject_indices[train]) & set(subject_indices[test]))
        model = classifier().fit(x_train[train], y[train])
        probability[test] = model.predict_proba(x_test[test])[:, 1]
        records.append(dict(fold=fold + 1, train_subjects=len(set(subject_indices[train])),
            test_subjects=len(set(subject_indices[test])), **metrics(y[test], probability[test])))
    assert np.isfinite(probability).all()
    return probability, records


def evaluate(run, cohort, permutations=199):
    fold_map = {}
    for fold, (_, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(cohort)):
        fold_map.update({int(i): fold for i in val})
    save(run / 'folds.json', [{'fold': f+1, 'test_subjects': [s for i,s in enumerate(cohort) if fold_map[i] == f]} for f in range(5)])
    caches = {}
    for i, sid in enumerate(cohort):
        p = run / 'subjects' / sid / 'features.npz'
        if p.exists():
            with np.load(p) as a:
                caches[i] = {k:a[k] for k in a.files}
    output = dict(complete=False, cohort_subjects=len(cohort), source='independent_EvLab_SN220', models=[],
        primary='atlas AP->AP standardized five-condition GLM coefficients',
        protocol='Fixed C=1 logistic regression; scaler fit on training subjects only; predefined 5fold seed42; ROI means, two examples per subject per run; labels IFG=0/PostTemp=1; no test-set model selection.',
        warnings=['Candidate parcels, not exact individual Broca/Wernicke truth.',
            'Relative Language top10 selection is not a significance test and differs from EvLab sentences/nonwords localizer.',
            'ROI identity discrimination is not AF streamline classification, proof of activation or causal connectivity.',
            'Motor discrimination alone does not establish Motor-specific information; Rest control is not part of this first screen.'])
    names = ['coords','glm_z','glm_psc','trace_z'] + ['beta_'+c for c in CONDITIONS[1:]] + ['epoch_'+c for c in CONDITIONS[1:]]
    for selection in ['atlas','language_top10']:
        for train_run, test_run in [('AP','AP'),('PA','PA'),('AP','PA'),('PA','AP')]:
            for feature in names:
                ka = selection+'__'+train_run+'__'+feature
                kb = selection+'__'+test_run+'__'+feature
                eligible = [i for i,a in caches.items() if ka in a and kb in a]
                if len(eligible) < 30:
                    continue
                xa = np.concatenate([caches[i][ka] for i in eligible])
                xb = np.concatenate([caches[i][kb] for i in eligible])
                groups = np.repeat(eligible, 2)
                y = np.tile([0,1], len(eligible))
                p, folds = cv_predict(xa, xb, y, groups, fold_map)
                label = selection+'__'+train_run+'_to_'+test_run+'__'+feature
                record = dict(name=label, selection=selection, train_run=train_run, test_run=test_run, feature=feature,
                    subjects=len(eligible), examples=len(y), dimensions=xa.shape[1], pooled=metrics(y,p), folds=folds,
                    mean={k:float(np.mean([f[k] for f in folds])) for k in ['accuracy','balanced_accuracy','macro_f1','auc']},
                    std={k:float(np.std([f[k] for f in folds],ddof=1)) for k in ['accuracy','balanced_accuracy','macro_f1','auc']})
                per_subject = ((p>=.5)==y).reshape(-1,2).mean(1)
                rng = np.random.default_rng(20261118)
                means = per_subject[rng.integers(0,len(eligible),size=(2000,len(eligible)))].mean(1)
                record['accuracy_subject_bootstrap_CI95'] = np.quantile(means,[.025,.975]).tolist()
                # Only pre-specified five-GLM primary comparisons get a refitted paired-label null.
                if feature == 'glm_z' and train_run == test_run == 'AP':
                    null=[]
                    rng = np.random.default_rng(20261118)
                    for permutation in range(permutations):
                        swaps = np.repeat(rng.integers(0,2,len(eligible)),2)
                        yp = y ^ swaps
                        pp,_ = cv_predict(xa,xb,yp,groups,fold_map)
                        null.append(float(accuracy_score(yp,pp>=.5)))
                    record['paired_label_permutation'] = dict(permutations=permutations, statistic='pooled accuracy',
                        p=(1+int(np.sum(np.array(null)>=record['pooled']['accuracy'])))/(permutations+1),
                        null_mean=float(np.mean(null)), null_95percentile=float(np.quantile(null,.95)))
                np.savez_compressed(run/'predictions'/(label+'.npz'), subject_indices=groups, labels=y, probability=p)
                output['models'].append(record)
        save(run/'results.json',output)
    output['complete'] = True
    output['finished_beijing'] = now()
    save(run/'results.json',output)
    return output


def smoke(run):
    rng=np.random.default_rng(42)
    cohort=[str(i) for i in range(50)]
    fm={int(i):int(f) for f,(_,v) in enumerate(KFold(5,shuffle=True,random_state=42).split(cohort)) for i in v}
    groups=np.repeat(np.arange(50),2); y=np.tile([0,1],50)
    x=rng.normal(0,.01,(100,5)); x[:,0]+=y*4
    p,folds=cv_predict(x,x,y,groups,fm)
    assert accuracy_score(y,p>=.5)==1
    folder=run/'smoke_events'; (folder/'EVs').mkdir(parents=True,exist_ok=True)
    for i,c in enumerate(CONDITIONS):
        np.savetxt(folder/'EVs'/(c+'.txt'),[[10+i*25,12,1]])
    task,events=task_design(folder,288,.71)
    true_beta=np.arange(1,7)/10
    trace=10000*(1+(task@true_beta)/100)
    feat=signal_features(trace,[0,0,0],np.zeros((288,12)),task,events,.71)
    assert np.allclose(feat['glm_psc'],true_beta[1:]*10000/trace.mean(),atol=1e-6)
    assert feat['trace_z'].shape==(288,) and np.isfinite(feat['trace_z']).all()
    save(run/'smoke_test.json',dict(passed=True,known_signal_classification=1,known_GLM_coefficients_recovered=True,subject_disjoint=True,gpus=0))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true'); ap.add_argument('--subject')
    args=ap.parse_args(); run=args.run
    run.mkdir(parents=True,exist_ok=True)
    for name in ['subjects','predictions','logs']:(run/name).mkdir(exist_ok=True)
    lock=(run/'controller.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atlas=atlas_setup(run)
    binding=hashlib.sha256((sha(__file__)+atlas['atlas_sha256']).encode()).hexdigest()
    if args.smoke:
        smoke(run); print(json.dumps(dict(smoke='passed',atlas=atlas)),flush=True); return
    assert json.loads((run/'smoke_test.json').read_text())['passed']
    if args.subject:
        result=extract_subject(str(run),args.subject,binding)
        print(json.dumps({k:v for k,v in result.items() if k!='inputs'}),flush=True);return
    complete=run/'ALL_SCREENING_COMPLETE.json'
    if complete.exists():
        assert json.loads(complete.read_text())['binding']==binding
        print('Already complete; no rerun.',flush=True);return
    cohort=(HUB/'subjects200.txt').read_text().split()
    assert len(cohort)==len(set(cohort))==200
    assert json.loads((HUB/'ALL_200_VERIFIED.json').read_text())['complete']
    protocol=dict(binding=binding,started_beijing=now(),cohort=cohort,labels=LABELS,
        maximum_cpu_workers=2,gpus=0,conditions=CONDITIONS,atlas=atlas,
        roi_sampling='Equal valid vertex count for IFG and PostTemp within each subject/run/ROI selection; min(128, smaller available region), >=20; deterministic seed independent of Motor responses.',
        primary='Left IFG versus PostTemp ROI-mean Motor standardized GLM five-condition coefficients; external atlas labels; participant fivefold seed42.',
        exploratory='Language STORY-MATH positive top10% ROI selection, raw standardized trace, block-locked waveforms, AP/PA transfer, single conditions.',
        classifier='StandardScaler + LogisticRegression(C=1,liblinear,max_iter=2000); fixed before results.',
        nuisance='intercept, linear trend, 12 supplied motion columns, low-frequency DCT terms cutoff128sec; joint task/nuisance GLM; canonical gamma6-gamma16/6 HRF dt0.1sec; no ROI coordinate features in BOLD-only classifiers.',
        permutation='199 paired within-subject label swaps with full 5fold refitting for primary AP standardized-GLM models.')
    save(run/'protocol.json',protocol)
    failures={}; done=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        pending={pool.submit(extract_subject,str(run),sid,binding):sid for sid in cohort}
        for fut in concurrent.futures.as_completed(pending):
            sid=pending[fut]
            try: fut.result();done.append(sid)
            except Exception:failures[sid]=traceback.format_exc()
            save(run/'status.json',dict(phase='extracting_ROI_BOLD',pid=os.getpid(),gpus=0,completed=len(done),failures=failures,updated_beijing=now()))
            print(now(),'EXTRACT',sid,'complete',len(done),'failures',len(failures),flush=True)
    save(run/'status.json',dict(phase='subject_fivefold_screening',pid=os.getpid(),gpus=0,completed=len(done),failures=failures,updated_beijing=now()))
    result=evaluate(run,cohort)
    assert result['models']
    save(complete,dict(complete=True,binding=binding,finished_beijing=now(),subjects_attempted=200,subjects_extracted=len(done),failed_subjects=failures,models=len(result['models']),gpus=0,
        scope='ROI-level signal screening, not an AF or Evidence training completion marker'))
    save(run/'status.json',dict(phase='complete',completed=len(done),failures=failures,models=len(result['models']),gpus=0,updated_beijing=now()))
    print(now(),'COMPLETE',len(result['models']),'models',flush=True)


if __name__=='__main__':main()
