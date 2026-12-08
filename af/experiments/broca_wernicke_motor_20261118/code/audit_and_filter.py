"""Independent completion audit plus previously flagged PA source exclusion."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,roc_auc_score,f1_score
import motor_roi_probe as probe


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();run=args.run
    completion=json.loads((run/'ALL_SCREENING_COMPLETE.json').read_text());assert completion['complete']
    result=json.loads((run/'results.json').read_text());assert result['complete']
    policy=json.loads((run/'quality_policy.json').read_text());blocked=set(policy['exclude_PA_subjects'])
    cohort=json.loads((run/'protocol.json').read_text())['cohort']
    fold_map={cohort.index(s):f['fold']-1 for f in json.loads((run/'folds.json').read_text()) for s in f['test_subjects']}
    assert len(fold_map)==200
    caches={};counts={};missing={};binding=completion['binding']
    for i,sid in enumerate(cohort):
        folder=run/'subjects'/sid; marker=folder/'complete.json'
        if not marker.exists():missing[sid]='No successful Motor CIFTI run';continue
        d=json.loads(marker.read_text());assert d['binding']==binding
        assert d['cache_sha256']==hashlib.sha256((folder/'features.npz').read_bytes()).hexdigest()
        for item in d['inputs']:
            stat=Path(item['path']).stat();assert stat.st_size==item['bytes'] and stat.st_mtime_ns==item['mtime_ns']
        for direction,v in d['runs'].items():
            if v.get('ok'):
                for selection,rois in v['roi_sets'].items():
                    assert len(rois)==2 and rois[0]['vertices']==rois[1]['vertices']
                    assert 20<=rois[0]['vertices']<=128
                    assert set(rois[0]['sampled_vertices']).isdisjoint(rois[1]['sampled_vertices'])
                    assert rois[0]['centroid_MNI'][1]>0 and rois[1]['centroid_MNI'][1]<-15
                    counts[selection+'_'+direction]=counts.get(selection+'_'+direction,0)+1
        with np.load(folder/'features.npz') as z:
            caches[i]={k:z[k] for k in z.files}
        assert all(np.isfinite(a).all() and len(a)==2 for a in caches[i].values())
    audits=[];filtered=[]
    for record in result['models']:
        with np.load(run/'predictions'/(record['name']+'.npz')) as z:
            y=z['labels'];prob=z['probability'];groups=z['subject_indices']
        assert len(groups)==2*record['subjects'] and len(set(groups))==record['subjects']
        assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
        assert np.array_equal(y,np.tile([0,1],record['subjects']))
        independent={'accuracy':float(np.mean((prob>=.5)==y)),
            'macro_f1':float(f1_score(y,prob>=.5,average='macro')),'auc':float(roc_auc_score(y,prob))}
        assert all(abs(independent[k]-record['pooled'][k])<1e-12 for k in independent)
        audits.append(record['name'])
        if record['train_run']==record['test_run']=='AP':
            filtered.append(record);continue
        selection,feature=record['selection'],record['feature']
        ka=selection+'__'+record['train_run']+'__'+feature
        kb=selection+'__'+record['test_run']+'__'+feature
        eligible=[i for i,a in caches.items() if ka in a and kb in a and cohort[i] not in blocked]
        xa=np.concatenate([caches[i][ka] for i in eligible]);xb=np.concatenate([caches[i][kb] for i in eligible])
        groups=np.repeat(eligible,2);y=np.tile([0,1],len(eligible))
        prob,folds=probe.cv_predict(xa,xb,y,groups,fold_map)
        new=dict(name=record['name'],selection=selection,feature=feature,train_run=record['train_run'],test_run=record['test_run'],
            subjects=len(eligible),examples=len(y),dimensions=xa.shape[1],pooled=probe.metrics(y,prob),folds=folds,
            mean={k:float(np.mean([f[k] for f in folds])) for k in record['mean']},
            std={k:float(np.std([f[k] for f in folds],ddof=1)) for k in record['mean']},PA_source_flags_excluded=True)
        dest=run/'quality_filtered_predictions';dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/(new['name']+'.npz'),subject_indices=groups,labels=y,probability=prob)
        filtered.append(new)
    updated=dict(result);updated['models']=filtered;updated['quality_policy']=policy
    probe.save(run/'quality_filtered_results.json',updated)
    audit=dict(passed=True,scope='All successful feature cache SHA and source stat bindings, equal disjoint ROI samples, all model predictions/pooled metrics, full unique 200-subject fold assignment; PA flagged source excluded in secondary refits.',
        subjects_attempted=200,subjects_extracted=len(caches),missing=missing,feature_counts=counts,
        model_count=len(audits),primary_AP_unchanged=True,PA_excluded=sorted(blocked),gpus=0)
    probe.save(run/'integrity_audit.json',audit)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
