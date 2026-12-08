"""Render audit and fixed-protocol results; never change labels or fitted models."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import argparse, json
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();run=args.run
    source=run/'quality_filtered_results.json'
    if not source.exists():source=run/'results.json'
    results=json.loads(source.read_text())
    assert results['complete']
    records={r['name']:r for r in results['models']}
    fig,ax=plt.subplots(1,3,figsize=(15,4.7),constrained_layout=True)
    sid='3001';report=json.loads((run/'subjects'/sid/'complete.json').read_text())
    surf=nib.load('/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip/3001/MNINonLinear/fsaverage_LR32k/3001.L.midthickness.32k_fs_LR.surf.gii').agg_data('pointset')
    ax[0].scatter(surf[::3,1],surf[::3,2],s=.35,c='#cbd1d5',alpha=.5,rasterized=True)
    colors=['#d85d35','#286eaf']
    for r,c in zip(report['runs']['AP']['roi_sets']['atlas'],colors):
        xyz=surf[r['sampled_vertices']]
        ax[0].scatter(xyz[:,1],xyz[:,2],s=9,color=c,label=r['roi'].replace('LH_',''))
    ax[0].set(xlabel='MNI y (mm)',ylabel='MNI z (mm)',title='A  Label mapping: subject 3001')
    ax[0].set_aspect('equal');ax[0].legend(frameon=False)
    signals=[]
    for q in sorted((run/'subjects').glob('*/features.npz')):
        with np.load(q) as z:
            if 'atlas__AP__glm_z' in z:signals.append(z['atlas__AP__glm_z'])
    a=np.asarray(signals);rng=np.random.default_rng(42)
    boot=a[rng.integers(0,len(a),size=(2000,len(a)))].mean(1)
    x=np.arange(5)
    for i,(label,c) in enumerate(zip(['IFG','PostTemp'],colors)):
        m=a[:,i,:].mean(0);lo,hi=np.quantile(boot[:,i,:],[.025,.975],axis=0)
        ax[1].errorbar(x+(i-.5)*.08,m,yerr=[m-lo,hi-m],fmt='o-',color=c,capsize=3,label=label)
    ax[1].axhline(0,color='gray',lw=.7)
    ax[1].set(xticks=x,xticklabels=['L foot','L hand','R foot','R hand','Tongue'],ylabel='GLM coefficient / residual SD',title=f'B  Motor AP response (n={len(a)})')
    ax[1].tick_params(axis='x',rotation=25);ax[1].legend(frameon=False)
    features=['coords','glm_z','trace_z','epoch_t']
    xx=np.arange(len(features))
    for j,(direction,color) in enumerate(zip(['AP','PA'],['#4a7a60','#9b61a3'])):
        rr=[records['atlas__'+direction+'_to_'+direction+'__'+f] for f in features]
        ax[2].errorbar(xx+(j-.5)*.12,[r['mean']['accuracy']*100 for r in rr],yerr=[r['std']['accuracy']*100 for r in rr],fmt='o',color=color,capsize=3,label=direction)
    ax[2].axhline(50,color='gray',ls='--',label='Chance')
    ax[2].set(xticks=xx,xticklabels=['Coordinates','5-condition\nGLM','Full BOLD','Tongue\nwaveform'],ylabel='Accuracy (%)',ylim=(35,104),title='C  Subject-level 5-fold mean +/- SD')
    ax[2].legend(frameon=False)
    fig.savefig(run/'screening_summary.png',dpi=180)
    plt.close(fig)
    lines=['# CHCP Motor IFG / PostTemp screening results','',
        'Operational labels: EvLab SN220 left IFG=2 and PostTemp=5; candidate Broca/Wernicke areas, not individual exact truth.',
        'ROI means with equal sampled vertex counts; subject-disjoint KFold5 seed42; no coordinates in BOLD-only models.','',
        '| ROI selection | Train/test | Features | Subjects | Accuracy mean±SD (%) | MacroF1 mean±SD (%) | AUC mean±SD |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in results['models']:
        if r['feature'] not in ['coords','glm_z','trace_z','epoch_t']:continue
        m,s=r['mean'],r['std']
        lines.append(f"| {r['selection']} | {r['train_run']}→{r['test_run']} | {r['feature']} | {r['subjects']} | {m['accuracy']*100:.2f}±{s['accuracy']*100:.2f} | {m['macro_f1']*100:.2f}±{s['macro_f1']*100:.2f} | {m['auc']:.4f}±{s['auc']:.4f} |")
    lines+=['','All model and per-fold metrics: '+source.name+'. Scope: ROI-level screening, not AF/Evidence classification or proof of activation/causal coupling.','']
    (run/'screening_report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(figure=str(run/'screening_summary.png'),report=str(run/'screening_report.md'),subjects_AP=len(a))))


if __name__=='__main__':main()
