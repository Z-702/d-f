"""CPU-only 3001 SMA candidate screen and VTK export; no model training."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import argparse,sys,json,subprocess,fcntl,zipfile
import xml.etree.ElementTree as ET
import numpy as np,nibabel as nib,vtk
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
OLD=Path('/data01/zixi/ISBI/result/chcp_cc_ho_julich_slicer3001_20261205')
sys.path.insert(0,str(OLD/'code'));import export_case as e
NAMES=['Hand_Hand','Foot_Foot','Tongue_Tongue']
COLORS=[(235,64,51),(255,166,31),(166,71,219)]
GROUPS={'SMA_bilateral_d05':('SMA','bilateral_union',.5),'SMA_contralateral_d05':('SMA','contralateral',.5),'SMA_bilateral_d03':('SMA','bilateral_union',.3),'SMA_contralateral_d03':('SMA','contralateral',.3),'M1region_control_d05':('Precentral','bilateral_union',.5)}

def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def status(run,phase,**kw):save(run/'status.json',dict(phase=phase,gpus=0,pid=os.getpid(),**kw));print(phase,kw,flush=True)

def prep_roi(run):
    image=nib.load(e.MSM/'atlas'/e.MAP);axis=image.header.get_axis(0);brain=image.header.get_axis(1);wanted=['RH-AVG','RF-AVG','LH-AVG','LF-AVG','T-AVG'];cols=[int(np.flatnonzero(axis.name=='tfMRI_MOTOR_'+n)[0]) for n in wanted]
    anatomy=nib.load(e.FSL/'HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz');xml=ET.parse(e.FSL/'HarvardOxford-Cortical.xml');index={x.text.strip():int(x.attrib['index']) for x in xml.findall('.//label')};vols={'SMA':np.asarray(anatomy.dataobj[...,index['Juxtapositional Lobule Cortex (formerly Supplementary Motor Cortex)']],np.float32),'Precentral':np.asarray(anatomy.dataobj[...,index['Precentral Gyrus']],np.float32)}
    spheres=OLD/'atlas';out=run/'slicer/3001';out.mkdir(parents=True,exist_ok=True);masks={};trees={};reports={};signature={str(e.MSM/'atlas'/e.MAP):e.sha(e.MSM/'atlas'/e.MAP),str(e.FSL/'HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz'):e.sha(e.FSL/'HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz')}
    for h in 'LR':
        folder=run/'mapping'/h;folder.mkdir(parents=True,exist_ok=True);sphere=spheres/f'S1200.{h}.sphere.32k_fs_LR.surf.gii';reg=OLD/'registrations'/h/'registered.native.surf.gii';signature[str(reg)]=e.sha(reg)
        source=np.zeros((32492,5),np.float32);valid=np.zeros(32492,bool)
        for structure,sl,part in brain.iter_structures():
            if structure==('CIFTI_STRUCTURE_CORTEX_LEFT' if h=='L' else 'CIFTI_STRUCTURE_CORTEX_RIGHT'):
                source[part.vertex]=np.asarray(image.dataobj)[cols][:,sl].T;valid[part.vertex]=True
        e.gii(folder/'source.gii',source,wanted,h);e.gii(folder/'valid.gii',valid,['valid'],h)
        e.wb('-metric-resample',folder/'source.gii',sphere,reg,'BARYCENTRIC',folder/'motor.gii','-current-roi',folder/'valid.gii','-valid-roi-out',folder/'motor_valid.gii')
        field=np.column_stack(nib.load(folder/'motor.gii').agg_data());good=nib.load(folder/'motor_valid.gii').agg_data()>0
        native=e.RAW/'MNINonLinear/Native';mid=nib.load(native/f'3001.{h}.midthickness.native.surf.gii');white=nib.load(e.RAW/f'T1w/Native/3001.{h}.white.native.surf.gii');xyz=mid.agg_data('pointset');points=white.agg_data('pointset');faces=white.agg_data('triangle');assert np.array_equal(faces,mid.agg_data('triangle'))
        cortex=np.zeros(len(xyz),bool);cortex[nib.freesurfer.read_label(str(e.RAW/f'T1w/3001/label/{h.lower()}h.cortex.label'))]=True;common=cortex&good&((xyz[:,0]<0) if h=='L' else (xyz[:,0]>0));weights=e.area(points,faces);verts=np.flatnonzero(cortex);trees[h]=(cKDTree(points[verts]),verts)
        coordinate=nib.affines.apply_affine(np.linalg.inv(anatomy.affine),xyz).T;region={k:common&(map_coordinates(v,coordinate,order=1,mode='constant')>=25) for k,v in vols.items()}
        scores={'bilateral_union':np.column_stack((np.maximum(field[:,0],field[:,2]),np.maximum(field[:,1],field[:,3]),field[:,4])),'contralateral':field[:,[0,1,4]] if h=='L' else field[:,[2,3,4]]}
        for group,(roi,mode,threshold) in GROUPS.items():
            hit=(scores[mode]>=threshold)&region[roi][:,None];num=hit.sum(1);code=np.full(len(points),-1,np.int16);single=num==1;code[single]=hit[single].argmax(1);code[num>1]=-2;masks[group,h]=code
            reports[group+'_'+h]={'anatomy_vertices':int(region[roi].sum()),'body_vertices':[int((code==c).sum()) for c in range(3)],'body_area_mm2':[float(weights[code==c].sum()) for c in range(3)],'ambiguous_vertices':int((code==-2).sum())}
            if group=='SMA_bilateral_d05':
                for c,name in enumerate(NAMES):
                    keep=code==c;tri=faces[keep[faces].all(1)]
                    if len(tri):e.mesh(out/'ROI_primary'/f'{h}_{name.split("_")[0]}.vtk',points,tri)
        np.savez_compressed(folder/'native_masks.npz',motor=field,**{g:masks[g,h] for g in GROUPS})
    return masks,trees,reports,signature

def tracking(run):
    folder=run/'tracking/3001';folder.mkdir(parents=True,exist_ok=True);marker=folder/'CC3_COMPLETE.json';source=e.BASE/'chcp144_msmt_wm3mm_20261103/tracking_work/3001'
    if marker.exists():
        p=folder/'tracts/CC_3.tck';r=json.loads(marker.read_text());assert e.sha(p)==r['sha256'];return p,r
    for component in ['TOM','endings_segmentations','bundle_segmentations']:
        p=folder/component
        if not p.exists():p.symlink_to(source/'tractseg'/component,target_is_directory=True)
    peaks=source/'msmt_fod/peaks.nii.gz';inputs=[peaks,source/'tractseg/TOM/CC_3.nii.gz',source/'tractseg/endings_segmentations/CC_3_b.nii.gz',source/'tractseg/endings_segmentations/CC_3_e.nii.gz',source/'tractseg/bundle_segmentations/CC_3.nii.gz']
    command=['/data01/zixi/ISBI/code/tractseg_env/bin/Tracking','-i',str(peaks),'-o',str(folder),'--tracking_dir','tracts','--bundles','CC_3','--nr_fibers','6000','--tracking_format','tck','--nr_cpus','2'];env=dict(os.environ,PATH='/data01/software/miniconda3/py310_23.3.1-0/bin:'+os.environ.get('PATH',''),MRTRIX_RNG_SEED=str(20261205+3001))
    with (folder/'tracking.log').open('w') as log:subprocess.run(command,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
    p=folder/'tracts/CC_3.tck';n=int(nib.streamlines.load(p,lazy_load=True).header['count']);assert n==6000;r={'count':n,'sha256':e.sha(p),'command':command,'input_sha256':{str(p):e.sha(p) for p in inputs}};save(marker,r);return p,r

def mdf_stats(curves,codes):
    rng=np.random.default_rng(20261205);samples={}
    for c in range(3):
        rows=np.flatnonzero(codes==c)
        if len(rows)>256:rows=np.sort(rng.choice(rows,256,replace=False))
        seq=[]
        for i in rows:
            x=curves[i];s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))];t=np.linspace(0,s[-1],25);seq.append(np.column_stack([np.interp(t,s,x[:,j]) for j in range(3)]))
        if len(seq):samples[c]=np.asarray(seq,np.float32)
    result={}
    for c,a in samples.items():
        for d,b in samples.items():
            if d<c or (c==d and len(a)<2):continue
            dist=[]
            for j in range(0,len(a),16):
                x=a[j:j+16];direct=np.linalg.norm(x[:,None]-b[None],axis=3).mean(2);flip=np.linalg.norm(x[:,None]-b[None,:,::-1],axis=3).mean(2);dist.append(np.minimum(direct,flip))
            dist=np.concatenate(dist)
            if c==d:np.fill_diagonal(dist,np.inf)
            result[NAMES[c]+'__'+NAMES[d]]={'sample_n':[len(a),len(b)],'median_nearest_from_first_mm':float(np.median(dist.min(1))),'median_nearest_from_second_mm':float(np.median(dist.min(0)))}
    return result

def main(run):
    run.mkdir(parents=True,exist_ok=True);lock=(run/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (run/'ALL_SMA_VISUALIZATION_COMPLETE.json').exists():return
    status(run,'mapping_external_motor_ROIs');masks,trees,roi,signatures=prep_roi(run);save(run/'roi_preflight.json',roi)
    status(run,'tracking_CC3',cpu_threads=2);cc3,proof3=tracking(run);cc4=e.TRACK/'tracts/CC_4.tck';proof4=json.loads((e.TRACK/'tracking_complete.json').read_text())['bundles']['CC_4'];assert e.sha(cc4)==proof4['sha256']
    curves=[];bundles=[];source=[]
    for bundle,p in [(3,cc3),(4,cc4)]:
        seq=[np.asarray(x,np.float32) for x in nib.streamlines.load(p,lazy_load=True).streamlines];assert len(seq)==6000;curves+=seq;bundles += [bundle]*len(seq);source+=list(range(len(seq)))
    status(run,'assigning_bilateral_endpoints');ends=np.asarray([[x[0],x[-1]] for x in curves]);distance={};vertex={}
    for h,(tree,verts) in trees.items():d,i=tree.query(ends);distance[h]=d;vertex[h]=verts[i]
    pref=np.stack((distance['L'],distance['R']),axis=2).argmin(2);opposite=pref[:,0]!=pref[:,1];left=np.where(pref[:,0]==0,0,1);right=1-left;rows=np.arange(len(curves));dl=distance['L'][rows,left];dr=distance['R'][rows,right];near=opposite&(dl<=3)&(dr<=3);vl=vertex['L'][rows,left];vr=vertex['R'][rows,right]
    curves=[x if left[i]==0 else x[::-1].copy() for i,x in enumerate(curves)];fields={'source_bundle':np.array(bundles),'source_streamline_id':np.array(source),'left_original_endpoint_index':left};group_reports={};files=[];out=run/'slicer/3001'
    for group in GROUPS:
        l=masks[group,'L'][vl];r=masks[group,'R'][vr];code=np.full(len(curves),-1,np.int32);code[~opposite]=-4;code[opposite&~near]=-3;code[near&((l==-2)|(r==-2))]=-2;eligible=near&(l==r)&(l>=0);code[eligible]=l[eligible];fields[group+'_class']=code
        report={'counts':[int((code==c).sum()) for c in range(3)],'CC3_counts':[int(((code==c)&(fields['source_bundle']==3)).sum()) for c in range(3)],'CC4_counts':[int(((code==c)&(fields['source_bundle']==4)).sum()) for c in range(3)],'ambiguous_fibers':int((code==-2).sum()),'unassigned':int((code==-1).sum()),'distance_failed':int((code==-3).sum()),'hemisphere_failed':int((code==-4).sum()),'sampled_MDF':mdf_stats(curves,code)};group_reports[group]=report
        for c,name in enumerate(NAMES):
            select=rows[code==c];p=out/group/(name+'.vtk');p.parent.mkdir(parents=True,exist_ok=True)
            if len(select):
                e.lines(p,curves,select,fields);reader=vtk.vtkPolyDataReader();reader.SetFileName(str(p));reader.Update();poly=vtk.vtkPolyData();poly.DeepCopy(reader.GetOutput());expected=vtk_to_numpy(poly.GetPoints().GetData()).copy();rgb=numpy_to_vtk(np.tile(np.asarray(COLORS[c],np.uint8),(poly.GetNumberOfPoints(),1)),deep=True);rgb.SetName('RGB');poly.GetPointData().SetScalars(rgb)
            else:poly=vtk.vtkPolyData();poly.SetPoints(vtk.vtkPoints());poly.SetLines(vtk.vtkCellArray())
            e.write_poly(p,poly);reader=vtk.vtkPolyDataReader();reader.SetFileName(str(p));reader.Update();assert reader.GetOutput().GetNumberOfLines()==len(select)
            if len(select):np.testing.assert_array_equal(vtk_to_numpy(reader.GetOutput().GetPoints().GetData()),expected)
            files.append({'file':str(p.relative_to(out)),'fibers':len(select),'sha256':e.sha(p),'empty':len(select)==0})
    save(out/'counts.json',{'complete':True,'subject':'3001','raw_CC3':6000,'raw_CC4':6000,'classes':NAMES,'groups':group_reports,'ROI':roi,'files':files,'source_signatures':signatures,'tracking_CC3':proof3,'tracking_CC4':proof4,'space':'native T1w/dMRI scanner RAS mm','rules':{'HO_probability':25,'primary_motor_d':.5,'predeclared_sensitivity_d':.3,'max_endpoint_distance_mm':3,'overlap':'exclude vertices passing more than one body threshold','bilateral_union':'Hand=max(RH-AVG,LH-AVG), Foot=max(RF-AVG,LF-AVG), Tongue=T-AVG. Threshold represents a UNION of external condition maps, not a Cohen d for a newly fitted combined contrast.','anatomy':'HO Juxtapositional Lobule Cortex is an operational SMA-complex candidate; not a precise individualized SMA-proper/pre-SMA boundary. M1 control uses HO Precentral Gyrus.'},'limitations':['No individual BOLD statistics or classification','One subject does not establish population geometry overlap','MDF uses at most 256 deterministically selected fibers per class; no dMRI model fitting','No guarantee of functionally complementary information or true axonal connectivity']})
    np.savez_compressed(run/'endpoint_assignment.npz',left_vertex=vl,right_vertex=vr,left_distance=dl,right_distance=dr,**fields)
    text='''3001：SMA 的 Hand/Foot/Tongue 双侧同类连接候选

每个文件夹内三个独立VTK：Hand_Hand（红）、Foot_Foot（橙）、Tongue_Tongue（紫）。全部统一左半球→右半球。
建议先查看 SMA_bilateral_d05，再与 SMA_contralateral_d05 比较。
SMA_bilateral_d03 / SMA_contralateral_d03 是事先指定的较宽阈值敏感性结果，不是主结果。
M1region_control_d05 是同一批CC3+CC4候选池内的HO中央前回对照，不是精确个体M1真值。
ROI_primary 文件夹是主方案左右半球的皮层ROI表面，便于检查位置。

SMA：HO Juxtapositional Lobule Cortex 概率>=25%。外部功能图：HCP S1200 MSMSulc Motor。
双侧规则：Hand取RH-AVG或LH-AVG的并集，Foot取RF-AVG或LF-AVG的并集；Tongue使用T-AVG。
这里的max仅实现外部区域并集，不是重新估计的“双侧运动Cohen d”。
同一顶点若满足多个身体部位阈值，标为ambiguous并排除。左右纤维端点均须距同侧原生白质表面<=3mm且命中相同类别。
新追踪6000条CC3，复用未改变的6000条CC4。没有修改原实验，没有训练模型，使用0GPU。
坐标：原生T1w/dMRI scanner RAS毫米。空类别保留有效空VTK，counts.json明确记录，不填造轨迹。

这只是单受试者外部图谱标签和几何候选的检查，没有用CHCP个体BOLD定义ROI，也未验证BOLD互补性。
counts.json 的MDF为最多256条/类、25点重采样后的完整曲线距离摘要；不是分类准确率。
'''
    (out/'使用说明.txt').write_text(text,encoding='utf-8');archive=run/'3001_SMA_Hand_Foot_Tongue_VTK.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(out.parent)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    save(run/'ALL_SMA_VISUALIZATION_COMPLETE.json',{'complete':True,'archive_sha256':e.sha(archive),'counts_sha256':e.sha(out/'counts.json')});status(run,'complete',groups={g:r['counts'] for g,r in group_reports.items()});print('ARCHIVE',str(archive),archive.stat().st_size,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);main(a.parse_args().run)
