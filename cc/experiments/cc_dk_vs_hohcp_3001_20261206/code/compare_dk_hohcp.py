"""HO/HCP and modified-DK on the same whole-CC tracks and identical FS WM3mm rule."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import importlib.util,json,sys,shutil,fcntl,zipfile
import xml.etree.ElementTree as ET
import numpy as np,nibabel as nib,vtk
from scipy.ndimage import map_coordinates
from vtk.util.numpy_support import vtk_to_numpy,numpy_to_vtk
BASE=Path('/data01/zixi/ISBI/result');CST=BASE/'chcp144_msmt_wm3mm_20261103';OLD=BASE/'chcp_cc_ho_julich_slicer3001_20261205';DKRUN=BASE/'chcp_cc_cst_labels3001_20261206';RUN=BASE/'chcp_cc_dk_vs_hohcp3001_20261206';CC=BASE/'chcp_cc_fourclass_probe_20261122/subjects/3001'
sys.path.insert(0,str(OLD/'code'));import export_case as e
def mod(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def status(phase,**x):save(RUN/'status.json',dict(phase=phase,pid=os.getpid(),gpus=0,**x));print(phase,x,flush=True)
COLORS={'Hand':(70,50,200),'Foot':(30,80,100),'Tongue':(225,70,130)}

def native_annotations():
    subjectroot=RUN/'freesurfer_subjects';subject=subjectroot/'3001';label=subject/'label';label.mkdir(parents=True,exist_ok=True);raw=e.RAW/'T1w/3001'
    for name in ['mri','surf']:
        p=subject/name
        if not p.exists():p.symlink_to(raw/name,target_is_directory=True)
    for p in (raw/'label').iterdir():
        if p.name in ['lh.ho_hcp_motor.annot','rh.ho_hcp_motor.annot']:continue
        if not (label/p.name).exists():(label/p.name).symlink_to(p,target_is_directory=p.is_dir())
    atlas=RUN/'atlas';atlas.mkdir(exist_ok=True);ctab=atlas/'ho_hcp_motor.ctab';ctab.write_text('0 unknown 0 0 0 0\n'+''.join(f'{i} {name} {color[0]} {color[1]} {color[2]} 0\n' for i,(name,color) in enumerate(COLORS.items(),1)))
    hcpi=nib.load(e.MSM/'atlas'/e.MAP);scalar=hcpi.header.get_axis(0);brain=hcpi.header.get_axis(1);hoi=nib.load(e.FSL/'HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz');ix={x.text.strip():int(x.attrib['index']) for x in ET.parse(e.FSL/'HarvardOxford-Cortical.xml').findall('.//label')};volume=np.asarray(hoi.dataobj[...,ix['Precentral Gyrus']],np.float32);report={}
    for h in 'LR':
        folder=RUN/'mapping'/h;folder.mkdir(parents=True,exist_ok=True);names=['RH-AVG','RF-AVG','T-AVG'] if h=='L' else ['LH-AVG','LF-AVG','T-AVG'];columns=[int(np.flatnonzero(scalar.name=='tfMRI_MOTOR_'+n)[0]) for n in names];values=np.zeros((32492,3),np.float32);valid=np.zeros(32492,bool)
        for structure,sl,part in brain.iter_structures():
            if structure==('CIFTI_STRUCTURE_CORTEX_LEFT' if h=='L' else 'CIFTI_STRUCTURE_CORTEX_RIGHT'):values[part.vertex]=np.asarray(hcpi.dataobj)[columns][:,sl].T;valid[part.vertex]=True
        e.gii(folder/'source.gii',values,names,h);e.gii(folder/'valid.gii',valid,['valid'],h);e.wb('-metric-resample',folder/'source.gii',OLD/'atlas'/f'S1200.{h}.sphere.32k_fs_LR.surf.gii',OLD/'registrations'/h/'registered.native.surf.gii','BARYCENTRIC',folder/'native.gii','-current-roi',folder/'valid.gii','-valid-roi-out',folder/'native_valid.gii')
        field=np.column_stack(nib.load(folder/'native.gii').agg_data());good=nib.load(folder/'native_valid.gii').agg_data()>0;surface=nib.load(e.RAW/f'MNINonLinear/Native/3001.{h}.midthickness.native.surf.gii');xyz=surface.agg_data('pointset');fspts,fstri=nib.freesurfer.read_geometry(str(raw/f'surf/{h.lower()}h.white'));assert len(fspts)==len(field) and np.array_equal(fstri,surface.agg_data('triangle'))
        cortex=np.zeros(len(xyz),bool);cortex[nib.freesurfer.read_label(str(raw/f'label/{h.lower()}h.cortex.label'))]=True;prob=map_coordinates(volume,nib.affines.apply_affine(np.linalg.inv(hoi.affine),xyz).T,order=1,mode='constant');anatomy=cortex&good&(prob>=25)&((xyz[:,0]<0) if h=='L' else (xyz[:,0]>0));hits=(field>=.5)&anatomy[:,None];n=hits.sum(1);codes=np.zeros(len(xyz),np.int32);unique=n==1;codes[unique]=hits[unique].argmax(1)+1
        ctab_array=np.asarray([[0,0,0,0],*[list(c)+[0] for c in COLORS.values()]],np.int32);annot=label/f'{h.lower()}h.ho_hcp_motor.annot';nib.freesurfer.write_annot(annot,codes,ctab_array,[b'unknown',b'Hand',b'Foot',b'Tongue'],fill_ctab=True);back,_,_=nib.freesurfer.read_annot(annot);np.testing.assert_array_equal(back[unique],codes[unique])
        # Scope evidence: these are surface parcels, not labels stored inside CST streamlines.
        dk,_,dknames=nib.freesurfer.read_annot(CST/f'freesurfer_subjects/3001/label/{h.lower()}h.motor_cortex.annot')
        report[h]={'native_vertices':len(xyz),'HO_precentral_vertices':int(anatomy.sum()),'HCP_contrasts':names,'body_vertices':dict(zip(COLORS,[int((codes==i).sum()) for i in [1,2,3]])),'ambiguous_functional_vertices':int((n>1).sum()),'DK_motor_surface_vertices':{dknames[i].decode():int((dk==i).sum()) for i in [34,35,36,37]},'annotation_sha256':e.sha(annot)}
    return subjectroot,ctab,report

def make_volume(base,subjectroot,ctab):
    out=RUN/'labels';out.mkdir(exist_ok=True);source=out/'ho_hcp_motor.mgz';wm=out/'ho_hcp_motor_wm3mm.mgz';target=out/'ho_hcp_motor_wm3mm_in_diffusion.nii.gz';env={'SUBJECTS_DIR':str(subjectroot),'SUBJECT':'3001','OMP_NUM_THREADS':'2','MRTRIX_NTHREADS':'2'};log=RUN/'freesurfer.log'
    base.run([base.FS/'bin/mri_aparc2aseg','--s','3001','--annot','ho_hcp_motor','--annot-table',ctab,'--o',source],log,env)
    args=[base.FS/'bin/mri_surf2volseg','--i',source,'--o',wm,'--label-wm','--wmparc-dmax','3','--threads','2']
    for h,off in [('lh','3000'),('rh','4000')]:args+=['--'+h+'-annot',subjectroot/f'3001/label/{h}.ho_hcp_motor.annot',off,'--'+h+'-cortex-mask',subjectroot/f'3001/label/{h}.cortex.label','--'+h+'-white',subjectroot/f'3001/surf/{h}.white','--'+h+'-pial',subjectroot/f'3001/surf/{h}.pial']
    base.run(args,log,env);ref=e.RAW/'T1w/Diffusion/nodif_brain_mask.nii.gz';base.run([base.FS/'bin/mri_vol2vol','--mov',wm,'--targ',ref,'--regheader','--nearest','--precision','int','--reg-final',out/'source_target_bound.register.dat','--o',target],log,env)
    before,after,mapped,reference=[nib.load(p) for p in [source,wm,target,ref]];old=np.asarray(before.dataobj);new=np.asarray(after.dataobj);cortex=(old>=1000)&(old<3000);assert np.array_equal(old[cortex],new[cortex]);assert not np.any((new!=old)&~np.isin(old,[2,41,77]));assert mapped.shape==reference.shape and np.allclose(mapped.affine,reference.affine)
    xyz=np.indices(mapped.shape).reshape(3,-1).T;native=np.floor(nib.affines.apply_affine(np.linalg.inv(after.affine)@mapped.affine,xyz)+.5).astype(int);inside=((native>=0)&(native<np.array(after.shape))).all(1);expected=np.zeros(len(xyz),np.int32);expected[inside]=new[tuple(native[inside].T)];np.testing.assert_array_equal(expected.reshape(mapped.shape),np.asarray(mapped.dataobj));return target

def main():
    RUN.mkdir(parents=True,exist_ok=True);lock=(RUN/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (RUN/'ALL_COMPARISON_COMPLETE.json').exists():return
    base=mod('reference',CST/'code/chcp130_preprocess_v3.py');mapper=mod('mapper',CST/'code/legacy_endpoint_mapper.py');status('making_HO_HCP_native_surface_labels');subjectroot,ctab,roi=native_annotations();save(RUN/'surface_scope_audit.json',roi);status('FreeSurfer_WM3mm_same_as_CST');volume=make_volume(base,subjectroot,ctab)
    status('classifying_same_6000_CC_tracks');path=CC/'tracts/CC.tck';proof=json.loads((CC/'tracking_complete.json').read_text())['bundles']['CC'];assert e.sha(path)==proof['sha256'];curves=[np.asarray(x,np.float32) for x in nib.streamlines.load(path,lazy_load=True).streamlines];assert len(curves)==6000;ends=np.array([[x[0],x[-1]] for x in curves]);rows=np.arange(len(curves))
    dk_image=nib.load(CST/'labels/3001/motor_wm_3mm_in_diffusion.nii.gz');mapper.LABEL_VALUES.update({k:base.NAMES[v] for k,v in base.MOTOR.items()});dk=mapper.classify_streamlines(ends[:,0],ends[:,1],dk_image,np.asarray(dk_image.dataobj,np.int32))
    # Validate identity to the preceding exported DK comparison before changing the mapping.
    with np.load(DKRUN/'endpoint_assignments.npz') as z:np.testing.assert_array_equal(dk['labels'],z['CST_motor_class']);np.testing.assert_array_equal(ends,z['endpoint_xyz'])
    names=['Hand','Foot','Tongue'];mapper.LABEL_IDS={n:i for i,n in enumerate(names)};mapper.LABEL_VALUES={off+i:n for off in [1000,2000,3000,4000] for i,n in enumerate(names,1)};image=nib.load(volume);ho=mapper.classify_streamlines(ends[:,0],ends[:,1],image,np.asarray(image.dataobj,np.int32));assert ho['start_inside'].all() and ho['end_inside'].all()
    out=RUN/'vtk/3001';out.mkdir(parents=True,exist_ok=True);files=[]
    for p in (DKRUN/'vtk/3001').glob('*.vtk'):
        target=out/'DK_CST_rules'/p.name;target.parent.mkdir(exist_ok=True);shutil.copy2(p,target)
    fields={'source_streamline_id':rows,'DK_class':dk['labels'],'HO_HCP_class':ho['labels'],'HO_HCP_start_value':ho['start_values'],'HO_HCP_end_value':ho['end_values']}
    support={}
    for i,name in enumerate(names):
        select=rows[ho['labels']==i];p=out/'HO_HCP_CST_WM3mm'/(name+'.vtk');p.parent.mkdir(exist_ok=True)
        if len(select):
            e.lines(p,curves,select,fields);r=vtk.vtkPolyDataReader();r.SetFileName(str(p));r.Update();poly=vtk.vtkPolyData();poly.DeepCopy(r.GetOutput());rgb=numpy_to_vtk(np.tile(np.asarray(COLORS[name],np.uint8),(poly.GetNumberOfPoints(),1)),deep=True);rgb.SetName('RGB');poly.GetPointData().SetScalars(rgb)
        else:poly=vtk.vtkPolyData();poly.SetPoints(vtk.vtkPoints());poly.SetLines(vtk.vtkCellArray())
        e.write_poly(p,poly);a=np.array([mapper.LABEL_VALUES.get(int(v),'')==name for v in ho['start_values']]);b=np.array([mapper.LABEL_VALUES.get(int(v),'')==name for v in ho['end_values']]);support[name]={'both_ends_same':int(((ho['labels']==i)&a&b).sum()),'one_end_only':int(((ho['labels']==i)&(a^b)).sum())}
    for p in sorted(out.rglob('*.vtk')):
        r=vtk.vtkPolyDataReader();r.SetFileName(str(p));r.Update();poly=r.GetOutput();files.append({'file':str(p.relative_to(out)),'fibers':poly.GetNumberOfLines(),'points':poly.GetNumberOfPoints(),'empty':poly.GetNumberOfLines()==0,'sha256':e.sha(p)})
    hcounts={n:int((ho['labels']==i).sum()) for i,n in enumerate(names)};dcounts={n:int((dk['labels']==i).sum()) for i,n in enumerate(base.NAMES)};cross={str(a):{str(b):int(((dk['labels']==a)&(ho['labels']==b)).sum()) for b in [-2,-1,0,1,2]} for a in [-2,-1,0,1,2,3]}
    summary={'complete':True,'subject':'3001','raw_CC_tracks':6000,'space':'native T1w/dMRI scanner RAS mm','DK_counts':dcounts,'HO_HCP_counts':hcounts,'HO_HCP_support':support,'HO_HCP_ambiguous':int((ho['labels']==-2).sum()),'HO_HCP_unassigned':int((ho['labels']==-1).sum()),'files':files,'scope_audit':roi,'cross_table_DK_by_HO_HCP':cross,'DK_class_ids':dict(zip(base.NAMES,range(4))),'HO_HCP_class_ids':dict(zip(names,range(3))),'shared_protocol':'Same 6000 original whole-CC streamlines; same FreeSurfer mri_surf2volseg WM3mm procedure, regheader nearest-volume mapping, numpy.rint endpoint sampling and unique valid motor class across endpoints. One-end-only matches retained.','HO_HCP_definition':'HO Precentral Gyrus probability >=25%; hemisphere-specific contralateral Hand/Foot and Tongue external HCP contrasts d>=0.5. Multiply positive vertices excluded. Native annotations converted to cortex+WM3mm with original CST commands.','not_equivalent_classes':'DK Face is not HCP Tongue; DK Leg is not precisely Foot; HCP Motor has no independent Trunk localizer. No Trunk or Face labels fabricated in HO/HCP.','new_tracking':False,'individual_BOLD_used':False,'source_sha256':{str(p):e.sha(p) for p in [path,volume,CST/'labels/3001/motor_wm_3mm_in_diffusion.nii.gz',CST/'code/legacy_endpoint_mapper.py',e.MSM/'atlas'/e.MAP,e.FSL/'HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz']}}
    save(out/'comparison.json',summary);np.savez_compressed(RUN/'endpoint_assignments.npz',endpoint_xyz=ends,**fields)
    (out/'使用说明.txt').write_text('''3001：修改版DK与HO+HCP Motor对照

DK_CST_rules：原CST修改版DK，Face/Hand/Trunk/Leg四个VTK，与上一版逐条一致。
HO_HCP_CST_WM3mm：HO中央前回>=25%交集外部HCP Motor d>=0.5，Hand/Foot/Tongue三个VTK。
左右半球采用对侧手/足及Tongue对比；同时命中多个功能条件的顶点排除。

两版均使用完全相同的整束CC6000条原始轨迹、FreeSurfer WM3mm白质扩展、regheader最近邻体积映射、端点numpy.rint采样及CST单一有效类别规则。
只有一个运动区端点命中的纤维也保留；两端命中不同类别则为ambiguous。
Hand两版同色，Foot与DK Leg同色仅方便视觉比较，不代表标签定义完全相同。
Tongue不等同Face，现有HCP Motor没有独立Trunk条件，因此没有人为补出Face或Trunk。

修改版DK是个体完整皮层表面的运动区分区，并扩展成白质3mm体积；它不是CST纤维内部的分段。
上一版CC标签由CC端点查询该体积得到。comparison.json 记录原生表面顶点数、体积和源文件指纹。
所有坐标为原生T1w/dMRI scanner RAS毫米。未读取个体BOLD、未训练、未新追踪。
''',encoding='utf-8');archive=RUN/'3001_CC_DK_vs_HO_HCP_VTK.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(out.parent)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and sum(n.endswith('.vtk') for n in z.namelist())==7
    save(RUN/'ALL_COMPARISON_COMPLETE.json',{'complete':True,'archive_sha256':e.sha(archive),'comparison_sha256':e.sha(out/'comparison.json')});status('complete',DK=dcounts,HO_HCP=hcounts);print('ARCHIVE',str(archive),archive.stat().st_size,flush=True)
if __name__=='__main__':main()
