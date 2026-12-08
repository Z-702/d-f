"""Pinned CPU-only CC HO+HCP preprocessing; no training or model selection."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
import argparse,fcntl,hashlib,json,resource,shutil,subprocess,sys,time,traceback
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
import legacy_endpoint_mapper as mapper
from fast_mni_warp import BatchFslWarp
from resample_chcp_cst_to_mni import transform_points_fsl
from legacy_signal_geometry import motor_residual,oriented_neighbor_indices
BASE=Path('/data01/zixi/ISBI/result'); RAWBASE=Path('/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip')
MSM=BASE/'chcp_slf_hcp_msmsulc_20261126'; CST=BASE/'chcp144_msmt_wm3mm_20261103'
LEFT=BASE/'chcp_af_ho_hcp_equalarea200_20261205/registrations'; OLD=BASE/'chcp_cc_ho_julich_slicer3001_20261205'
PILOT=BASE/'chcp_cc_dk_vs_hohcp3001_20261206'; TRACKOLD=BASE/'chcp_cc_fourclass_probe_20261122/subjects'
FS=Path('/data01/software/freesurfer'); FSL=Path('/data01/software/fsl'); ATLAS=FSL/'data/atlases'
WB=Path('/tmp/slf-workbench.iPufUMvP/usr/bin/wb_command'); MR=Path('/data01/software/miniconda3/py310_23.3.1-0/bin')
MAP=MSM/'atlas/HCP_S1200_997_tfMRI_ALLTASKS_level2_cohensd_hp200_s2_MSMSulc.dscalar.nii'
NAMES=['Hand','Foot','Tongue']; COLORS=[(70,50,200),(30,80,100),(225,70,130)]
mapper.LABEL_IDS=dict(zip(NAMES,range(3)));mapper.LABEL_VALUES={off+i:n for off in [1000,2000,3000,4000] for i,n in enumerate(NAMES,1)}

def now():return time.strftime('%Y-%m-%dT%H:%M:%S%z')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp.'+str(os.getpid()));q.write_text(json.dumps(x,ensure_ascii=False,indent=2));q.replace(p)
def load(p):return json.loads(Path(p).read_text())
def sig(p):
    p=Path(p).resolve();s=p.stat();return [str(p),s.st_size,s.st_mtime_ns]
def link(src,dst):
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_symlink():assert dst.resolve()==Path(src).resolve()
    elif dst.exists():assert dst.resolve()==Path(src).resolve(),str(dst)
    else:dst.symlink_to(Path(src).resolve(),target_is_directory=Path(src).is_dir())
def env(extra=None):
    e=dict(os.environ,FREESURFER_HOME=str(FS),FSFAST_HOME=str(FS/'fsfast'),MNI_DIR=str(FS/'mni'),FSLDIR=str(FSL),FSLOUTPUTTYPE='NIFTI_GZ',PATH=str(MR)+':'+str(FS/'bin')+':'+os.environ['PATH']);e.update(extra or {});return e
def run(cmd,log,extra=None):
    with Path(log).open('a') as f:
        f.write('\n'+now()+' '+ ' '.join(map(str,cmd))+'\n');f.flush();subprocess.run(list(map(str,cmd)),env=env(extra),stdout=f,stderr=subprocess.STDOUT,check=True)
def wb(log,*a):run([WB,*a],log,{'LD_LIBRARY_PATH':'/tmp/slf-workbench.iPufUMvP/usr/lib/x86_64-linux-gnu'})
def phase(folder,name,**kw):save(folder/'status.json',dict(phase=name,pid=os.getpid(),at=now(),gpus=0,**kw));print(now(),folder.name,name,kw,flush=True)
def limit():
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE);resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard) if hard!=-1 else 8192,hard))
def gii(p,a,names,h):
    a=np.asarray(a);a=a[:,None] if a.ndim==1 else a
    arrays=[nib.gifti.GiftiDataArray(np.asarray(a[:,i],np.float32),intent='NIFTI_INTENT_SHAPE',meta=nib.gifti.GiftiMetaData({'Name':n})) for i,n in enumerate(names)]
    nib.save(nib.gifti.GiftiImage(darrays=arrays,meta=nib.gifti.GiftiMetaData({'AnatomicalStructurePrimary':'CortexLeft' if h=='L' else 'CortexRight'})),p)
def metric(p):
    a=nib.load(p).agg_data();return np.column_stack(a) if isinstance(a,tuple) else np.asarray(a)[:,None]
def expected_inputs(sid):
    r=RAWBASE/sid;n=r/'MNINonLinear/Native';b=r/'MNINonLinear';m=b/'Results/tfMRI_Motor_AP'
    paths=[r/f'T1w/{sid}/mri/{x}' for x in ['orig.mgz','aparc+aseg.mgz']]+[r/'T1w/Diffusion/nodif_brain_mask.nii.gz',b/'T1w_restore.2.nii.gz']
    paths += [b/'xfms'/x for x in ['acpc_dc2standard.nii.gz','standard2acpc_dc.nii.gz']]
    for h in 'LR':
        paths += [r/f'T1w/{sid}/surf/{h.lower()}h.{x}' for x in ['white','pial']]+[r/f'T1w/{sid}/label/{h.lower()}h.cortex.label']
        paths += [n/f'{sid}.{h}.{x}' for x in ['midthickness.native.surf.gii','sphere.native.surf.gii','sphere.reg.reg_LR.native.surf.gii','sulc.native.shape.gii','roi.native.shape.gii']]
        paths += [r/f'T1w/Native/{sid}.{h}.white.native.surf.gii',b/f'{sid}.{h}.sphere.164k_fs_LR.surf.gii',b/f'{sid}.{h}.refsulc.164k_fs_LR.shape.gii']
        paths += [b/f'fsaverage_LR32k/{sid}.{h}.{x}' for x in ['sphere.32k_fs_LR.surf.gii','midthickness.32k_fs_LR.surf.gii']]
        paths += [m/f'tfMRI_Motor_AP.{h}.native.func.gii']
    paths += [m/'tfMRI_Motor_AP_Atlas.dtseries.nii',m/'Movement_Regressors.txt']+[m/'EVs'/f'{x}.txt' for x in ['lh','rh','lf','rf','t','cue']]
    t=CST/f'tracking_work/{sid}';paths += [t/'msmt_fod/peaks.nii.gz']
    for d in ['TOM','endings_segmentations','bundle_segmentations']:
        paths += sorted((t/'tractseg'/d).glob('CC*'))
        assert any((t/'tractseg'/d).glob('CC*')),(sid,d)
    paths += [LEFT/sid/'registered.native.surf.gii']
    return paths

def init(root):
    root.mkdir(parents=True,exist_ok=True);ids=(root/'subjects200.txt').read_text().split();folds=load(root/'folds.json');assert len(ids)==len(set(ids))==200
    assert len(folds)==5 and sorted(s for f in folds for s in f['test_subjects'])==sorted(ids)
    for f in folds:assert len(f['train_subjects'])==160 and len(f['test_subjects'])==40 and not set(f['train_subjects'])&set(f['test_subjects']) and set(f['train_subjects'])|set(f['test_subjects'])==set(ids)
    audit={sid:[sig(p) for p in expected_inputs(sid)] for sid in ids}
    files=[MAP,ATLAS/'HarvardOxford-Cortical.xml',ATLAS/'HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz',MSM/'bin/msm_ubuntu_v3',MSM/'atlas/MSMSulcStrainFinalconf',WB]
    files += sorted((root/'code').glob('*.py'))+sorted((root/'atlas').glob('*'))+[root/'subjects200.txt',root/'folds.json']
    protocol=dict(version=1,subjects=ids,gpus=0,workers=4,tracking_threads=2,surface_threads=1,nr_fibers=6000,classes=NAMES,HO='Precentral Gyrus probability >=25%',HCP='MSMSulc external997 Cohen d >=0.5; exclusive-positive Hand/Foot/Tongue vertices; contralateral hand/foot',extension='FreeSurfer mri_surf2volseg WM3mm; regheader nearest; endpoint np.rint',label_rule='One unique valid body class across either/both endpoints; distinct classes ambiguous; no individual BOLD in labels',signals='Motor AP full traces, native cortical MNI midthickness nearest <=4mm, both hemispheres, nuisance motion+trend+128s DCT; residual SD normalization; invalid signal drops model rows only',geometry='25 arclength points, actual FSL pull inversion tol1e-5 and max96; std2imgcoord independent check <=0.001mm; all6000 same-subject candidate neighbors20',seed=20261122,folds='Unchanged joint200 subject-level seed42 folds; no training',source_sha256={str(p):sha(p) for p in files},pilot_reference_sha256=sha(PILOT/'endpoint_assignments.npz'))
    if (root/'protocol.json').exists():assert load(root/'protocol.json')==protocol;assert load(root/'source_inventory.json')==audit
    else:save(root/'source_inventory.json',audit);save(root/'protocol.json',protocol)
    print('INIT_VERIFIED',len(ids),'subjects, 0GPU',flush=True)

def register(root,sid,h,folder):
    r=RAWBASE/sid;b=r/'MNINonLinear';n=b/'Native';name=sid+'.'+h;f=folder/'registrations'/h;f.mkdir(parents=True,exist_ok=True);target=f/'registered.native.surf.gii';log=f/'commands.log'
    original=n/(name+'.sphere.native.surf.gii');fs=n/(name+'.sphere.reg.reg_LR.native.surf.gii')
    reused=LEFT/sid/'registered.native.surf.gii' if h=='L' else (OLD/'registrations/R/registered.native.surf.gii' if sid=='3001' else None)
    if reused is not None:link(reused,target)
    elif not (f/'registration_complete.json').exists():
        wb(log,'-surface-affine-regression',original,fs,f/'affine.mat');wb(log,'-surface-apply-affine',original,f/'affine.mat',f/'affine.surf.gii');wb(log,'-surface-modify-sphere',f/'affine.surf.gii',100,f/'init.surf.gii')
        run([MSM/'bin/msm_ubuntu_v3','--conf='+str(MSM/'atlas/MSMSulcStrainFinalconf'),'--inmesh='+str(f/'init.surf.gii'),'--refmesh='+str(b/(name+'.sphere.164k_fs_LR.surf.gii')),'--indata='+str(n/(name+'.sulc.native.shape.gii')),'--refdata='+str(b/(name+'.refsulc.164k_fs_LR.shape.gii')),'--out='+str(f/'fit.'),'--format=GIFTI'],f/'msm.log',{'LD_LIBRARY_PATH':str(FSL/'lib')})
        shutil.copy2(f/'fit.sphere.reg.surf.gii',target);wb(log,'-set-structure',target,'CORTEX_LEFT' if h=='L' else 'CORTEX_RIGHT');save(f/'registration_complete.json',{'sha256':sha(target)})
    if reused is None:assert sha(target)==load(f/'registration_complete.json')['sha256']
    a=nib.load(original);z=nib.load(target);tri=a.agg_data('triangle');assert np.array_equal(tri,z.agg_data('triangle'));x=a.agg_data('pointset');y=z.agg_data('pointset');assert np.isfinite(y).all()
    def orient(v):
        t=v[tri];c=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);assert (np.linalg.norm(c,axis=1)>0).all();return (c*t.mean(1)).sum(1)
    flips=int((orient(x)*orient(y)<=0).sum());assert flips<=len(tri)*.001
    wb(log,'-metric-resample',b/(name+'.refsulc.164k_fs_LR.shape.gii'),b/(name+'.sphere.164k_fs_LR.surf.gii'),target,'BARYCENTRIC',f/'refsulc.gii')
    cortex=metric(n/(name+'.roi.native.shape.gii'))[:,0]>0;corr=float(np.corrcoef(metric(n/(name+'.sulc.native.shape.gii'))[cortex,0],metric(f/'refsulc.gii')[cortex,0])[0,1]);assert corr>=.5
    sphere=root/'atlas'/f'S1200.{h}.sphere.32k_fs_LR.surf.gii';assert np.array_equal(nib.load(sphere).agg_data('pointset'),nib.load(b/f'fsaverage_LR32k/{name}.sphere.32k_fs_LR.surf.gii').agg_data('pointset'))
    wb(log,'-surface-resample',n/(name+'.midthickness.native.surf.gii'),fs,sphere,'BARYCENTRIC',f/'reconstructed32k.surf.gii')
    error=float(np.linalg.norm(nib.load(f/'reconstructed32k.surf.gii').agg_data('pointset')-nib.load(b/f'fsaverage_LR32k/{name}.midthickness.32k_fs_LR.surf.gii').agg_data('pointset'),axis=1).max());assert error<=.001
    qc=dict(sha256=sha(target),reused_from=str(reused) if reused else None,flips=flips,faces=len(tri),sulc_r=corr,native32k_max_error_mm=error);save(f/'qc.json',qc);return target,qc

def annotations(root,sid,folder):
    r=RAWBASE/sid;raw=r/f'T1w/{sid}';subjectroot=folder/'freesurfer_subjects';s=subjectroot/sid;label=s/'label';label.mkdir(parents=True,exist_ok=True)
    for name in ['mri','surf']:link(raw/name,s/name)
    for p in (raw/'label').iterdir():
        if p.name not in ['lh.ho_hcp_motor.annot','rh.ho_hcp_motor.annot']:link(p,label/p.name)
    ctab=root/'atlas/ho_hcp_motor.ctab';hcpi=nib.load(MAP);scalar=hcpi.header.get_axis(0);brain=hcpi.header.get_axis(1)
    hoi=nib.load(ATLAS/'HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz');ix={x.text.strip():int(x.attrib['index']) for x in ET.parse(ATLAS/'HarvardOxford-Cortical.xml').findall('.//label')};volume=np.asarray(hoi.dataobj[...,ix['Precentral Gyrus']],np.float32);report={}
    for h in 'LR':
        phase(folder,'registration_'+h);registered,qc=register(root,sid,h,folder);f=folder/'registrations'/h;log=f/'commands.log'
        names=['RH-AVG','RF-AVG','T-AVG'] if h=='L' else ['LH-AVG','LF-AVG','T-AVG'];cols=[int(np.flatnonzero(scalar.name=='tfMRI_MOTOR_'+n)[0]) for n in names];values=np.zeros((32492,3),np.float32);valid=np.zeros(32492,bool)
        for structure,sl,part in brain.iter_structures():
            if structure==('CIFTI_STRUCTURE_CORTEX_LEFT' if h=='L' else 'CIFTI_STRUCTURE_CORTEX_RIGHT'):values[part.vertex]=np.asarray(hcpi.dataobj)[cols][:,sl].T;valid[part.vertex]=True
        gii(f/'source.gii',values,names,h);gii(f/'valid.gii',valid,['valid'],h);wb(log,'-metric-resample',f/'source.gii',root/'atlas'/f'S1200.{h}.sphere.32k_fs_LR.surf.gii',registered,'BARYCENTRIC',f/'motor.native.gii','-current-roi',f/'valid.gii','-valid-roi-out',f/'motor.valid.gii')
        field=metric(f/'motor.native.gii');good=metric(f/'motor.valid.gii')[:,0]>0;surface=nib.load(r/f'MNINonLinear/Native/{sid}.{h}.midthickness.native.surf.gii');xyz=surface.agg_data('pointset');tri=surface.agg_data('triangle');fspts,fstri=nib.freesurfer.read_geometry(str(raw/f'surf/{h.lower()}h.white'));white=nib.load(r/f'T1w/Native/{sid}.{h}.white.native.surf.gii');orig=nib.load(raw/'mri/orig.mgz');scanner=nib.affines.apply_affine(orig.affine@np.linalg.inv(orig.header.get_vox2ras_tkr()),fspts);err=float(np.linalg.norm(scanner-white.agg_data('pointset'),axis=1).max());assert err<.01 and np.array_equal(tri,fstri) and np.array_equal(tri,white.agg_data('triangle')) and len(field)==len(fspts)
        cortex=np.zeros(len(xyz),bool);cortex[nib.freesurfer.read_label(str(raw/f'label/{h.lower()}h.cortex.label'))]=True;prob=map_coordinates(volume,nib.affines.apply_affine(np.linalg.inv(hoi.affine),xyz).T,order=1,mode='constant');anatomy=cortex&good&(prob>=25)&((xyz[:,0]<0) if h=='L' else (xyz[:,0]>0));hits=(field>=.5)&anatomy[:,None];n=hits.sum(1);codes=np.zeros(len(xyz),np.int32);unique=n==1;codes[unique]=hits[unique].argmax(1)+1
        arr=np.asarray([[0,0,0,0],*[list(c)+[0] for c in COLORS]],np.int32);annot=label/f'{h.lower()}h.ho_hcp_motor.annot';assert not annot.is_symlink();nib.freesurfer.write_annot(annot,codes,arr,[b'unknown',b'Hand',b'Foot',b'Tongue'],fill_ctab=True);back,_,_=nib.freesurfer.read_annot(annot);np.testing.assert_array_equal(back[unique],codes[unique]);assert np.all(back[~unique]==-1)
        report[h]=dict(registration=qc,scanner_surface_max_error_mm=err,native_vertices=len(xyz),HO_precentral_vertices=int(anatomy.sum()),contrasts=names,columns=cols,body_vertices={n:int((codes==i+1).sum()) for i,n in enumerate(NAMES)},ambiguous_vertices=int((n>1).sum()),annot_sha256=sha(annot))
    save(folder/'surface_roi_audit.json',report);return subjectroot,ctab

def validate_volume(folder,ref):
    out=folder/'labels';before,after,mapped,reference=[nib.load(p) for p in [out/'ho_hcp_motor.mgz',out/'ho_hcp_motor_wm3mm.mgz',out/'ho_hcp_motor_wm3mm_in_diffusion.nii.gz',ref]];old=np.asarray(before.dataobj);new=np.asarray(after.dataobj);cortex=(old>=1000)&(old<3000);assert np.array_equal(old[cortex],new[cortex]);assert not np.any((new!=old)&~np.isin(old,[2,41,77]));assert mapped.shape==reference.shape and np.allclose(mapped.affine,reference.affine)
    xyz=np.indices(mapped.shape).reshape(3,-1).T;native=np.floor(nib.affines.apply_affine(np.linalg.inv(after.affine)@mapped.affine,xyz)+.5).astype(int);inside=((native>=0)&(native<np.array(after.shape))).all(1);expected=np.zeros(len(xyz),np.int32);expected[inside]=new[tuple(native[inside].T)];np.testing.assert_array_equal(expected.reshape(mapped.shape),np.asarray(mapped.dataobj));return out/'ho_hcp_motor_wm3mm_in_diffusion.nii.gz'
def volume(root,sid,folder,subjectroot,ctab):
    out=folder/'labels';out.mkdir(exist_ok=True);ref=RAWBASE/sid/'T1w/Diffusion/nodif_brain_mask.nii.gz'
    marker=out/'complete.json'
    if marker.exists():
        for p,digest in load(marker)['sha256'].items():assert sha(p)==digest
        return validate_volume(folder,ref)
    source=out/'ho_hcp_motor.mgz';wm=out/'ho_hcp_motor_wm3mm.mgz';target=out/'ho_hcp_motor_wm3mm_in_diffusion.nii.gz';extra={'SUBJECTS_DIR':str(subjectroot),'SUBJECT':sid};log=out/'freesurfer.log'
    # 3001 is the exact reviewed reference, including its native surface annotations.
    if sid=='3001':
        for h in ['lh','rh']:assert sha(subjectroot/f'{sid}/label/{h}.ho_hcp_motor.annot')==sha(PILOT/f'freesurfer_subjects/3001/label/{h}.ho_hcp_motor.annot')
        for p in [source,wm,target]:shutil.copy2(PILOT/'labels'/p.name,p)
    else:
        run([FS/'bin/mri_aparc2aseg','--s',sid,'--annot','ho_hcp_motor','--annot-table',ctab,'--o',source],log,extra)
        args=[FS/'bin/mri_surf2volseg','--i',source,'--o',wm,'--label-wm','--wmparc-dmax','3','--threads','1']
        for h,off in [('lh','3000'),('rh','4000')]:args+=['--'+h+'-annot',subjectroot/f'{sid}/label/{h}.ho_hcp_motor.annot',off,'--'+h+'-cortex-mask',subjectroot/f'{sid}/label/{h}.cortex.label','--'+h+'-white',subjectroot/f'{sid}/surf/{h}.white','--'+h+'-pial',subjectroot/f'{sid}/surf/{h}.pial']
        run(args,log,extra);run([FS/'bin/mri_vol2vol','--mov',wm,'--targ',ref,'--regheader','--nearest','--precision','int','--reg-final',out/'register.dat','--o',target],log,extra)
    result=validate_volume(folder,ref);save(marker,{'complete':True,'sha256':{str(p):sha(p) for p in [source,wm,target]}});return result

def tracking(sid,folder):
    old=TRACKOLD/sid;source=CST/f'tracking_work/{sid}';peaks=source/'msmt_fod/peaks.nii.gz';own=folder/'tracking';own.mkdir(exist_ok=True)
    if (old/'tracking_complete.json').exists():
        proof=load(old/'tracking_complete.json');p=old/'tracts/CC.tck';assert sha(p)==proof['bundles']['CC']['sha256'];assert proof['bundles']['CC']['count']==6000
        # Independently bind the reused cache to today's actual peaks/TOM/endings inputs.
        if 'inputs' in proof:
            def walk(x):
                if isinstance(x,list) and len(x)==3 and isinstance(x[0],str) and isinstance(x[1],int):assert sig(x[0])==x
                elif isinstance(x,dict):
                    for v in x.values():walk(v)
                elif isinstance(x,list):
                    for v in x:walk(v)
            walk(proof['inputs'])
        link(p,own/'CC.tck');return own/'CC.tck'
    p=own/'tracts/CC.tck';marker=own/'complete.json'
    if marker.exists():assert sha(p)==load(marker)['sha256'];return p
    for d in ['TOM','endings_segmentations','bundle_segmentations']:link(source/'tractseg'/d,own/d)
    run(['/data01/zixi/ISBI/code/tractseg_env/bin/Tracking','-i',peaks,'-o',own,'--tracking_dir','tracts','--bundles','CC','--nr_fibers','6000','--tracking_format','tck','--nr_cpus','2'],own/'tracking.log',{'MRTRIX_RNG_SEED':str(20261122+int(sid)),'MRTRIX_NTHREADS':'2'})
    assert sum(1 for _ in nib.streamlines.load(p,lazy_load=True).streamlines)==6000;save(marker,dict(complete=True,sha256=sha(p),seed=20261122+int(sid)));return p

def write_vtk(p,curves,rows,fields,color):
    poly=vtk.vtkPolyData();pts=vtk.vtkPoints();cells=vtk.vtkCellArray();sizes=np.array([len(curves[i]) for i in rows],dtype=int)
    if len(rows):
        points=np.concatenate([curves[i] for i in rows]);pts.SetData(numpy_to_vtk(points.astype(np.float32),deep=True));offset=0
        for n in sizes:cells.InsertNextCell(int(n),np.arange(offset,offset+n,dtype=np.int64));offset+=n
    poly.SetPoints(pts);poly.SetLines(cells)
    for name,a in fields.items():
        a=np.asarray(a)[rows].astype(np.int32);arr=numpy_to_vtk(a,deep=True);arr.SetName(name);poly.GetCellData().AddArray(arr)
    rgb=numpy_to_vtk(np.tile(np.asarray(color,np.uint8),(poly.GetNumberOfPoints(),1)),deep=True);rgb.SetName('RGB');poly.GetPointData().SetScalars(rgb);space=vtk.vtkStringArray();space.SetName('SPACE');space.InsertNextValue('RAS');poly.GetFieldData().AddArray(space)
    w=vtk.vtkPolyDataWriter();w.SetFileName(str(p));w.SetHeader('CHCP native T1w/dMRI scanner RAS mm. SPACE=RAS');w.SetFileTypeToBinary();w.SetInputData(poly);assert w.Write()==1
    r=vtk.vtkPolyDataReader();r.SetFileName(str(p));r.Update();back=r.GetOutput();assert back.GetNumberOfLines()==len(rows) and back.GetNumberOfPoints()==poly.GetNumberOfPoints()
    if len(rows):np.testing.assert_array_equal(vtk_to_numpy(back.GetPoints().GetData()),points);np.testing.assert_array_equal(vtk_to_numpy(back.GetCellData().GetArray('source_streamline_id')),rows)

def resample(x):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))];u,ix=np.unique(s,return_index=True);assert len(u)>1 and np.isfinite(x).all();return np.column_stack([np.interp(np.linspace(0,u[-1],25),u,x[ix,c]) for c in range(3)]).astype(np.float32)
def model_cache(sid,folder,curves,labels):
    r=RAWBASE/sid;b=r/'MNINonLinear';m=b/'Results/tfMRI_Motor_AP';native=np.array([resample(x) for x in curves]);warp=BatchFslWarp(b/'xfms/acpc_dc2standard.nii.gz',b/'xfms/standard2acpc_dc.nii.gz',max_iterations=96)
    flat=native.reshape(-1,3);mapped=np.concatenate([warp.transform(flat[i:i+10000]) for i in range(0,len(flat),10000)]);check=np.linspace(0,len(flat)-1,256,dtype=int)
    inverse=transform_points_fsl(mapped[check],str(FSL/'bin/std2imgcoord'),str(r/'T1w/Diffusion/nodif_brain_mask.nii.gz'),str(b/'T1w_restore.2.nii.gz'),str(b/'xfms/acpc_dc2standard.nii.gz'));error=float(np.linalg.norm(inverse-flat[check],axis=1).max());assert error<=.001
    geometry=mapped.reshape(native.shape).astype(np.float32);ends=geometry[:,[0,-1]];lookup={};dist={};vertex={};tr=float(nib.load(m/'tfMRI_Motor_AP_Atlas.dtseries.nii').header.get_axis(0).step);motion=np.loadtxt(m/'Movement_Regressors.txt');frames=len(motion);assert abs(tr-.71)<1e-6
    for h in 'LR':
        surface=nib.load(b/f'Native/{sid}.{h}.midthickness.native.surf.gii');xyz=surface.agg_data('pointset');cortex=nib.freesurfer.read_label(str(r/f'T1w/{sid}/label/{h.lower()}h.cortex.label'));goodside=xyz[cortex,0]<0 if h=='L' else xyz[cortex,0]>0;verts=cortex[goodside];tree=cKDTree(xyz[verts]);d,ix=tree.query(ends);dist[h]=d;vertex[h]=verts[ix]
    preferred=np.stack([dist['L'],dist['R']],axis=2).argmin(2);opposite=preferred[:,0]!=preferred[:,1];side=np.where(preferred[:,0]==0,0,1);rows=np.arange(len(curves));vl=vertex['L'][rows,side];vr=vertex['R'][rows,1-side];dl=dist['L'][rows,side];dr=dist['R'][rows,1-side];near=opposite&(dl<=4)&(dr<=4);use=np.flatnonzero((labels>=0)&near);banks={};indices={};valids={};vertices={};rawbanks={}
    for h,verts in [('L',vl),('R',vr)]:
        unique,inv=np.unique(verts[use],return_inverse=True);data=metric(m/f'tfMRI_Motor_AP.{h}.native.func.gii');assert data.shape[1]==frames and data.shape[0]==len(nib.load(b/f'Native/{sid}.{h}.midthickness.native.surf.gii').agg_data('pointset'))
        raw=data[unique].astype(np.float32);good=np.isfinite(raw).all(1)&(raw.mean(1)>0)&(raw.std(1)>1e-6);safe=raw.copy();safe[~good]=0;residual,ok=motor_residual(safe.T,motion,tr);ok&=good;residual[~ok]=0
        banks[h]=residual;rawbanks[h]=raw;vertices[h]=unique;indices[h]=inv;valids[h]=ok[inv]
    keep=valids['L']&valids['R'];selected=use[keep];query,neighbors=oriented_neighbor_indices(geometry,selected,side[selected]);assert len(np.unique(selected))==len(selected)
    path=folder/'inputs.npz';np.savez_compressed(path,geometry_native=native,geometry_mni=geometry,labels_all=labels.astype(np.int16),labels=labels[selected].astype(np.int16),source_streamline_id=selected.astype(np.int32),query=query.astype(np.int32),neighbors=neighbors,left_endpoint_index=side.astype(np.int8),endpoint_mni=ends[selected[:,None],np.stack([side[selected],1-side[selected]],axis=1)],left_vertex=vl[selected],right_vertex=vr[selected],left_distance_mm=dl[selected],right_distance_mm=dr[selected],bold_left=banks['L'],bold_right=banks['R'],bold_left_raw=rawbanks['L'],bold_right_raw=rawbanks['R'],bold_left_vertex=vertices['L'],bold_right_vertex=vertices['R'],left_index=indices['L'][keep],right_index=indices['R'][keep],TR=np.array(tr),frames=np.array(frames),EV_names=np.asarray(['lh','rh','lf','rf','t','cue']))
    with np.load(path) as z:
        np.testing.assert_array_equal(z['labels'],z['labels_all'][z['source_streamline_id']]);assert z['neighbors'].shape==(len(selected),20);assert np.isfinite(z['bold_left']).all() and np.isfinite(z['bold_right']).all();assert np.isfinite(z['geometry_mni']).all();assert z['endpoint_mni'].shape==(len(selected),2,3)
    qc=dict(model_rows=len(selected),model_class_counts={n:int((labels[selected]==i).sum()) for i,n in enumerate(NAMES)},raw_anatomical_labeled=int((labels>=0).sum()),anatomical_rows_failing_bilateral_distance=int(((labels>=0)&~near).sum()),rows_failing_signal=len(use)-len(selected),frames=frames,TR=tr,warp=warp.stats,independent_fsl_max_error_mm=error)
    save(folder/'input_qc.json',qc);return qc

def verified(root,sid,deep=True):
    p=root/f'subjects/{sid}/complete.json'
    if not p.exists():return False
    x=load(p);assert x['complete'] and x['protocol_sha256']==sha(root/'protocol.json');assert x['sources']==[sig(s[0]) for s in load(root/'source_inventory.json')[sid]]
    if deep:
        for file,digest in x['output_sha256'].items():assert sha(file)==digest,(sid,file)
    return True

def subject(root,sid):
    folder=root/'subjects'/sid;folder.mkdir(parents=True,exist_ok=True);lock=(folder/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if verified(root,sid):return
    inventory=load(root/'source_inventory.json')[sid];assert [sig(x[0]) for x in inventory]==inventory
    try:
        phase(folder,'native_ROI');subjectroot,ctab=annotations(root,sid,folder);phase(folder,'WM3mm');vol=volume(root,sid,folder,subjectroot,ctab);phase(folder,'tracking_whole_CC');tck=tracking(sid,folder)
        curves=[np.asarray(x,np.float32) for x in nib.streamlines.load(tck,lazy_load=True).streamlines];assert len(curves)==6000;ends=np.array([[x[0],x[-1]] for x in curves]);image=nib.load(vol);a=mapper.classify_streamlines(ends[:,0],ends[:,1],image,np.asarray(image.dataobj,np.int32));assert a['start_inside'].all() and a['end_inside'].all();labels=a['labels'];rows=np.arange(len(curves));fields=dict(source_streamline_id=rows,HO_HCP_class=labels,HO_HCP_start_value=a['start_values'],HO_HCP_end_value=a['end_values'])
        if sid=='3001':
            with np.load(PILOT/'endpoint_assignments.npz') as z:
                for k,v in dict(endpoint_xyz=ends,**fields).items():np.testing.assert_array_equal(v,z[k])
            assert [(labels==i).sum() for i in range(3)]==[89,312,124]
        np.savez_compressed(folder/'anatomical_labels.npz',endpoint_xyz=ends,**fields);out=folder/'vtk';out.mkdir(exist_ok=True)
        for i,n in enumerate(NAMES):write_vtk(out/(n+'.vtk'),curves,rows[labels==i],fields,COLORS[i])
        phase(folder,'geometry_and_Motor_AP_cache');qc=model_cache(sid,folder,curves,labels);sources=[sig(x[0]) for x in inventory];assert sources==inventory
        products=[vol,folder/'anatomical_labels.npz',folder/'inputs.npz',folder/'input_qc.json',folder/'surface_roi_audit.json']+list(out.glob('*.vtk'))+[subjectroot/f'{sid}/label/{h}.ho_hcp_motor.annot' for h in ['lh','rh']]
        support={n:dict(both_ends_same=int(((labels==i)&np.isin(a['start_values'],[off+i+1 for off in [1000,2000,3000,4000]])&np.isin(a['end_values'],[off+i+1 for off in [1000,2000,3000,4000]])).sum())) for i,n in enumerate(NAMES)}
        for i,n in enumerate(NAMES):support[n]['one_end_only']=int((labels==i).sum())-support[n]['both_ends_same']
        record=dict(complete=True,subject=sid,at=now(),gpus=0,protocol_sha256=sha(root/'protocol.json'),sources=sources,track_sha256=sha(tck),raw_tracks=6000,class_counts={n:int((labels==i).sum()) for i,n in enumerate(NAMES)},ambiguous=int((labels==-2).sum()),unassigned=int((labels==-1).sum()),support=support,input_qc=qc,output_sha256={str(p):sha(p) for p in products})
        save(folder/'complete.json',record);assert verified(root,sid)
        link(out,root/'vtk'/sid);link(vol,root/'labelmaps'/(sid+'.nii.gz'));link(folder/'inputs.npz',root/'inputs'/(sid+'.npz'));phase(folder,'complete',counts=record['class_counts'],model_rows=qc['model_rows'])
    except Exception as ex:
        save(folder/'failure.json',dict(at=now(),error=repr(ex),traceback=traceback.format_exc()));phase(folder,'failed',error=repr(ex));raise

def audit(root):
    ids=load(root/'protocol.json')['subjects'];records=[]
    for sid in ids:
        assert verified(root,sid);x=load(root/f'subjects/{sid}/complete.json');records.append(dict(subject=sid,input=str(root/f'inputs/{sid}.npz'),sha256=sha(root/f'inputs/{sid}.npz'),class_counts=x['class_counts'],input_qc=x['input_qc']))
    save(root/'input_manifest200.json',dict(complete=True,subjects=records,unique_subjects=len(set(x['subject'] for x in records)),protocol_sha256=sha(root/'protocol.json')))
    save(root/'ALL_200_HO_HCP_COMPLETE.json',dict(complete=True,finished=now(),subjects=200,manifest_sha256=sha(root/'input_manifest200.json'),model_usable_subjects=sum(x['input_qc']['model_rows']>0 for x in records),subjects_with_all3_model_classes=sum(all(x['input_qc']['model_class_counts'][n]>0 for n in NAMES) for x in records),gpus=0))

def controller(root):
    lock=(root/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);ids=load(root/'protocol.json')['subjects'];active={};attempts={s:0 for s in ids};done=set(s for s in ids if verified(root,s));failed={}
    # Resume must not overlap orphaned workers from an interrupted controller.
    for sid in ids:
        p=root/f'subjects/{sid}/worker.lock';p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('a') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('Existing subject worker '+sid+'; retain controller lock and investigate before resume')
    while len(done)+len(failed)<len(ids) or active:
        for sid,(proc,log) in list(active.items()):
            rc=proc.poll()
            if rc is None:continue
            log.close();del active[sid]
            if rc==0 and verified(root,sid):done.add(sid)
            elif attempts[sid]>=2:failed[sid]=load(root/f'subjects/{sid}/failure.json') if (root/f'subjects/{sid}/failure.json').exists() else {'returncode':rc}
        for sid in ids:
            if len(active)>=4:break
            if sid in done or sid in active or sid in failed:continue
            attempts[sid]+=1;f=root/f'subjects/{sid}';f.mkdir(parents=True,exist_ok=True);log=(f/'worker.log').open('a');proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--root',str(root),'--subject',sid],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env());active[sid]=(proc,log)
        state=dict(phase='processing',pid=os.getpid(),at=now(),gpus=0,completed=len(done),target=200,active={s:dict(pid=p.pid,phase=load(root/f'subjects/{s}/status.json').get('phase')) if (root/f'subjects/{s}/status.json').exists() else dict(pid=p.pid,phase='starting') for s,(p,_) in active.items()},failed=failed,attempts={s:v for s,v in attempts.items() if v})
        save(root/'status.json',state)
        if not active and len(done)+len(failed)==200:break
        time.sleep(15)
    if failed:state['phase']='needs_attention';save(root/'status.json',state);return
    phase(root,'final_integrity_audit',completed=200);audit(root);phase(root,'complete_200_verified',completed=200)

def main():
    limit();p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--init',action='store_true');p.add_argument('--subject');p.add_argument('--controller',action='store_true');p.add_argument('--audit',action='store_true');a=p.parse_args()
    if a.init:init(a.root)
    elif a.subject:subject(a.root,a.subject)
    elif a.controller:controller(a.root)
    elif a.audit:audit(a.root)
    else:p.error('choose action')
if __name__=='__main__':main()
