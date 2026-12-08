"""One-subject, CPU-only, bilateral HO/Juelich + external Motor visualization."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse, fcntl, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import vtk
from vtk.util.numpy_support import numpy_to_vtk

BASE=Path('/data01/zixi/ISBI/result')
MSM=BASE/'chcp_slf_hcp_msmsulc_20261126'
RAW=Path('/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip/3001')
TRACK=BASE/'chcp_cc_motor_pilot_20261121/subjects/3001'
FSL=Path('/data01/software/fsl/data/atlases')
WB=Path('/tmp/slf-workbench.iPufUMvP/usr/bin/wb_command')
MAP='HCP_S1200_997_tfMRI_ALLTASKS_level2_cohensd_hp200_s2_MSMSulc.dscalar.nii'
CLASS=['Precentral_Hand','Precentral_Foot','Postcentral_Hand','Postcentral_Foot']

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def save(p,d):
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False))

def wb(*a):
    e=dict(os.environ,LD_LIBRARY_PATH='/tmp/slf-workbench.iPufUMvP/usr/lib/x86_64-linux-gnu')
    subprocess.run([str(WB),*map(str,a)],env=e,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)

def gii(p,values,names,side):
    values=np.asarray(values)
    if values.ndim==1:values=values[:,None]
    arrays=[nib.gifti.GiftiDataArray(np.asarray(values[:,i],np.float32),intent='NIFTI_INTENT_SHAPE',meta=nib.gifti.GiftiMetaData({'Name':n})) for i,n in enumerate(names)]
    nib.save(nib.gifti.GiftiImage(darrays=arrays,meta=nib.gifti.GiftiMetaData({'AnatomicalStructurePrimary':'CortexLeft' if side=='L' else 'CortexRight'})),p)

def meshstats(before,after,tri):
    def oriented(x):
        v=x[tri];c=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);return (c*v.mean(1)).sum(1),np.linalg.norm(c,axis=1)
    a,u=oriented(before);b,v=oriented(after)
    assert np.isfinite(after).all() and (u>0).all() and (v>0).all()
    return dict(flipped=int((a*b<=0).sum()),faces=len(tri))

def register(run,h):
    folder=run/'registrations'/h;folder.mkdir(parents=True,exist_ok=True)
    native=RAW/'MNINonLinear/Native';base=RAW/'MNINonLinear';name='3001.'+h
    original=native/(name+'.sphere.native.surf.gii');fs=native/(name+'.sphere.reg.reg_LR.native.surf.gii')
    target=folder/'registered.native.surf.gii'
    if h=='L':
        real=MSM/'registrations/3001/registered.native.surf.gii'
        if not target.exists():target.symlink_to(real)
    elif not (folder/'registration_complete.json').exists():
        wb('-surface-affine-regression',original,fs,folder/'affine.mat')
        wb('-surface-apply-affine',original,folder/'affine.mat',folder/'affine.surf.gii')
        wb('-surface-modify-sphere',folder/'affine.surf.gii',100,folder/'init.surf.gii')
        cmd=[str(MSM/'bin/msm_ubuntu_v3'),'--conf='+str(MSM/'atlas/MSMSulcStrainFinalconf'),'--inmesh='+str(folder/'init.surf.gii'),'--refmesh='+str(base/(name+'.sphere.164k_fs_LR.surf.gii')),'--indata='+str(native/(name+'.sulc.native.shape.gii')),'--refdata='+str(base/(name+'.refsulc.164k_fs_LR.shape.gii')),'--out='+str(folder/'fit.'),'--format=GIFTI','--verbose']
        with (folder/'msm.log').open('w') as log:subprocess.run(cmd,env=dict(os.environ,LD_LIBRARY_PATH='/data01/software/fsl/lib'),stdout=log,stderr=subprocess.STDOUT,check=True)
        shutil.copy2(folder/'fit.sphere.reg.surf.gii',target);wb('-set-structure',target,'CORTEX_RIGHT');save(folder/'registration_complete.json',{'sha256':sha(target)})
    orig=nib.load(original);out=nib.load(target)
    assert np.array_equal(orig.agg_data('triangle'),out.agg_data('triangle'))
    qc=meshstats(orig.agg_data('pointset'),out.agg_data('pointset'),orig.agg_data('triangle'))
    assert qc['flipped']<=qc['faces']*.001
    ref=base/(name+'.refsulc.164k_fs_LR.shape.gii');sphere=base/(name+'.sphere.164k_fs_LR.surf.gii')
    wb('-metric-resample',ref,sphere,target,'BARYCENTRIC',folder/'refsulc.gii')
    cortex=nib.load(native/(name+'.roi.native.shape.gii')).agg_data()>0
    a=nib.load(native/(name+'.sulc.native.shape.gii')).agg_data();b=nib.load(folder/'refsulc.gii').agg_data()
    qc['sulc_r']=float(np.corrcoef(a[cortex],b[cortex])[0,1]);assert qc['sulc_r']>=.5
    return target,qc

def area(points,faces):
    v=points[faces];a=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)/6
    return np.bincount(faces.ravel(),weights=np.repeat(a,3),minlength=len(points))

def write_poly(path,poly):
    path.parent.mkdir(parents=True,exist_ok=True)
    # Slicer uses this field to preserve scanner RAS coordinates.
    field=vtk.vtkStringArray();field.SetName('SPACE');field.InsertNextValue('RAS');poly.GetFieldData().AddArray(field)
    writer=vtk.vtkPolyDataWriter();writer.SetHeader('CHCP 3001 native T1w/dMRI scanner RAS mm. SPACE=RAS');writer.SetFileName(str(path));writer.SetFileTypeToBinary();writer.SetInputData(poly);assert writer.Write()==1
    reader=vtk.vtkPolyDataReader();reader.SetFileName(str(path));reader.Update();back=reader.GetOutput()
    assert back.GetNumberOfPoints()==poly.GetNumberOfPoints() and back.GetNumberOfCells()==poly.GetNumberOfCells()

def mesh(path,points,faces):
    use,ix=np.unique(faces,return_inverse=True);p=vtk.vtkPoints();p.SetData(numpy_to_vtk(np.asarray(points[use],np.float32),deep=True));pol=vtk.vtkPolyData();pol.SetPoints(p)
    cells=vtk.vtkCellArray()
    for t in ix.reshape(-1,3):cells.InsertNextCell(3,t)
    pol.SetPolys(cells);write_poly(path,pol)

def lines(path,curves,rows,fields):
    if not len(rows):return False
    sizes=np.array([len(curves[i]) for i in rows]);points=np.concatenate([curves[i] for i in rows]);p=vtk.vtkPoints();p.SetData(numpy_to_vtk(points.astype(np.float32),deep=True))
    cells=vtk.vtkCellArray();offset=0
    for n in sizes:cells.InsertNextCell(int(n),np.arange(offset,offset+n,dtype=np.int64));offset+=n
    poly=vtk.vtkPolyData();poly.SetPoints(p);poly.SetLines(cells)
    for name,values in fields.items():
        arr=numpy_to_vtk(np.asarray(values)[rows].astype(np.int32),deep=True);arr.SetName(name);poly.GetCellData().AddArray(arr)
        repeated=numpy_to_vtk(np.repeat(np.asarray(values)[rows].astype(np.int32),sizes),deep=True);repeated.SetName(name);poly.GetPointData().AddArray(repeated)
    write_poly(path,poly);return True

def main(run):
    run.mkdir(parents=True,exist_ok=True)
    lock=(run/'export.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (run/'ALL_EXPORT_COMPLETE.json').exists():return
    out=run/'slicer';out.mkdir(exist_ok=True);im=nib.load(MSM/'atlas'/MAP);scalar,brain=im.header.get_axis(0),im.header.get_axis(1)
    report={'subject':'3001','complete':False,'gpus':0,'space':'native T1w/dMRI scanner RAS mm','source_hcp_sha256':sha(MSM/'atlas'/MAP),'thresholds':{'anatomical_probability':25,'motor_cohens_d':.5,'endpoint_white_surface_distance_mm':3},'rules':'Maximum probability across member anatomical parcels >=25; exclude pre/post or M1/S1 overlaps. Select Hand/Foot by external contrast >=0.5 and exceeding competing contrast. Both ends must hit same class. No individual BOLD selection or QC in this visualization.','classes':CLASS,'hemispheres':{},'files':[]}
    atlas={}
    for tag,xml,filename in [('HO','HarvardOxford-Cortical.xml','HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz'),('Julich','Juelich.xml','Juelich/Juelich-prob-2mm.nii.gz')]:
        ix={x.text.strip():int(x.attrib['index']) for x in ET.parse(FSL/xml).findall('.//label')};a=nib.load(FSL/filename);atlas[tag]=(ix,a)
    surfaces={};masks={};lookup={}
    for h in 'LR':
        print('Mapping hemisphere',h,flush=True);sphere=run/'atlas'/f'S1200.{h}.sphere.32k_fs_LR.surf.gii';registered,qc=register(run,h)
        native=RAW/'MNINonLinear/Native';name='3001.'+h
        assert np.array_equal(nib.load(sphere).agg_data('pointset'),nib.load(RAW/'MNINonLinear/fsaverage_LR32k'/(name+'.sphere.32k_fs_LR.surf.gii')).agg_data('pointset'))
        labels=['RH-AVG','RF-AVG'] if h=='L' else ['LH-AVG','LF-AVG'];cols=[int(np.flatnonzero(scalar.name=='tfMRI_MOTOR_'+n)[0]) for n in labels]
        values=np.zeros((32492,2),np.float32);valid=np.zeros(32492,bool)
        for structure,sl,part in brain.iter_structures():
            if structure==('CIFTI_STRUCTURE_CORTEX_LEFT' if h=='L' else 'CIFTI_STRUCTURE_CORTEX_RIGHT'):
                values[part.vertex]=np.asarray(im.dataobj)[cols][:,sl].T;valid[part.vertex]=True
        folder=run/'registrations'/h;gii(folder/'source.gii',values,labels,h);gii(folder/'valid.gii',valid,['valid'],h)
        wb('-metric-resample',folder/'source.gii',sphere,registered,'BARYCENTRIC',folder/'motor.native.gii','-current-roi',folder/'valid.gii','-valid-roi-out',folder/'motor.valid.gii')
        motor=np.column_stack(nib.load(folder/'motor.native.gii').agg_data());good=nib.load(folder/'motor.valid.gii').agg_data()>0
        white=nib.load(RAW/'T1w/Native'/(name+'.white.native.surf.gii'));points,tri=white.agg_data('pointset'),white.agg_data('triangle');mid=nib.load(native/(name+'.midthickness.native.surf.gii'));coords=mid.agg_data('pointset');assert np.array_equal(tri,mid.agg_data('triangle'))
        fspts,fstri=nib.freesurfer.read_geometry(str(RAW/f'T1w/3001/surf/{h.lower()}h.white'));orig=nib.load(RAW/'T1w/3001/mri/orig.mgz');scanner=nib.affines.apply_affine(orig.affine@np.linalg.inv(orig.header.get_vox2ras_tkr()),fspts);err=float(np.linalg.norm(scanner-points,axis=1).max());assert err<.01 and np.array_equal(tri,fstri)
        cortex=np.zeros(len(points),bool);cortex[nib.freesurfer.read_label(str(RAW/f'T1w/3001/label/{h.lower()}h.cortex.label'))]=True
        common=cortex&good&((coords[:,0]<0) if h=='L' else (coords[:,0]>0));weights=area(points,tri);surfaces[h]=(points,tri,cortex)
        verts=np.flatnonzero(cortex);lookup[h]=(cKDTree(points[verts]),verts)
        mesh(out/'surfaces'/f'{h}_white_cortex.vtk',points,tri[cortex[tri].all(1)])
        hr={'registration':qc,'scanner_surface_max_error_mm':err,'contrast_names':labels,'zero_based_columns':cols,'atlas':{}}
        for tag,(ix,a) in atlas.items():
            if tag=='HO':groups=[['Precentral Gyrus'],['Postcentral Gyrus']]
            else:groups=[[s for s in ix if 'Primary motor cortex' in s and s.endswith(' '+h) and any(t in s for t in ['BA4a','BA4p'])],[s for s in ix if 'Primary somatosensory cortex' in s and s.endswith(' '+h) and any(t in s for t in ['BA1 ','BA2 ','BA3a ','BA3b '])]]
            assert [len(g) for g in groups]==([1,1] if tag=='HO' else [2,4]);xyz=nib.affines.apply_affine(np.linalg.inv(a.affine),coords).T
            anat=[common&(map_coordinates(np.maximum.reduce([np.asarray(a.dataobj[...,ix[s]],np.float32) for s in g]),xyz,order=1,mode='constant')>=25) for g in groups];conflict=anat[0]&anat[1];code=np.full(len(points),-1,np.int16);info={}
            for i in range(2):
                for body in range(2):
                    c=2*i+body;keep=anat[i]&~conflict&(motor[:,body]>=.5)&(motor[:,body]>motor[:,1-body]);assert not (code[keep]>=0).any();code[keep]=c
                    ts=tri[keep[tri].all(1)];info[CLASS[c]]={'vertices':int(keep.sum()),'area_mm2':float(weights[keep].sum()),'triangles':len(ts)}
                    if len(ts):mesh(out/tag/'ROI'/f'{h}_{CLASS[c]}.vtk',points,ts)
            if conflict.any():mesh(out/tag/'ROI'/f'{h}_anatomical_conflict.vtk',points,tri[conflict[tri].all(1)])
            masks[tag,h]=code;info['anatomical_conflict_area_mm2']=float(weights[conflict].sum());hr['atlas'][tag]=info
        report['hemispheres'][h]=hr
    marker=json.loads((TRACK/'tracking_complete.json').read_text());curves=[];bundle=[];source=[]
    for k in ['CC_4','CC_5']:
        p=TRACK/'tracts'/(k+'.tck');assert sha(p)==marker['bundles'][k]['sha256'];cc=[np.asarray(x,np.float32) for x in nib.streamlines.load(p,lazy_load=True).streamlines];assert len(cc)==6000
        curves+=cc;bundle += [int(k[-1])]*len(cc);source+=list(range(len(cc)))
    ends=np.array([[x[0],x[-1]] for x in curves]);dist={};vertex={}
    for h,(tree,verts) in lookup.items():
        d,i=tree.query(ends);dist[h]=d;vertex[h]=verts[i]
    # Each endpoint is assigned independently to its nearest anatomical hemisphere.
    preferred=np.stack([dist['L'],dist['R']],axis=2).argmin(2);opposite=preferred[:,0]!=preferred[:,1];leftend=np.where(preferred[:,0]==0,0,1);rightend=1-leftend;rows=np.arange(len(curves));dl=dist['L'][rows,leftend];dr=dist['R'][rows,rightend];near=opposite&(dl<=3)&(dr<=3)
    vl=vertex['L'][rows,leftend];vr=vertex['R'][rows,rightend];codes={}
    for tag in atlas:
        l=masks[tag,'L'][vl];r=masks[tag,'R'][vr];code=np.full(len(curves),-1,np.int32);code[~opposite]=-3;code[opposite&~near]=-2;use=near&(l==r)&(l>=0);code[use]=l[use];codes[tag]=code
    fields={'source_bundle':np.array(bundle),'source_streamline_id':np.array(source),'HO_class':codes['HO'],'Julich_class':codes['Julich'],'atlas_disagreement':(codes['HO']!=codes['Julich']).astype(int)}
    lines(out/'CC_all_labels.vtk',curves,rows,fields)
    for tag in atlas:
        counts=[]
        for c,name in enumerate(CLASS):
            use=rows[codes[tag]==c];counts.append(len(use));lines(out/tag/'fibers'/f'{name}.vtk',curves,use,fields)
        lines(out/tag/'fibers'/'Unassigned.vtk',curves,rows[codes[tag]<0],fields);report[tag+'_fiber_counts']=counts
    changed=codes['HO']!=codes['Julich'];lines(out/'CC_atlas_disagreement.vtk',curves,rows[changed],fields);report['disagreement_fibers']=int(changed.sum());report['both_classified_fibers']=int(((codes['HO']>=0)&(codes['Julich']>=0)).sum());report['raw_fibers']=len(rows)
    np.savez_compressed(out/'endpoint_assignment.npz',endpoint_xyz=ends,left_endpoint_index=leftend,left_vertex=vl,right_vertex=vr,left_distance_mm=dl,right_distance_mm=dr,**fields)
    shutil.copy2(RAW/'T1w/T1w_acpc_dc_restore_brain.nii.gz',out/'T1w_brain.nii.gz')
    for p in sorted(out.rglob('*')):
        if p.is_file():report['files'].append({'path':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':sha(p)})
    report['complete']=True;save(out/'manifest.json',report);save(run/'ALL_EXPORT_COMPLETE.json',{'complete':True,'manifest_sha256':sha(out/'manifest.json')});print(json.dumps({k:report[k] for k in ['raw_fibers','HO_fiber_counts','Julich_fiber_counts','disagreement_fibers']},indent=2),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);args=a.parse_args();main(args.run)
