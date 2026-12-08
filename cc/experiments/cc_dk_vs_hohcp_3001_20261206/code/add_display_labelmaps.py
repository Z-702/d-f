"""Add optional, compact display-only motor labelmaps to the review package."""
from pathlib import Path
import json,sys,zipfile
import numpy as np,nibabel as nib
import compare_dk_hohcp as c
e=c.e;r=c.RUN;out=r/'vtk/3001';report=json.loads((out/'comparison.json').read_text());done=json.loads((r/'ALL_COMPARISON_COMPLETE.json').read_text());assert done['complete'] and e.sha(out/'comparison.json')==done['comparison_sha256']
folder=out/'labelmaps';folder.mkdir(exist_ok=True);descriptions=[]
for tag,path,mapping,names in [
    ('DK',c.CST/'labels/3001/motor_wm_3mm_in_diffusion.nii.gz',{off+num:i for off in [1000,2000,3000,4000] for num,i in [(35,1),(34,2),(37,3),(36,4)]},{1:'Face',2:'Hand',3:'Leg',4:'Trunk'}),
    ('HO_HCP',r/'labels/ho_hcp_motor_wm3mm_in_diffusion.nii.gz',{off+i:i for off in [1000,2000,3000,4000] for i in [1,2,3]},{1:'Hand',2:'Foot',3:'Tongue'})]:
    image=nib.load(path);original=np.asarray(image.dataobj);data=np.zeros(original.shape,np.int16)
    for old,new in mapping.items():data[original==old]=new
    p=folder/(tag+'_motor_WM3mm_display.nii.gz');new=nib.Nifti1Image(data,image.affine,image.header.copy());new.set_data_dtype(np.int16);nib.save(new,p);back=nib.load(p);np.testing.assert_array_equal(np.asarray(back.dataobj),data);np.testing.assert_array_equal(back.affine,image.affine)
    descriptions.append({'atlas':tag,'file':str(p.relative_to(out)),'sha256':e.sha(p),'shape':list(data.shape),'IJK_to_RAS':image.affine.tolist(),'class_ids':names,'voxel_counts':{str(i):int((data==i).sum()) for i in [0,*names]},'display_only':True})
report['display_labelmaps']=descriptions;(out/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
p=out/'使用说明.txt';text=p.read_text(encoding='utf-8');note='\nlabelmaps 文件夹另附两张显示用的皮层+白质3mm标签体积。可作为LabelMap载入Slicer，直观看标签所在位置。它们只将原体积编码重新编号以便显示，未参与重新分类；类别编号见comparison.json。\n'
if note not in text:p.write_text(text+note,encoding='utf-8')
archive=r/'3001_CC_DK_vs_HO_HCP_VTK.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.rglob('*')):
        if p.is_file():z.write(p,str(p.relative_to(out.parent)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
(r/'ALL_COMPARISON_COMPLETE.json').write_text(json.dumps({'complete':True,'archive_sha256':e.sha(archive),'comparison_sha256':e.sha(out/'comparison.json')},indent=2));print('Packaged seven VTKs and two display labelmaps:',archive.stat().st_size,'bytes')
