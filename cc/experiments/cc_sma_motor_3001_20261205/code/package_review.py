"""Make a nonempty, interpretable SMA-coverage and M1-candidate VTK package."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import json,sys,shutil,zipfile
import xml.etree.ElementTree as ET
import numpy as np,nibabel as nib,vtk
from scipy.ndimage import map_coordinates
from vtk.util.numpy_support import numpy_to_vtk
import sma_visualize as m
e=m.e
RUN=Path('/data01/zixi/ISBI/result/chcp_cc_sma_motor3001_20261205')
OUT=RUN/'review/3001';OUT.mkdir(parents=True,exist_ok=True)
done=json.loads((RUN/'ALL_SMA_VISUALIZATION_COMPLETE.json').read_text());assert done['complete'] and e.sha(RUN/'slicer/3001/counts.json')==done['counts_sha256']
counts=json.loads((RUN/'slicer/3001/counts.json').read_text())
for name in m.NAMES:
    src=RUN/'slicer/3001/M1region_control_d05'/(name+'.vtk');dest=OUT/'M1region_candidates'/(name+'.vtk');dest.parent.mkdir(exist_ok=True);shutil.copy2(src,dest)
with np.load(RUN/'endpoint_assignment.npz') as z:fields={k:z[k] for k in z.files if not k.endswith('_vertex') and k not in ['left_distance','right_distance']}
curves=[]
for bundle,p in [(3,RUN/'tracking/3001/tracts/CC_3.tck'),(4,e.TRACK/'tracts/CC_4.tck')]:
    seq=[np.asarray(x,np.float32) for x in nib.streamlines.load(p,lazy_load=True).streamlines];assert len(seq)==6000;curves+=seq
curves=[x if fields['left_original_endpoint_index'][i]==0 else x[::-1].copy() for i,x in enumerate(curves)]
for bundle,color in [(3,(150,150,150)),(4,(100,150,190))]:
    select=np.flatnonzero(fields['source_bundle']==bundle);path=OUT/'SMA_coverage'/f'CC{bundle}_all.vtk';e.lines(path,curves,select,fields)
    r=vtk.vtkPolyDataReader();r.SetFileName(str(path));r.Update();poly=vtk.vtkPolyData();poly.DeepCopy(r.GetOutput());rgb=numpy_to_vtk(np.tile(np.asarray(color,np.uint8),(poly.GetNumberOfPoints(),1)),deep=True);rgb.SetName('RGB');poly.GetPointData().SetScalars(rgb);e.write_poly(path,poly)
a=nib.load(e.FSL/'HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz');ix={x.text.strip():int(x.attrib['index']) for x in ET.parse(e.FSL/'HarvardOxford-Cortical.xml').findall('.//label')};vol=np.asarray(a.dataobj[...,ix['Juxtapositional Lobule Cortex (formerly Supplementary Motor Cortex)']],np.float32)
for h in 'LR':
    mid=nib.load(e.RAW/f'MNINonLinear/Native/3001.{h}.midthickness.native.surf.gii');white=nib.load(e.RAW/f'T1w/Native/3001.{h}.white.native.surf.gii');xyz=mid.agg_data('pointset');points=white.agg_data('pointset');faces=white.agg_data('triangle');cortex=np.zeros(len(points),bool);cortex[nib.freesurfer.read_label(str(e.RAW/f'T1w/3001/label/{h.lower()}h.cortex.label'))]=True
    prob=map_coordinates(vol,nib.affines.apply_affine(np.linalg.inv(a.affine),xyz).T,order=1,mode='constant');keep=cortex&(prob>=25)&((xyz[:,0]<0) if h=='L' else (xyz[:,0]>0));tri=faces[keep[faces].all(1)];assert len(tri)>0;p=OUT/'SMA_coverage'/f'{h}_HO_SMA_anatomical.vtk';e.mesh(p,points,tri)
    r=vtk.vtkPolyDataReader();r.SetFileName(str(p));r.Update();poly=vtk.vtkPolyData();poly.DeepCopy(r.GetOutput());rgb=numpy_to_vtk(np.tile(np.asarray((30,180,110),np.uint8),(poly.GetNumberOfPoints(),1)),deep=True);rgb.SetName('RGB');poly.GetPointData().SetScalars(rgb);e.write_poly(p,poly)
for p in (RUN/'slicer/3001/ROI_primary').glob('*.vtk'):
    folder=OUT/'SMA_external_functional_ROI';folder.mkdir(exist_ok=True);shutil.copy2(p,folder/p.name)
audit=OUT/'audit';audit.mkdir(exist_ok=True);shutil.copy2(RUN/'sma_anatomical_audit.json',audit/'sma_anatomical_audit.json');shutil.copy2(RUN/'slicer/3001/counts.json',audit/'full_screening_counts.json')
files=[]
for p in sorted(OUT.rglob('*.vtk')):
    r=vtk.vtkPolyDataReader();r.SetFileName(str(p));r.Update();poly=r.GetOutput();assert poly.GetNumberOfPoints()>0
    files.append({'file':str(p.relative_to(OUT)),'points':poly.GetNumberOfPoints(),'lines':poly.GetNumberOfLines(),'polygons':poly.GetNumberOfPolys(),'sha256':e.sha(p)})
summary={'complete':True,'subject':'3001','files':files,'SMA_anatomical_bilateral_fibers':0,'SMA_primary_Hand_Foot_Tongue':[0,0,0],'M1region_Hand_Foot_Tongue':counts['groups']['M1region_control_d05']['counts'],'M1region_sampled_MDF':counts['groups']['M1region_control_d05']['sampled_MDF'],'space':'native T1w/dMRI scanner RAS mm','interpretation':'SMA absence is already present at the bilateral anatomical endpoint filter in this tracked candidate pool, before functional selection; it is not evidence of absent SMA connectivity or absent motor activation.','no_individual_BOLD_analysis':True,'no_model_training':True}
save=lambda p,d:p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');save(OUT/'manifest.json',summary)
readme='''3001：SMA覆盖核查与中央前回Hand/Foot/Tongue候选

一、SMA_coverage
先加载 CC3_all.vtk（灰）和左右 L/R_HO_SMA_anatomical.vtk（绿），检查6000条CC3与HO SMA候选区域的位置关系。
可再加载CC4_all.vtk（蓝灰）补充比较。所有轨迹保持同一原生RAS坐标。
在固定HO>=25%、同侧白质表面距离<=3mm下，CC3没有单端命中SMA，CC4仅44条命中右侧；两束均没有双端同时命中。
因此本例没有可导出的SMA Hand-Hand、Foot-Foot或Tongue-Tongue子束。这是当前追踪候选池和atlas定义的覆盖结果，不能解释为SMA没有胼胝体连接或没有Motor响应。

二、M1region_candidates
三类非空候选：Hand_Hand 639条（红）、Foot_Foot 1162条（橙）、Tongue_Tongue 108条（紫），均来自原6000条CC4。
“M1region”是HO中央前回候选范围，不是精确个体M1组织学真值。
固定规则：HO概率>=25%，外部HCP Motor效应>=0.5，左右两端同类且白质表面距离<=3mm。
Hand采用RH-AVG或LH-AVG区域的并集，Foot采用RF-AVG或LF-AVG并集，Tongue采用T-AVG；多部位命中排除。
所有导出纤维统一左半球→右半球，保留源束和源轨迹ID。若颜色未自动显示，可在Slicer的Models→Display中设置。

三、SMA_external_functional_ROI
这是外部HCP Motor在HO SMA内的皮层ROI表面，不是纤维。主阈值下右侧Hand和Tongue为空，因此没有对应右侧模型。

audit 保留完整阈值/对侧与双侧规则筛查结果，以及几何距离摘要；没有个体BOLD统计，没有训练模型。
Hand/Tongue的跨类最近MDF中位数约7.5–9.2mm，类内最近距离约1.7–1.8mm。当前并不能据此声称这两类高度几何重叠。
本包适合查看候选形态和诊断SMA覆盖，不是融合增益或真实轴突功能的验证结果。
'''
(OUT/'使用说明.txt').write_text(readme,encoding='utf-8');archive=RUN/'3001_SMA_coverage_and_M1_candidates_VTK.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob('*')):
        if p.is_file():z.write(p,str(p.relative_to(OUT.parent)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
save(RUN/'REVIEW_PACKAGE_COMPLETE.json',{'complete':True,'archive_sha256':e.sha(archive),'manifest_sha256':e.sha(OUT/'manifest.json')});print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'VTK_files':len(files),'M1region_counts':summary['M1region_Hand_Foot_Tongue']},indent=2))
