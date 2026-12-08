"""Package exactly four independent fiber VTKs per atlas for subject 3001."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
RUN=Path('/data01/zixi/ISBI/result/chcp_cc_ho_julich_slicer3001_20261205')
SRC=RUN/'slicer';DEST=RUN/'vtk_only/3001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
marker=json.loads((RUN/'ALL_EXPORT_COMPLETE.json').read_text())
assert marker['complete'] and sha(SRC/'manifest.json')==marker['manifest_sha256']
manifest=json.loads((SRC/'manifest.json').read_text())
names=['Precentral_Hand','Precentral_Foot','Postcentral_Hand','Postcentral_Foot']
outputs=['Motor_Hand','Motor_Foot','SensoryRegion_Hand','SensoryRegion_Foot']
colors=[(235,64,51),(255,166,31),(56,117,245),(31,199,191)]
records=[]
for tag in ['HO','Julich']:
    folder=DEST/tag;folder.mkdir(parents=True,exist_ok=True)
    for c,name in enumerate(names):
        p=SRC/tag/'fibers'/(name+'.vtk');poly=vtk.vtkPolyData()
        count=manifest[tag+'_fiber_counts'][c]
        if count:
            assert p.is_file()
            reader=vtk.vtkPolyDataReader();reader.SetFileName(str(p));reader.Update();poly.DeepCopy(reader.GetOutput())
            assert poly.GetNumberOfLines()==count and poly.GetNumberOfCells()==count
            label=vtk_to_numpy(poly.GetCellData().GetArray(tag+'_class'));assert (label==c).all()
            expected=vtk_to_numpy(poly.GetPoints().GetData()).copy()
            rgb=numpy_to_vtk(np.tile(np.array(colors[c],np.uint8),(poly.GetNumberOfPoints(),1)),deep=True);rgb.SetName('RGB');poly.GetPointData().SetScalars(rgb)
        else:
            points=vtk.vtkPoints();poly.SetPoints(points);poly.SetLines(vtk.vtkCellArray());expected=np.zeros((0,3),np.float32)
        out=folder/(outputs[c]+'.vtk');w=vtk.vtkPolyDataWriter();w.SetHeader('CHCP 3001 CC atlas-defined class. SPACE=RAS');w.SetFileTypeToBinary();w.SetFileName(str(out));w.SetInputData(poly);assert w.Write()==1
        r=vtk.vtkPolyDataReader();r.SetFileName(str(out));r.Update();back=r.GetOutput();assert back.GetNumberOfLines()==count
        if count:np.testing.assert_array_equal(vtk_to_numpy(back.GetPoints().GetData()),expected)
        records.append(dict(atlas=tag,category=outputs[c],fibers=count,file=str(out.relative_to(DEST)),sha256=sha(out),empty=count==0))
report=dict(complete=True,subject='3001',space='native T1w/dMRI scanner RAS mm',original_candidate_tracks=12000,HO=manifest['HO_fiber_counts'],Julich=manifest['Julich_fiber_counts'],files=records,thresholds=manifest['thresholds'],rules=manifest['rules'],source_manifest_sha256=sha(SRC/'manifest.json'),source_hcp_sha256=manifest['source_hcp_sha256'])
(DEST/'counts.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
readme='''3001：HO 与 FSL Jülich 的 CC 纤维分类对照

HO、Julich 文件夹各有四个独立 VTK，可分别拖入 Slicer（Models）比较。
Motor_Hand：红；Motor_Foot：橙；SensoryRegion_Hand：蓝；SensoryRegion_Foot：青。
每个文件内包含统一 RGB 颜色；若 Slicer 未自动显示，请在 Models→Display 设置颜色。

两组来自同一批原始 CC4+CC5，共12000条候选轨迹，没有重新追踪。
HO 使用中央前回/中央后回；FSL Jülich 使用 BA4a/4p 与 BA1/2/3a/3b。
两者均解剖概率>=25%，外部 HCP Motor d>=0.5 且高于竞争 Hand/Foot 对比。
解剖冲突位置排除；纤维左右端点均须距同侧白质表面<=3mm，并命中相同类别。
坐标均为原生 T1w/dMRI scanner RAS 毫米。

这是外部atlas规则定义的标签，不是模型预测；未用个体Motor BOLD定义类别，也未执行正式训练的BOLD信号质控。
HO 的 Motor/SensoryRegion 指中央前回/中央后回候选范围，不是个体精确M1/S1真值。
counts.json 包含各类纤维数量、阈值和校验指纹。如某类为空，VTK保留为空文件并在counts.json标明。
'''
(DEST/'使用说明.txt').write_text(readme,encoding='utf-8')
archive=DEST.parent/'3001_HO_vs_Julich_VTK.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(DEST.rglob('*')):
        if p.is_file():z.write(p,str(p.relative_to(DEST.parent)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None and sum(x.endswith('.vtk') for x in z.namelist())==8
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'HO':report['HO'],'Julich':report['Julich'],'vtk_files':8},indent=2))
