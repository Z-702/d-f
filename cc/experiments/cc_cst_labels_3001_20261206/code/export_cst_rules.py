"""Replay the exact CST motor-label classifier on subject 3001 whole-CC tracks."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import importlib.util,json,sys,fcntl,zipfile
import numpy as np,nibabel as nib,vtk
from vtk.util.numpy_support import vtk_to_numpy,numpy_to_vtk
BASE=Path('/data01/zixi/ISBI/result')
CST=BASE/'chcp144_msmt_wm3mm_20261103'
OLD=BASE/'chcp_cc_ho_julich_slicer3001_20261205'
CC=BASE/'chcp_cc_fourclass_probe_20261122/subjects/3001'
RUN=BASE/'chcp_cc_cst_labels3001_20261206'
sys.path.insert(0,str(OLD/'code'));import export_case as e

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    RUN.mkdir(parents=True,exist_ok=True);lock=(RUN/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (RUN/'ALL_CC_CST_LABELS_COMPLETE.json').exists():return
    out=RUN/'vtk/3001';out.mkdir(parents=True,exist_ok=True)
    mapper_file=CST/'code/legacy_endpoint_mapper.py';base_file=CST/'code/chcp130_preprocess_v3.py';mapper=module('cst_mapper',mapper_file);base=module('cst_reference',base_file)
    assert base.NAMES==['face','hand','leg','trunk'] and mapper.LABEL_IDS==dict(zip(base.NAMES,range(4)))
    # Identical to the production CST assign_labels() update.
    mapper.LABEL_VALUES.update({k:base.NAMES[v] for k,v in base.MOTOR.items()})
    volume=CST/'labels/3001/motor_wm_3mm_in_diffusion.nii.gz';marker=json.loads((volume.parent/'roi_complete.json').read_text());assert marker['mapping']=='verified_common_scanner_RAS' and e.sha(volume)==marker['output_sha256']
    image=nib.load(volume);data=np.asarray(image.dataobj,np.int32)
    cst_tck=CST/'tracts/3001/tractseg/tracking_cst_200k/CST_bilateral.tck';starts,ends=mapper.read_tck_endpoints(cst_tck);assert len(starts)==200000
    replay=mapper.classify_streamlines(starts,ends,image,data);old=np.load(volume.parent/'CST_bilateral_labels_all.npy');assert np.array_equal(replay['labels'],old),'CST replay label mismatch'
    expected=np.load(volume.parent/'CST_bilateral_endpoint_roi_values.npy');np.testing.assert_array_equal(np.c_[replay['start_values'],replay['end_values']],expected)
    print('CST_REPLAY',len(old),'all labels and endpoint voxel values match',flush=True)
    path=CC/'tracts/CC.tck';proof=json.loads((CC/'tracking_complete.json').read_text())['bundles']['CC'];assert e.sha(path)==proof['sha256']
    curves=[np.asarray(x,np.float32) for x in nib.streamlines.load(path,lazy_load=True).streamlines];assert len(curves)==proof['count']==6000
    endpoints=np.asarray([[x[0],x[-1]] for x in curves]);result=mapper.classify_streamlines(endpoints[:,0],endpoints[:,1],image,data);labels=result['labels'];rows=np.arange(len(curves));assert result['start_inside'].all() and result['end_inside'].all()
    # Independent label-set reconstruction verifies the semantics on the CC case.
    endpoint_classes=np.full((len(rows),2),-1,np.int32)
    for value,name in mapper.LABEL_VALUES.items():
        endpoint_classes[:,0][result['start_values']==value]=mapper.LABEL_IDS[name];endpoint_classes[:,1][result['end_values']==value]=mapper.LABEL_IDS[name]
    independent=np.full(len(rows),-1,np.int32)
    for i,pair in enumerate(endpoint_classes):
        unique=set(pair[pair>=0].tolist())
        if len(unique)==1:independent[i]=next(iter(unique))
        elif len(unique)>1:independent[i]=-2
    np.testing.assert_array_equal(independent,labels)
    fields={'source_streamline_id':rows,'CST_motor_class':labels,'start_roi_value':result['start_values'],'end_roi_value':result['end_values'],'matching_motor_endpoints':(endpoint_classes>=0).sum(1)}
    ctab=CST/'atlas/aparc.motor_cortex.ctab';colors={}
    for line in ctab.read_text().splitlines():
        a=line.split()
        if len(a)>=6 and a[0].isdigit():colors[int(a[0])]=[int(x) for x in a[2:5]]
    region_numbers={'face':35,'hand':34,'leg':37,'trunk':36};files=[];counts={};support={}
    for name in ['face','hand','trunk','leg']:
        c=mapper.LABEL_IDS[name];select=rows[labels==c];p=out/(name.capitalize()+'.vtk');counts[name]=len(select);support[name]={'both_endpoints_same_class':int(((labels==c)&(endpoint_classes[:,0]==c)&(endpoint_classes[:,1]==c)).sum()),'one_motor_endpoint_only':int(((labels==c)&((endpoint_classes>=0).sum(1)==1)).sum())};assert sum(support[name].values())==len(select)
        if len(select):
            e.lines(p,curves,select,fields);reader=vtk.vtkPolyDataReader();reader.SetFileName(str(p));reader.Update();poly=vtk.vtkPolyData();poly.DeepCopy(reader.GetOutput());expected_points=vtk_to_numpy(poly.GetPoints().GetData()).copy();rgb=numpy_to_vtk(np.tile(np.asarray(colors[region_numbers[name]],np.uint8),(poly.GetNumberOfPoints(),1)),deep=True);rgb.SetName('RGB');poly.GetPointData().SetScalars(rgb)
        else:poly=vtk.vtkPolyData();poly.SetPoints(vtk.vtkPoints());poly.SetLines(vtk.vtkCellArray())
        e.write_poly(p,poly);reader=vtk.vtkPolyDataReader();reader.SetFileName(str(p));reader.Update();actual=reader.GetOutput();assert actual.GetNumberOfLines()==len(select)
        if len(select):
            np.testing.assert_array_equal(vtk_to_numpy(actual.GetPoints().GetData()),expected_points);assert (vtk_to_numpy(actual.GetCellData().GetArray('CST_motor_class'))==c).all()
        files.append({'file':p.name,'category':name,'class_id':c,'fibers':len(select),'points':actual.GetNumberOfPoints(),'sha256':e.sha(p),'empty':len(select)==0})
    report={'complete':True,'subject':'3001','candidate':'Whole CC; existing TractSeg 6000 original candidates, no CC3/4/5 preselection','raw_tracks':6000,'counts':counts,'support':support,'ambiguous':int((labels==-2).sum()),'unassigned':int((labels==-1).sum()),'space':'native T1w/dMRI scanner RAS mm','class_ids':mapper.LABEL_IDS,'rule':'Exact original CST classify_streamlines: round endpoint voxel coordinates with numpy.rint, sample existing motor WM3mm label volume; exactly one distinct valid motor class across both ends => that class; two different valid classes => ambiguous; neither end valid => unassigned. One-end-only matches are retained, exactly as CST.','CST_replay':{'tracks':200000,'label_differences':0,'endpoint_voxel_value_differences':0},'files':files,'source_sha256':{str(p):e.sha(p) for p in [volume,mapper_file,base_file,CST/'code/chcp144_msmt_pipeline.py',CC/'tracking_complete.json',path,ctab]},'used_HO':False,'used_HCP_functional_maps':False,'used_individual_BOLD':False,'new_tracking':False,'model_training':False}
    assert sum(counts.values())+report['ambiguous']+report['unassigned']==6000
    save(out/'counts.json',report);np.savez_compressed(RUN/'endpoint_assignments.npz',endpoint_xyz=endpoints,endpoint_classes=endpoint_classes,**fields)
    text='''3001：完全复用原CST规则的CC四分类

Face.vtk：修改版DK precentral_face
Hand.vtk：修改版DK precentral_hand
Trunk.vtk：修改版DK precentral_trunk
Leg.vtk：修改版DK paracentral_leg
颜色同原CST motor atlas色表，可将四个文件分别拖入Slicer。

使用已有整束CC的6000条原始候选，不是CC3/4/5拼接池。
标签体积直接复用原CST已验证的FreeSurfer cortex+WM3mm体积，没有重新生成atlas、没有形态膨胀，也没有HO/HCP功能图筛选。
分类程序与CST完全相同：两端命中的有效运动类别合并后只有一种，则归入该类；两种不同类别为ambiguous；均未命中为unassigned。
因此只命中一个运动区端点的纤维也会保留。这与之前“左右两端必须同类”的CC实验定义不同。
counts.json 单独报告每类双端同类及仅一端命中的数量。

原CST的200000条标签及端点体素值已重放，均与保存结果完全一致。
坐标为原生T1w/dMRI scanner RAS毫米，保留原始轨迹方向与源ID；这是一份atlas标签可视化，不是模型预测。
没有读取个体BOLD、没有新追踪、没有训练模型，使用0GPU。
'''
    (out/'使用说明.txt').write_text(text,encoding='utf-8');archive=RUN/'3001_CC_CST_Face_Hand_Trunk_Leg_VTK.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():z.write(p,'3001/'+p.name)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and sum(n.endswith('.vtk') for n in z.namelist())==4
    save(RUN/'ALL_CC_CST_LABELS_COMPLETE.json',{'complete':True,'archive_sha256':e.sha(archive),'counts_sha256':e.sha(out/'counts.json')});print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'counts':counts,'support':support,'ambiguous':report['ambiguous'],'unassigned':report['unassigned']},indent=2),flush=True)
if __name__=='__main__':main()
