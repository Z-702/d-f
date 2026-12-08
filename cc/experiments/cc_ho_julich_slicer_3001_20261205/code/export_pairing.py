"""Export HH/FF/HF/FH with explicit cortical hemispheres; reuse finished registration."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import json,zipfile,fcntl
import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates
import xml.etree.ElementTree as ET
import vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
import export_case as e

RUN=e.BASE/'chcp_cc_ho_julich_slicer3001_20261205'
DEST=RUN/'pairing_vtk/3001'
NAMES=['Hand_Hand','Foot_Foot','Hand_Foot','Foot_Hand']
PAIRS=[(0,0),(1,1),(0,1),(1,0)]
COLORS=[(235,64,51),(255,166,31),(56,117,245),(31,199,191)]

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    lock=(DEST.parent/'export.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    marker=json.loads((RUN/'ALL_EXPORT_COMPLETE.json').read_text());assert marker['complete'] and e.sha(RUN/'slicer/manifest.json')==marker['manifest_sha256']
    original=json.loads((RUN/'slicer/manifest.json').read_text());assignment=RUN/'slicer/endpoint_assignment.npz'
    proof=next(x for x in original['files'] if x['path']=='endpoint_assignment.npz');assert e.sha(assignment)==proof['sha256']
    with np.load(assignment) as z:old={k:z[k] for k in z.files}
    tracks=json.loads((e.TRACK/'tracking_complete.json').read_text());curves=[];bundles=[];source=[]
    for bundle in ['CC_4','CC_5']:
        p=e.TRACK/'tracts'/(bundle+'.tck');assert e.sha(p)==tracks['bundles'][bundle]['sha256'];cc=[np.asarray(x,np.float32) for x in nib.streamlines.load(p,lazy_load=True).streamlines];assert len(cc)==6000
        curves+=cc;bundles += [int(bundle[-1])]*len(cc);source+=list(range(len(cc)))
    ends=np.array([[x[0],x[-1]] for x in curves]);np.testing.assert_array_equal(ends,old['endpoint_xyz']);np.testing.assert_array_equal(bundles,old['source_bundle']);np.testing.assert_array_equal(source,old['source_streamline_id'])
    left=old['left_endpoint_index'];rows=np.arange(len(curves));assert set(np.unique(left))<=set([0,1])
    # Orient every exported fiber by anatomical hemisphere, never by stored TCK order.
    curves=[x if left[i]==0 else x[::-1].copy() for i,x in enumerate(curves)]
    distance_ok=(old['left_distance_mm']<=3)&(old['right_distance_mm']<=3)
    opposite=old['HO_class']!=-3
    near=distance_ok&opposite
    masks={};roi_stats={};signatures={}
    for h in 'LR':
        native=e.RAW/'MNINonLinear/Native';mid=nib.load(native/f'3001.{h}.midthickness.native.surf.gii');coords=mid.agg_data('pointset');white=nib.load(e.RAW/f'T1w/Native/3001.{h}.white.native.surf.gii');points,faces=white.agg_data('pointset'),white.agg_data('triangle');weights=e.area(points,faces)
        cortex=np.zeros(len(points),bool);cortex[nib.freesurfer.read_label(str(e.RAW/f'T1w/3001/label/{h.lower()}h.cortex.label'))]=True
        f=RUN/'registrations'/h/'motor.native.gii';v=RUN/'registrations'/h/'motor.valid.gii';motor=np.column_stack(nib.load(f).agg_data());valid=nib.load(v).agg_data()>0
        signatures[str(f)]=e.sha(f);signatures[str(v)]=e.sha(v)
        common=cortex&valid&((coords[:,0]<0) if h=='L' else (coords[:,0]>0))
        for tag,xml,path in [('HO','HarvardOxford-Cortical.xml','HarvardOxford/HarvardOxford-cort-prob-2mm.nii.gz'),('Julich','Juelich.xml','Juelich/Juelich-prob-2mm.nii.gz')]:
            atlas=e.FSL/path;im=nib.load(atlas);ix={x.text.strip():int(x.attrib['index']) for x in ET.parse(e.FSL/xml).findall('.//label')}
            if tag=='HO':names=['Precentral Gyrus','Postcentral Gyrus']
            else:names=[s for s in ix if s.endswith(' '+h) and (('Primary motor cortex' in s and any(k in s for k in ['BA4a','BA4p'])) or ('Primary somatosensory cortex' in s and any(k in s for k in ['BA1 ','BA2 ','BA3a ','BA3b '])))]
            assert len(names)==(2 if tag=='HO' else 6)
            xyz=nib.affines.apply_affine(np.linalg.inv(im.affine),coords).T
            # Union of anatomical member parcels: no M1/S1 or pre/post conflict exclusion here.
            probability=np.maximum.reduce([np.asarray(im.dataobj[...,ix[s]],np.float32) for s in names]);sm=common&(map_coordinates(probability,xyz,order=1,mode='constant')>=25)
            hand=sm&(motor[:,0]>=.5);foot=sm&(motor[:,1]>=.5);ambiguous=hand&foot
            code=np.full(len(points),-1,np.int16);code[hand&~foot]=0;code[foot&~hand]=1;code[ambiguous]=-2
            masks[tag,h]=code;roi_stats[tag+'_'+h]={'anatomical_union':names,'hand_vertices':int((code==0).sum()),'foot_vertices':int((code==1).sum()),'ambiguous_vertices':int(ambiguous.sum()),'hand_area_mm2':float(weights[code==0].sum()),'foot_area_mm2':float(weights[code==1].sum()),'ambiguous_area_mm2':float(weights[ambiguous].sum())}
            signatures[str(atlas)]=e.sha(atlas)
    fields={'source_bundle':np.array(bundles),'source_streamline_id':np.array(source),'left_original_endpoint_index':left}
    qa={};codes={}
    for tag in ['HO','Julich']:
        l=masks[tag,'L'][old['left_vertex']];r=masks[tag,'R'][old['right_vertex']]
        code=np.full(len(curves),-1,np.int32);code[~opposite]=-4;code[opposite&~distance_ok]=-3;ambig=near&((l==-2)|(r==-2));code[ambig]=-2
        for c,(a,b) in enumerate(PAIRS):code[near&(l==a)&(r==b)]=c
        codes[tag]=code;fields[tag+'_pair_class']=code;fields[tag+'_left_body']=l;fields[tag+'_right_body']=r
        qa[tag]={'counts':[int((code==c).sum()) for c in range(4)],'ambiguous_fibers':int((code==-2).sum()),'other_unassigned_fibers':int((code==-1).sum()),'endpoint_distance_failed':int((code==-3).sum()),'hemisphere_assignment_failed':int((code==-4).sum())}
        assert sum(qa[tag]['counts'])+sum(v for k,v in qa[tag].items() if k!='counts')==12000
    files=[]
    for tag in ['HO','Julich']:
        folder=DEST/tag;folder.mkdir(exist_ok=True)
        for c,name in enumerate(NAMES):
            selected=rows[codes[tag]==c];path=folder/(name+'.vtk')
            if len(selected):
                e.lines(path,curves,selected,fields)
                reader=vtk.vtkPolyDataReader();reader.SetFileName(str(path));reader.Update();poly=vtk.vtkPolyData();poly.DeepCopy(reader.GetOutput())
                expected=vtk_to_numpy(poly.GetPoints().GetData()).copy();rgb=numpy_to_vtk(np.tile(np.array(COLORS[c],np.uint8),(poly.GetNumberOfPoints(),1)),deep=True);rgb.SetName('RGB');poly.GetPointData().SetScalars(rgb)
            else:
                poly=vtk.vtkPolyData();poly.SetPoints(vtk.vtkPoints());poly.SetLines(vtk.vtkCellArray());expected=np.zeros((0,3),np.float32)
            e.write_poly(path,poly);reader=vtk.vtkPolyDataReader();reader.SetFileName(str(path));reader.Update();back=reader.GetOutput();assert back.GetNumberOfLines()==len(selected)
            if len(selected):
                np.testing.assert_array_equal(vtk_to_numpy(back.GetPoints().GetData()),expected)
                np.testing.assert_array_equal(vtk_to_numpy(back.GetCellData().GetArray(tag+'_pair_class')),np.full(len(selected),c))
                # All output line ends must be left-to-right as recorded by the verified endpoint mapping.
                for i,row in enumerate(selected):
                    cell=back.GetCell(i);np.testing.assert_allclose(back.GetPoint(cell.GetPointId(0)),ends[row,left[row]],atol=1e-6,rtol=0);np.testing.assert_allclose(back.GetPoint(cell.GetPointId(cell.GetNumberOfPoints()-1)),ends[row,1-left[row]],atol=1e-6,rtol=0)
            files.append({'atlas':tag,'category':name,'fibers':len(selected),'file':str(path.relative_to(DEST)),'sha256':e.sha(path),'empty':len(selected)==0})
    np.savez_compressed(RUN/'pairing_vtk/endpoint_assignment.npz',**fields)
    report={'complete':True,'subject':'3001','classes':NAMES,'pair_order':'left cortical hemisphere, right cortical hemisphere; not left/right body movement','raw_candidates':12000,'thresholds':{'anatomical_probability':25,'external_HCP_motor_d':.5,'maximum_white_surface_distance_mm':3},'overlap_policy':'Anatomical Precentral/Postcentral or M1/S1 parcels are unioned. Any vertex meeting BOTH Hand and Foot effect thresholds is ambiguous and excluded from four classes. No winner-take-all precedence.','HO':qa['HO']['counts'],'Julich':qa['Julich']['counts'],'quality_counts':qa,'ROI':roi_stats,'files':files,'space':'native T1w/dMRI scanner RAS mm','source_signatures':signatures,'source_HCP_sha256':original['source_hcp_sha256'],'original_endpoint_assignment_sha256':e.sha(assignment),'individual_BOLD_used':False,'limitations':'Atlas-defined tractography candidates, not verified axonal connectivity or model predictions. No individual BOLD statistics or formal BOLD signal QC in this export.'}
    (DEST/'counts.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    text='''3001：CC 左半球端点—右半球端点四配对

HO 与 Julich 文件夹各有四个独立VTK：
Hand_Hand：左侧手区—右侧手区（红）
Foot_Foot：左侧足区—右侧足区（橙）
Hand_Foot：左侧手区—右侧足区（蓝）
Foot_Hand：左侧足区—右侧手区（青）

这里的“左/右”是大脑半球，不是运动的左手/右手。所有导出纤维均统一由左半球端点走向右半球端点，保留原始轨迹ID。
与上次不同：合并中央前/后回（HO）或M1/S1（FSL Jülich），只区分Hand与Foot，不再要求两端属于同一解剖区。
解剖概率>=25%，外部HCP Motor d>=0.5。左半球RH-AVG/RF-AVG，右半球LH-AVG/LF-AVG。
同时命中Hand和Foot阈值的顶点标为ambiguous，不优先分配Hand，也不按较大效应量强制分类。
保持同一批12000条CC4+CC5候选轨迹、同一套已完成的MSMSulc配准和最近原生白质表面顶点<=3mm的端点映射。
未命中四类的轨迹为Other/Unassigned，不是Non-CC。
坐标：原生T1w/dMRI scanner RAS毫米。可将两文件夹中的VTK分别拖入Slicer。

这是固定外部atlas规则下的标签可视化，没有训练模型，也没有用3001个体BOLD定义类别。
Hand-Foot与Foot-Hand为异身体部位追踪候选，不能仅凭本可视化确认真实轴突连接。
counts.json 给出每类数量、冲突/未命中数量和源指纹。
'''
    (DEST/'使用说明.txt').write_text(text,encoding='utf-8')
    archive=DEST.parent/'3001_HH_FF_HF_FH_HO_vs_Julich_VTK.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(DEST.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(DEST.parent)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and sum(n.endswith('.vtk') for n in z.namelist())==8
    e.save(DEST.parent/'ALL_PAIRING_EXPORT_COMPLETE.json',{'complete':True,'archive_sha256':e.sha(archive),'counts_sha256':e.sha(DEST/'counts.json')})
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'quality_counts':qa},indent=2),flush=True)

if __name__=='__main__':main()
