"""Verify the eight final fiber files using Slicer's actual model reader."""
from pathlib import Path
import json,traceback,gzip,struct
import slicer,vtk,numpy as np
from vtk.util.numpy_support import vtk_to_numpy
root=Path(__file__).resolve().parents[1]
folder=root/'3001'
try:
    report=json.loads((folder/'comparison.json').read_text())
    checked=[]
    for record in report['files']:
        p=folder/record['file'];r=vtk.vtkPolyDataReader();r.SetFileName(str(p));r.Update();expected=r.GetOutput()
        if record['fibers']:
            node=slicer.util.loadModel(str(p));actual=node.GetPolyData()
            assert actual.GetNumberOfLines()==record['fibers']
            np.testing.assert_array_equal(vtk_to_numpy(actual.GetPoints().GetData()),vtk_to_numpy(expected.GetPoints().GetData()))
            slicer.mrmlScene.RemoveNode(node)
        else:assert expected.GetNumberOfLines()==0
        checked.append({'file':record['file'],'fibers':record['fibers'],'RAS_geometry_preserved':True})
    assert len(checked)==7
    labelmaps=[]
    for entry in report.get('display_labelmaps',[]):
        node=slicer.util.loadLabelVolume(str(folder/entry['file']))
        matrix=vtk.vtkMatrix4x4();node.GetIJKToRASMatrix(matrix)
        actual=np.array([[matrix.GetElement(i,j) for j in range(4)] for i in range(4)])
        expected=np.asarray(entry['IJK_to_RAS'])
        # Slicer/ITK may reverse storage axes to make the grid right-handed.
        # Verify every voxel in physical RAS space, rather than requiring identical IJK storage.
        transform=np.linalg.inv(actual)@expected
        rounded=np.rint(transform).astype(np.int32)
        np.testing.assert_allclose(transform,rounded,rtol=0,atol=1e-5)
        rotation=rounded[:3,:3]
        assert (np.abs(rotation).sum(0)==1).all() and (np.abs(rotation).sum(1)==1).all()
        np.testing.assert_allclose(actual@rounded,expected,rtol=0,atol=1e-5)
        blob=gzip.decompress((folder/entry['file']).read_bytes())
        endian='<' if struct.unpack('<i',blob[:4])[0]==348 else '>'
        assert struct.unpack(endian+'i',blob[:4])[0]==348
        dim=struct.unpack(endian+'8h',blob[40:56]);shape=tuple(dim[1:4]);assert list(shape)==entry['shape']
        assert struct.unpack(endian+'h',blob[70:72])[0]==4
        offset=int(struct.unpack(endian+'f',blob[108:112])[0])
        original=np.frombuffer(blob,dtype=endian+'i2',offset=offset,count=int(np.prod(shape))).reshape(shape,order='F')
        slope,intercept=struct.unpack(endian+'2f',blob[112:120])
        slope=slope if np.isfinite(slope) and slope!=0 else 1.
        intercept=intercept if np.isfinite(intercept) else 0.
        original=original*slope+intercept
        data=slicer.util.arrayFromVolume(node)
        source_ijk=np.indices(shape,dtype=np.int32).reshape(3,-1)
        target_ijk=rotation@source_ijk+rounded[:3,3:4]
        dims=np.asarray(node.GetImageData().GetDimensions())
        assert ((target_ijk>=0)&(target_ijk<dims[:,None])).all()
        np.testing.assert_array_equal(data[target_ijk[2],target_ijk[1],target_ijk[0]],original.ravel())
        for value,count in entry['voxel_counts'].items():assert int((data==int(value)).sum())==count
        labelmaps.append(entry['file']);slicer.mrmlScene.RemoveNode(node)
    assert len(labelmaps)==2
    (root/'vtk_import_verified.json').write_text(json.dumps({'complete':True,'Slicer_version':slicer.app.applicationVersion,'files':checked,'labelmaps':labelmaps,'all_labelmap_voxel_values_and_physical_RAS_positions_verified':True},indent=2))
    (root/'vtk_verify_error.txt').unlink(missing_ok=True)
    slicer.app.exit(0)
except Exception:
    (root/'vtk_verify_error.txt').write_text(traceback.format_exc());slicer.app.exit(1)
