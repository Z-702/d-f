"""Verify the eight final fiber files using Slicer's actual model reader."""
from pathlib import Path
import json,traceback
import slicer,vtk,numpy as np
from vtk.util.numpy_support import vtk_to_numpy
root=Path(__file__).resolve().parents[1]
folder=root/'pairing_vtk/3001'
try:
    report=json.loads((folder/'counts.json').read_text())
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
    assert len(checked)==8
    (root/'pairing_vtk/vtk_import_verified.json').write_text(json.dumps({'complete':True,'Slicer_version':slicer.app.applicationVersion,'files':checked},indent=2))
    slicer.app.exit(0)
except Exception:
    (root/'pairing_vtk/vtk_verify_error.txt').write_text(traceback.format_exc());slicer.app.exit(1)
