"""Read every nonempty review VTK through Slicer and check scanner RAS geometry."""
from pathlib import Path
import json,traceback
import slicer,vtk,numpy as np
from vtk.util.numpy_support import vtk_to_numpy
root=Path(__file__).resolve().parents[1]
try:
    folder=root/'3001';manifest=json.loads((folder/'manifest.json').read_text());checked=[]
    for entry in manifest['files']:
        p=folder/entry['file'];reader=vtk.vtkPolyDataReader();reader.SetFileName(str(p));reader.Update();expected=reader.GetOutput();node=slicer.util.loadModel(str(p));actual=node.GetPolyData()
        assert actual.GetNumberOfPoints()==entry['points'] and actual.GetNumberOfLines()==entry['lines'] and actual.GetNumberOfPolys()==entry['polygons']
        np.testing.assert_array_equal(vtk_to_numpy(actual.GetPoints().GetData()),vtk_to_numpy(expected.GetPoints().GetData()))
        checked.append(entry['file']);slicer.mrmlScene.RemoveNode(node)
    assert len(checked)==len(manifest['files'])
    (root/'review_import_verified.json').write_text(json.dumps({'complete':True,'Slicer_version':slicer.app.applicationVersion,'VTK_files':len(checked),'all_RAS_geometry_preserved':True,'files':checked},indent=2));slicer.app.exit(0)
except Exception:
    (root/'review_import_error.txt').write_text(traceback.format_exc());slicer.app.exit(1)
