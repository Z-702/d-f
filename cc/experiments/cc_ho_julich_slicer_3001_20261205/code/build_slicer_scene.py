"""Run with 3D Slicer's --python-script argument to build and verify the scene."""
import json, pathlib, sys, traceback
import slicer, vtk, qt
import numpy as np
from vtk.util.numpy_support import vtk_to_numpy

ROOT=pathlib.Path(__file__).resolve().parents[1]
DATA=ROOT/'slicer'
COLORS=[(.92,.25,.20),(1.,.65,.12),(.22,.46,.96),(.12,.78,.75)]
NAMES=['Precentral_Hand','Precentral_Foot','Postcentral_Hand','Postcentral_Foot']

def main():
    slicer.mrmlScene.Clear(0)
    layout=slicer.app.layoutManager()
    layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutDual3DView)
    sh=slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
    views=[layout.threeDWidget(i).mrmlViewNode() for i in range(2)]
    folders={tag:sh.CreateFolderItem(sh.GetSceneItemID(),tag+' + HCP Motor') for tag in ['HO','Julich']}
    def model(path,name,color,opacity,viewids,folder=None,visible=True):
        node=slicer.util.loadModel(str(path));node.SetName(name)
        reader=vtk.vtkPolyDataReader();reader.SetFileName(str(path));reader.Update()
        expected=vtk_to_numpy(reader.GetOutput().GetPoints().GetData())
        actual=vtk_to_numpy(node.GetPolyData().GetPoints().GetData())
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-6)
        node.SetAttribute('source_relative_path',str(path.relative_to(DATA)))
        display=node.GetDisplayNode();display.SetScalarVisibility(False);display.SetColor(*color);display.SetOpacity(opacity);display.SetVisibility(visible);display.SetBackfaceCulling(False);display.SetLineWidth(2.)
        display.RemoveAllViewNodeIDs()
        for vid in viewids:display.AddViewNodeID(vid)
        if folder:sh.SetItemParent(sh.GetItemByDataNode(node),folder)
        return node
    metadata=json.loads((DATA/'manifest.json').read_text())
    for i,tag in enumerate(['HO','Julich']):
        view=views[i];view.SetViewLabel(tag);view.SetBackgroundColor(.96,.97,.99);view.SetBackgroundColor2(.96,.97,.99);view.SetBoxVisible(False);view.SetAxisLabelsVisible(False)
        ids=[view.GetID()]
        for h in 'LR':model(DATA/'surfaces'/f'{h}_white_cortex.vtk',tag+' '+h+' white cortex',(.70,.72,.76),.07,ids,folders[tag])
        for c,name in enumerate(NAMES):
            label=name if tag=='HO' else name.replace('Precentral','M1').replace('Postcentral','S1')
            f=DATA/tag/'fibers'/(name+'.vtk')
            if f.exists():model(f,tag+' CC '+label+f' ({metadata[tag+"_fiber_counts"][c]})',COLORS[c],1.,ids,folders[tag])
            for h in 'LR':
                f=DATA/tag/'ROI'/(h+'_'+name+'.vtk')
                if f.exists():model(f,tag+' ROI '+h+' '+label,COLORS[c],.70,ids,folders[tag])
        for h in 'LR':
            f=DATA/tag/'ROI'/(h+'_anatomical_conflict.vtk')
            if f.exists():model(f,tag+' '+h+' excluded anatomical conflict',(.65,.25,.8),.7,ids,folders[tag],False)
        f=DATA/tag/'fibers/Unassigned.vtk'
        if f.exists():model(f,tag+' unassigned CC',(.6,.6,.6),.1,ids,folders[tag],False)
    shared=sh.CreateFolderItem(sh.GetSceneItemID(),'Shared reference and atlas disagreement')
    model(DATA/'CC_all_labels.vtk','All 12000 CC4+CC5 with both atlas scalar labels',(.6,.6,.6),.1,[v.GetID() for v in views],shared,False)
    model(DATA/'CC_atlas_disagreement.vtk','Atlas disagreement fibers',(.85,.15,.85),1.,[v.GetID() for v in views],shared,False)
    volume=slicer.util.loadVolume(str(DATA/'T1w_brain.nii.gz'));volume.SetName('3001 native T1w');sh.SetItemParent(sh.GetItemByDataNode(volume),shared)
    text=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLTextNode','READ_ME')
    text.SetText('Subject 3001. Both views show the SAME original CC4+CC5 candidate tracks.\nLeft HO; right FSL Juelich. Anatomical probability >=25; HCP Motor d>=0.5; dominant Hand/Foot contrast.\nRed: precentral/M1 hand; orange: precentral/M1 foot; blue: postcentral/S1 hand; cyan: postcentral/S1 foot.\nBoth endpoints must hit the same class within 3 mm of native white cortex. Ambiguous anatomy excluded.\nIndividual Motor BOLD was NOT used for labeling or signal QC. These are atlas-defined labels, NOT model predictions.\nUnassigned, anatomical conflict and disagreement models are available under Data, hidden initially.\nAll coordinates: native T1w/dMRI scanner RAS mm. Slicer standard dual-3D layout displays the comparison.\nHO counts: '+str(metadata['HO_fiber_counts'])+'; Juelich counts: '+str(metadata['Julich_fiber_counts']))
    slicer.util.mainWindow().resize(1500,900)
    panel=slicer.util.findChild(slicer.util.mainWindow(),'PanelDockWidget')
    if panel:panel.setVisible(False)
    slicer.util.setToolbarsVisible(False)
    slicer.util.mainWindow().show()
    slicer.app.processEvents()
    for i in range(2):
        widget=layout.threeDWidget(i);widget.threeDView().resetFocalPoint()
        camera=slicer.modules.cameras.logic().GetViewActiveCameraNode(views[i]).GetCamera()
        focal=camera.GetFocalPoint();camera.SetPosition(focal[0],focal[1]-460,focal[2]+140);camera.SetViewUp(0,0,1);camera.SetParallelProjection(True);camera.SetParallelScale(110)
        widget.threeDView().renderWindow().GetRenderers().GetFirstRenderer().ResetCameraClippingRange()
        annotation=vtk.vtkCornerAnnotation();annotation.SetLinearFontScaleFactor(2.);annotation.SetNonlinearFontScaleFactor(1.);annotation.SetMaximumFontSize(18);annotation.GetTextProperty().SetColor(.1,.12,.16)
        tag=['HO','Julich'][i];annotation.SetText(2,tag+' + external HCP Motor\nSubject 3001 | same CC4+CC5 tracks');annotation.SetText(0,'Red: Hand (precentral/M1)\nOrange: Foot (precentral/M1)\nBlue: Hand (postcentral/S1)\nCyan: Foot (postcentral/S1)')
        widget.threeDView().renderWindow().GetRenderers().GetFirstRenderer().AddViewProp(annotation)
    slicer.util.forceRenderAllViews()
    def finish():
        try:
            image=slicer.util.mainWindow().grab();assert image.save(str(ROOT/'3001_HO_vs_Julich_preview.png'))
            bundle=ROOT/'3001_CC_HO_vs_Julich.mrb'
            # Standard dual-3D layout works without installing any custom code.
            assert slicer.util.saveScene(str(bundle))
            count=len(slicer.util.getNodesByClass('vtkMRMLModelNode'))
            slicer.mrmlScene.Clear(0)
            assert slicer.util.loadScene(str(bundle))
            models=slicer.util.getNodesByClass('vtkMRMLModelNode')
            assert len(models)==count and all(n.GetPolyData() is not None and n.GetPolyData().GetNumberOfPoints()>0 for n in models)
            for node in models:
                reader=vtk.vtkPolyDataReader();reader.SetFileName(str(DATA/node.GetAttribute('source_relative_path')));reader.Update()
                np.testing.assert_allclose(vtk_to_numpy(node.GetPolyData().GetPoints().GetData()),vtk_to_numpy(reader.GetOutput().GetPoints().GetData()),rtol=0,atol=1e-6)
            report={'complete':True,'model_nodes':count,'reloaded_bundle_verified':True,'scanner_RAS_coordinates_verified_before_and_after_bundle_reload':True,'bundle_bytes':bundle.stat().st_size,'raw_fibers':metadata['raw_fibers'],'HO_counts':metadata['HO_fiber_counts'],'Julich_counts':metadata['Julich_fiber_counts']}
            (ROOT/'slicer_scene_verified.json').write_text(json.dumps(report,indent=2))
            slicer.app.exit(0)
        except Exception:
            (ROOT/'slicer_build_error.txt').write_text(traceback.format_exc());slicer.app.exit(1)
    qt.QTimer.singleShot(2500,finish)

try:main()
except Exception:
    (ROOT/'slicer_build_error.txt').write_text(traceback.format_exc());slicer.app.exit(1)
