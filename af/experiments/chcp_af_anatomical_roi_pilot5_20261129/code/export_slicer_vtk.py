"""Export original AF polylines and the individual ROI surfaces as legacy VTK."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

from track_right import digest, read, save
from map_rois import RAW, TRACKS

ATLASES = {
    "DK": "DK",
    "Julich_BA44_45_DK_pSTG": "Julich_BA44_45_plus_DK_pSTG",
    "Brainnetome_core": "BN",
    "Brainnetome_extended": "BN_pMTG_extension",
    "Brainnetome_WM3mm": "BN_wm3mm",
}
CLASSES = ("neither_target", "Broca_only", "posterior_only", "Broca_to_posterior")
ROI_NAMES = {
    "dk_broca": "DK_Broca",
    "dk_pstg": "DK_pSTG",
    "julich_broca": "Julich_BA44_45",
    "bn_broca": "Brainnetome_Broca",
    "bn_pstg": "Brainnetome_A22c",
    "bn_extend": "Brainnetome_pMTG_extension",
}


def write_vtk(path, title, points, kind, cells, count, scalars):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(f"# vtk DataFile Version 3.0\n{title}. SPACE=RAS\nBINARY\nDATASET POLYDATA\n".encode("ascii"))
        f.write(f"POINTS {len(points)} float\n".encode("ascii"))
        np.asarray(points,dtype=">f4").tofile(f)
        f.write(f"\n{kind} {count} {cells.size}\n".encode("ascii"))
        np.asarray(cells,dtype=">i4").tofile(f)
        if scalars:
            f.write(f"\nCELL_DATA {count}\n".encode("ascii"))
            for name, values in scalars.items():
                assert len(values)==count
                f.write(f"SCALARS {name} int 1\nLOOKUP_TABLE default\n".encode("ascii"))
                np.asarray(values,dtype=">i4").tofile(f)
                f.write(b"\n")
        else:
            f.write(b"\n")
    verify_vtk(tmp, points, kind, cells, count, scalars)
    tmp.replace(path)
    return dict(file=str(path.name),kind=kind,cells=count,points=len(points),sha256=digest(path))


def verify_vtk(path, points, kind, cells, count, scalars):
    with path.open("rb") as f:
        assert f.readline().startswith(b"# vtk DataFile Version")
        assert b"SPACE=RAS" in f.readline()
        assert f.readline()==b"BINARY\n" and f.readline()==b"DATASET POLYDATA\n"
        assert f.readline().decode().split()==["POINTS",str(len(points)),"float"]
        actual = np.fromfile(f,dtype=">f4",count=points.size)
        np.testing.assert_array_equal(actual.reshape(points.shape),points)
        assert f.readline()==b"\n"
        assert f.readline().decode().split()==[kind,str(count),str(cells.size)]
        actual = np.fromfile(f,dtype=">i4",count=cells.size)
        np.testing.assert_array_equal(actual,cells.ravel())
        assert f.readline()==b"\n"
        if scalars:
            assert f.readline().decode().split()==["CELL_DATA",str(count)]
            for name,values in scalars.items():
                assert f.readline().decode().split()==["SCALARS",name,"int","1"]
                assert f.readline()==b"LOOKUP_TABLE default\n"
                np.testing.assert_array_equal(np.fromfile(f,dtype=">i4",count=count),values)
                assert f.readline()==b"\n"
        assert f.read()==b""


def write_lines(path, title, lines, row_ids, fields):
    subset = [lines[i] for i in row_ids]
    lengths = np.array([len(line) for line in subset], dtype=np.int32)
    assert np.all(lengths>=2)
    starts = np.r_[0,np.cumsum(lengths+1)[:-1]]
    data = np.concatenate(subset)
    cells = np.empty(len(data)+len(lengths),dtype=np.int32)
    spans = np.zeros(len(cells),bool)
    spans[starts] = True
    cells[spans] = lengths
    cells[~spans] = np.arange(len(data),dtype=np.int32)
    return write_vtk(path,title,data,"LINES",cells,len(lengths),
                     dict(source_streamline_id=row_ids,**fields))


def write_mesh(path, title, points, tri):
    use, inverse = np.unique(tri,return_inverse=True)
    cells = np.column_stack((np.full(len(tri),3,dtype=np.int32),inverse.reshape(-1,3)))
    return write_vtk(path,title,points[use],"POLYGONS",cells,len(tri),{})


def export_case(task):
    run, out, r, source = task
    sid, side = r["subject"],r["hemisphere"]
    work = out/sid/side
    tracked = Path(source)
    assert digest(tracked)==r["track_sha256"]
    source_dir = run/"subjects"/sid/side
    e, s = source_dir/"endpoint_assignments.npz",source_dir/"native_rois.npz"
    assert digest(e)==r["endpoint_sha256"] and digest(s)==r["roi_sha256"]
    seq = nib.streamlines.load(str(tracked),lazy_load=True)
    lines = [np.ascontiguousarray(line,dtype=np.float32) for line in seq.streamlines]
    assert len(lines)==r["tracked"]
    ends = np.asarray([[line[0],line[-1]] for line in lines])
    files = []
    def register(path,result):
        files.append(dict(result,path=str(path.relative_to(out))))
    title = f"CHCP {sid} AF {side}, native T1w/dMRI scanner RAS mm"
    with np.load(e,allow_pickle=False) as z:
        rows = z["source_streamline"]
        np.testing.assert_array_equal(rows,np.arange(len(lines)))
        np.testing.assert_array_equal(ends,z["endpoint_xyz"])
        labels = {atlas:z[key] for atlas,key in ATLASES.items()}
        dest = work/"AF_all_with_atlas_labels.vtk"
        register(dest,write_lines(dest,title,lines,rows,labels))
        empty = []
        for atlas, codes in labels.items():
            expected = r["thresholds"]["3"]["counts"][ATLASES[atlas]]
            for code, name in enumerate(CLASSES):
                selected = rows[codes==code]
                assert len(selected)==expected[code]
                if not len(selected):
                    empty.append([atlas,name])
                    continue
                dest = work/atlas/f"{name}.vtk"
                register(dest,write_lines(dest,title,lines,selected,dict(connection_class=codes[selected])))
    surface_file = RAW/sid/"T1w/Native"/f"{sid}.{side}.white.native.surf.gii"
    surface = nib.load(surface_file)
    points, faces = surface.agg_data("pointset"),surface.agg_data("triangle")
    with np.load(s,allow_pickle=False) as z:
        np.testing.assert_array_equal(points,z["vertices"])
        for key, name in {"cortex":"White_cortex",**ROI_NAMES}.items():
            keep = z[key][faces].all(axis=1)
            assert keep.any(),(sid,side,key)
            dest = work/"ROI_surfaces"/f"{name}.vtk"
            register(dest,write_mesh(dest,f"CHCP {sid} {side} {name}",points,faces[keep]))
    print(sid,side,len(files),"verified VTK",flush=True)
    return dict(subject=sid,hemisphere=side,track_count=len(lines),files=files,empty_classes=empty)


def main(run):
    report = run/"summary.json"
    completion = read(run/"ALL_PILOT_COMPLETE.json")
    assert completion["complete"] and digest(report)==completion["summary_sha256"]
    summary = read(report)
    right = read(run/"RIGHT_TRACKS_COMPLETE.json")
    assert right["complete"]
    left_paths = {r["subject"]:r["track"] for r in read(TRACKS)["items"]}
    right_paths = {r["subject"]:r["track"] for r in right["subjects"]}
    out = run/"slicer_vtk"
    out.mkdir(exist_ok=False)
    args = [(run,out,r,(left_paths if r["hemisphere"]=="L" else right_paths)[r["subject"]])
            for r in summary["records"]]
    with ProcessPoolExecutor(max_workers=2) as worker:
        cases = list(worker.map(export_case,args))
    assert len(cases)==10 and sum(c["track_count"] for c in cases)==60000
    save(out/"manifest.json",dict(complete=True,space="native T1w/dMRI scanner RAS mm",
         input_sha256=digest(report),classes={str(i):x for i,x in enumerate(CLASSES)},
         exclusion_codes={"-1":"surface distance failure","-2":"mapped outside frontal-temporal compartments"},
         atlas_names=ATLASES,cases=cases))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
