"""Export one held-out HO–LanA AF subject and both native ROI surfaces for Slicer."""

import argparse
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")

import nibabel as nib
import numpy as np

ROOT = Path("/data01/zixi/ISBI/result")
DK = ROOT / "chcp_af_dk200_bold4_20261129"
PILOT = ROOT / "chcp_af_anatomical_roi_pilot5_20261129"
sys.path.insert(0, str(PILOT / "code"))
from export_slicer_vtk import digest, read, save, write_lines, write_mesh
from map_rois import RAW

CLASSES = ("Neither", "Broca_only", "Wernicke_pSTG_only", "Broca_and_Wernicke_pSTG")


def export(run, sid, out):
    configuration = read(run / "protocol.json")
    labels_marker = read(run / "HO_INPUTS_200_COMPLETE.json")
    complete = read(run / "ALL_5_FOLDS_COMPLETE.json")
    assert complete["complete"] and labels_marker["complete"]
    assert labels_marker["binding"] == complete["binding"] == digest(run / "protocol.json")
    assert complete["summary_sha256"] == digest(run / "comparison_summary.json")
    assert configuration["lana_broca_threshold"] == configuration["lana_pstg_threshold"] == .20
    fold = next(f["fold"] for f in configuration["folds"] if sid in f["test"])
    subject_index = configuration["subjects"].index(sid)
    label_file = run / "labels" / f"{sid}.npz"
    label_record = labels_marker["subjects"][sid]
    assert digest(label_file) == label_record["sha256"]
    with np.load(label_file, allow_pickle=False) as z:
        rows, y, broca, pstg = (z[k] for k in ("rows", "labels", "broca_native", "pstg_native"))

    anatomy = DK / "anatomy" / sid / "L"
    record = read(anatomy / "complete.json")
    track = Path(record["track"])
    assert digest(track) == record["track_sha256"] and digest(anatomy / "labels.npz") == record["sha256"]
    source = nib.streamlines.load(str(track), lazy_load=True)
    lines = [np.ascontiguousarray(x, dtype=np.float32) for x in source.streamlines]
    assert len(lines) == record["tracked"]

    t1 = RAW / sid / "T1w"
    surface_path = t1 / "Native" / f"{sid}.L.white.native.surf.gii"
    assert digest(surface_path) == record["anatomical_source_sha256"][str(surface_path)]
    surface = nib.load(surface_path)
    points, faces = surface.agg_data("pointset"), surface.agg_data("triangle")
    with np.load(anatomy / "labels.npz", allow_pickle=False) as z:
        assert np.array_equal(rows, z["source_streamline"][rows])
        ends = np.asarray([[lines[i][0], lines[i][-1]] for i in rows])
        assert np.array_equal(ends, z["endpoint_xyz"][rows])
        roles = z["frontal_side"][rows]
        vertex = z["vertex"][rows]
        assert len(points) == len(broca) == len(pstg) and np.isin(roles, [0, 1]).all()
        assert (z["endpoint_distance_mm"][rows] <= 3).all()
        distance = np.linalg.norm(ends - points[vertex], axis=2)
        np.testing.assert_allclose(distance, z["endpoint_distance_mm"][rows], atol=1e-4, rtol=0)
        ordered = np.take_along_axis(vertex, np.column_stack((roles, 1-roles)), axis=1)
        assert np.array_equal(y, broca[ordered[:, 0]].astype(np.int8) + 2*pstg[ordered[:, 1]])
    prediction = run / f"fold_{fold}/held_out.npz"
    assert digest(prediction) == read(prediction.parent / "metrics.json")["prediction_sha256"]
    with np.load(prediction, allow_pickle=False) as z:
        mask = z["subject"] == subject_index
        assert np.array_equal(z["rows"][mask], rows) and np.array_equal(z["labels"][mask], y)
        dmri = z["dmri"][mask].argmax(1)
        gate = z["real_gate"][mask].argmax(1)
    fields = dict(AtlasClass=y, DMRIClass=dmri, RealGateClass=gate, GateCorrect=(gate == y).astype(int),
                  GateChanged=(gate != dmri).astype(int))
    out.mkdir(parents=True, exist_ok=True)
    title = f"CHCP {sid} left AF HO-LanA native scanner"
    artifacts = [write_lines(out/"AF_all_with_labels_and_predictions.vtk", title, lines, rows, fields)]
    counts = np.bincount(y, minlength=4).tolist()
    assert counts == label_record["counts"] and all(counts)
    for code, name in enumerate(CLASSES):
        keep = y == code
        artifacts.append(write_lines(out/f"AF_{name}.vtk", title, lines, rows[keep],
                                     {k:v[keep] for k,v in fields.items()}))
    for name, mask in (("Broca", broca), ("Wernicke_pSTG", pstg)):
        patch = faces[mask[faces].all(1)]
        assert len(patch)
        artifacts.append(write_mesh(out/f"ROI_{name}.vtk", f"CHCP {sid} left {name} HO-LanA", points, patch))
    ref = t1/"T1w_acpc_dc_restore_brain.nii.gz"
    result = dict(complete=True,subject=sid,hemisphere="L",held_out_fold=fold,
                  space="native scanner RAS in millimeters",reference_t1=str(ref) if ref.is_file() else None,
                  labels="both endpoints use HO25 intersect individual LanA >= .20",
                  class_codes=dict(enumerate(CLASSES)),counts=dict(zip(CLASSES, counts)),rows=len(rows),
                  files=artifacts)
    save(out/"manifest.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("subject")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.run,args.subject,args.output)
