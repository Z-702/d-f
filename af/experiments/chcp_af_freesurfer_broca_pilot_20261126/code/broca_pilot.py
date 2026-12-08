"""Audit native FreeSurfer Broca-related endpoints in the verified left AF cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from hashlib import sha256
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

RESULT = Path("/data01/zixi/ISBI/result")
RAW = Path("/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip")
SHARED = RESULT / "chcp_joint200_20261119"
TRACKS = RESULT / "chcp_af_brainnetome200_all_eligible_20261120"
CLASSES = ("Broca", "parsorbitalis", "adjacent_precentral")
DISTANCES = (2, 3, 5)
PRE_CENTRAL_BAND_MM = 10
BOUNDARY_MM = 2


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def geodesic(edges, length, seeds, size, limit):
    if not len(seeds):
        return np.full(size, np.inf)
    a, b = edges.T
    adjacency = csr_matrix((length, (a, b)), shape=(size, size))
    return dijkstra(adjacency, directed=False, indices=seeds, min_only=True, limit=limit)


def cortical_rois(white, triangles, dk, names, cortex):
    def parcel(*regions):
        return cortex & np.isin(dk, [names.index(r) for r in regions])

    broca = parcel("parsopercularis", "parstriangularis")
    orbital = parcel("parsorbitalis")
    precentral = parcel("precentral")
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [0, 2]], triangles[:, [1, 2]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[cortex[edges].all(1)]
    length = np.linalg.norm(white[edges[:, 0]] - white[edges[:, 1]], axis=1)
    # Precentral control is a prespecified contiguous geodesic band at the IFG interface.
    cross = edges[(precentral[edges].sum(1) == 1) & (broca[edges].sum(1) == 1)]
    seeds = np.unique(cross[precentral[cross]])
    restricted = precentral[edges].all(1)
    pre_band = geodesic(edges[restricted], length[restricted], seeds, len(white), PRE_CENTRAL_BAND_MM)
    anterior_precentral = precentral & (pre_band <= PRE_CENTRAL_BAND_MM)
    masks = np.column_stack((broca, orbital, anterior_precentral))
    assert (masks.sum(1) <= 1).all() and broca.any() and orbital.any()
    groups = np.select(masks.T, [1, 2, 3], default=0).astype(np.int8)
    boundary = np.full(len(white), np.inf)
    for mask in masks.T:
        shared_edge = mask[edges].sum(1) == 1
        seeds = np.unique(edges[shared_edge][mask[edges[shared_edge]]])
        restricted = mask[edges].all(1)
        distances = geodesic(edges[restricted], length[restricted], seeds, len(white), BOUNDARY_MM)
        boundary[mask] = distances[mask]
    return groups, boundary


def choose(group, distance, limit):
    possible = np.where(distance <= limit, group, 0)
    # Use the frontal ROI hit for orientation. Distal points contribute only to ambiguity screening.
    single = (possible > 0).sum(axis=1) == 1
    rows = np.flatnonzero(single)
    sides = (possible[rows, 1] > 0).astype(np.int8)
    return rows, sides, possible[rows, sides], int(((possible > 0).sum(1) == 2).sum())


def process(run, item):
    sid = item["subject"]
    native = RAW / sid / "T1w"
    fs = native / sid
    white_file = fs / "surf/lh.white"
    orig_file = fs / "mri/orig.mgz"
    annot_file = fs / "label/lh.aparc.annot"
    cortex_file = fs / "label/lh.cortex.label"
    gifti_file = native / "Native" / (sid + ".L.white.native.surf.gii")
    track_file = Path(item["track"])
    assert digest(track_file) == item["track_sha256"]
    tkras, faces = nib.freesurfer.read_geometry(str(white_file))
    image = nib.load(str(orig_file))
    scanner = nib.affines.apply_affine(image.affine @ np.linalg.inv(image.header.get_vox2ras_tkr()), tkras)
    surface = nib.load(str(gifti_file))
    white = surface.agg_data("pointset")
    gifti_faces = surface.agg_data("triangle")
    assert np.array_equal(np.sort(faces, axis=1), np.sort(gifti_faces, axis=1)), sid
    max_error = np.linalg.norm(scanner - white, axis=1).max()
    assert max_error < 0.01, (sid, max_error)
    dk, _, names = nib.freesurfer.read_annot(str(annot_file))
    names = [v.decode() for v in names]
    cortex = np.zeros(len(white), dtype=bool)
    cortex[nib.freesurfer.read_label(str(cortex_file))] = True
    assert len(dk) == len(white)
    groups, boundary = cortical_rois(white, faces, dk, names, cortex)
    source = nib.streamlines.load(str(track_file), lazy_load=True)
    ends = np.asarray([[line[0], line[-1]] for line in source.streamlines])
    assert ends.shape == (item["count"], 2, 3) and np.isfinite(ends).all(), sid
    ref = nib.load(str(native / "Diffusion/nodif_brain_mask.nii.gz"))
    vox = nib.affines.apply_affine(np.linalg.inv(ref.affine), ends)
    in_grid = float(((vox >= 0) & (vox < np.array(ref.shape))).all(2).mean())
    assert in_grid > 0.99, (sid, in_grid)
    cortex_ids = np.flatnonzero(cortex)
    distance, indices = cKDTree(white[cortex_ids]).query(ends)
    hit = cortex_ids[indices]
    stats = {}
    for mm in DISTANCES:
        rows, sides, label, both = choose(groups[hit], distance, mm)
        vertex = hit[rows, sides]
        uncertain = np.isfinite(boundary[vertex])
        stats[str(mm)] = dict(counts=np.bincount(label, minlength=4)[1:].tolist(),
                              uncertainty=np.bincount(label[uncertain], minlength=4)[1:].tolist(),
                              vertices=[len(np.unique(vertex[label == c])) for c in (1, 2, 3)],
                              median_distances_mm=[float(np.median(distance[rows, sides][label == c]))
                                                   if (label == c).any() else None for c in (1, 2, 3)],
                              excluded_both_frontal=both, other_or_too_far=len(ends)-len(rows)-both)
        if mm == 3:
            dest = run / "subjects" / sid
            dest.mkdir(parents=True, exist_ok=True)
            temp = dest / "frontal_assignments.tmp.npz"
            np.savez_compressed(temp, source_streamline=rows.astype(np.int32), frontal_side=sides,
                                frontal_vertex=vertex.astype(np.int32), roi_group=label,
                                frontal_distance_mm=distance[rows, sides].astype(np.float32),
                                near_roi_boundary=uncertain)
            temp.replace(dest / "frontal_assignments.npz")
            if sid == "3001":
                np.savez_compressed(dest / "qc_geometry.npz", surface_points=white[groups > 0],
                                    surface_groups=groups[groups > 0], endpoint_points=ends[rows, sides],
                                    endpoint_groups=label, surface_distance_mm=distance[rows, sides])
    report = dict(subject=sid, tracked=len(ends), surface_error_mm=float(max_error), ends_in_dwi_grid=in_grid,
                  roi_vertices=np.bincount(groups, minlength=4)[1:].tolist(), statistics=stats,
                  track_sha256=item["track_sha256"], annotation_sha256=digest(annot_file),
                  assignment_sha256=digest(dest / "frontal_assignments.npz"))
    save(dest / "qc.json", report)
    return report


def summarize(records):
    result = {}
    for mm in DISTANCES:
        rows = [r["statistics"][str(mm)] for r in records]
        counts = np.asarray([x["counts"] for x in rows])
        both = counts[:, :1] > 0
        result[str(mm)] = dict(counts=counts.sum(0).tolist(), subjects_per_roi=(counts > 0).sum(0).tolist(),
                              both_classes_subjects=(both & (counts[:, 1:] > 0)).sum(0).tolist(),
                              both_at_least_20_subjects=((counts[:, :1] >= 20) & (counts[:, 1:] >= 20)).sum(0).tolist(),
                              uncertain=np.sum([x["uncertainty"] for x in rows], axis=0).tolist(),
                              vertices=np.sum([x["vertices"] for x in rows], axis=0).tolist(),
                              excluded_both_frontal=sum(x["excluded_both_frontal"] for x in rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    with (run / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / "PILOT_COMPLETE.json").is_file():
            return
        manifest = TRACKS / "input_manifest.json"
        marker = read(TRACKS / "ALL_200_BRAINNETOME_VERIFIED.json")
        protocol_file = TRACKS / "preparation_protocol.json"
        assert marker["complete"] and marker["manifest_sha256"] == digest(manifest)
        assert marker["preparation_protocol_sha256"] == digest(protocol_file)
        items = {r["subject"]: r for r in read(protocol_file)["items"]}
        folds = read(SHARED / "folds.json")
        assert {s for f in folds for s in f["test_subjects"]} == set(items) and len(items) == 200
        def order(sid):
            return (sid != "3001", sha256(("freesurfer_broca_pilot:" + sid).encode()).hexdigest())
        selected = [s for f in folds for s in sorted(f["test_subjects"], key=order)[:4]]
        assert len(set(selected)) == len(selected) == 20 and "3001" in selected
        sample = [items[s] for s in selected if s != "3001"]
        save(run / "protocol.json", dict(subjects=selected, thresholds_mm=DISTANCES, primary_mm=3,
                                         classes=CLASSES, precentral_band_mm=PRE_CENTRAL_BAND_MM,
                                         boundary_mm=BOUNDARY_MM, code_sha256=digest(Path(__file__)),
                                         cohort_sha256=digest(manifest), gpus=0))
        first = process(run, items["3001"])
        print("3001", json.dumps(first["statistics"]["3"]), flush=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(process, run, item) for item in sample]
            records = [first]
            for task in futures:
                report = task.result()
                records.append(report)
                print(report["subject"], report["statistics"]["3"]["counts"], flush=True)
        path = run / "summary.json"
        save(path, dict(complete=True, subjects=len(records), tracked=sum(r["tracked"] for r in records),
                        classes=CLASSES, primary_mm=3, records=records, distance_sensitivity=summarize(records)))
        save(run / "PILOT_COMPLETE.json", dict(complete=True, summary_sha256=digest(path)))


if __name__ == "__main__":
    main()
