"""Count left AF endpoints in bands on both sides of the native Broca boundary."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from broca_pilot import RAW, TRACKS, choose, digest, geodesic, read, save

NEIGHBORS = ("precentral", "parsorbitalis", "caudalmiddlefrontal", "rostralmiddlefrontal")
BINS = (0, 2, 5, 10, 15, 20)


def report_case(item, previous):
    sid = item["subject"]
    root = RAW / sid / "T1w"
    fs = root / sid / "label"
    left = nib.load(str(root / "Native" / f"{sid}.L.white.native.surf.gii"))
    white, triangles = left.agg_data("pointset"), left.agg_data("triangle")
    dk, _, names = nib.freesurfer.read_annot(str(fs / "lh.aparc.annot"))
    names = [name.decode() for name in names]
    cortex = np.zeros(len(white), bool)
    cortex[nib.freesurfer.read_label(str(fs / "lh.cortex.label"))] = True
    assert len(dk) == len(white) and previous["annotation_sha256"] == digest(fs / "lh.aparc.annot")
    broca = cortex & np.isin(dk, [names.index("parsopercularis"), names.index("parstriangularis")])
    edges = np.concatenate([triangles[:, idx] for idx in ([0, 1], [0, 2], [1, 2])])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[cortex[edges].all(axis=1)]
    length = np.linalg.norm(white[edges[:, 0]] - white[edges[:, 1]], axis=1)
    broca_edge = broca[edges].sum(axis=1) == 1
    broca_seeds = []
    controls = []
    distances = []
    by_control_positive = []
    for parcel in NEIGHBORS:
        control = cortex & (dk == names.index(parcel))
        border = edges[broca_edge & (control[edges].sum(axis=1) == 1)]
        seeds = np.unique(border[control[border]])
        broca_seeds.extend(border[broca[border]])
        within = control[edges].all(axis=1)
        distance = geodesic(edges[within], length[within], seeds, len(white), BINS[-1])
        controls.append(control)
        distances.append(distance)
        by_control_positive.append(np.unique(border[broca[border]]))
    within = broca[edges].all(axis=1)
    positive = geodesic(edges[within], length[within], np.unique(np.asarray(broca_seeds, dtype=int)),
                        len(white), BINS[-1])
    distance_by_group = np.column_stack([positive, *distances])
    labels_by_group = np.column_stack([broca, *controls])

    track = Path(item["track"])
    assert digest(track) == item["track_sha256"] == previous["track_sha256"]
    lines = nib.streamlines.load(str(track), lazy_load=True).streamlines
    endpoints = np.asarray([[line[0], line[-1]] for line in lines])
    assert endpoints.shape == (previous["tracked"], 2, 3)
    valid = np.flatnonzero(cortex)
    match_distance, index = cKDTree(white[valid]).query(endpoints)
    vertex = valid[index]
    # Reproduce the pilot's original three-way count before checking extensions.
    p = np.select([broca, controls[1], distances[0] <= 10], [1, 2, 3])
    _, _, pilot_y, _ = choose(p[vertex], match_distance, 3)
    assert np.bincount(pilot_y, minlength=4)[1:].tolist() == previous["statistics"]["3"]["counts"]

    candidate = np.isfinite(distance_by_group) & labels_by_group
    candidate[:, 0] = broca
    assert np.max(candidate.sum(axis=1)) == 1
    gate = np.select(candidate.T, np.arange(1, len(NEIGHBORS)+2))
    rows, side, group, ambiguous = choose(gate[vertex], match_distance, 3)
    target = vertex[rows, side]
    distance = distance_by_group[target, group-1]
    # First band includes the vertices incident to the border at distance zero.
    band = np.searchsorted(BINS[1:], distance, side="left")
    counts = np.zeros((len(NEIGHBORS)+1, len(BINS)), dtype=int)
    np.add.at(counts, (group-1, band), 1)
    bank = []
    for i, seeds in enumerate(by_control_positive, start=1):
        distance_to_control = geodesic(edges[within], length[within], seeds, len(white), BINS[-1])
        related = distance_to_control[target[group==1]]
        positive_bands = np.searchsorted(BINS[1:], related, side="left")
        a = np.bincount(positive_bands, minlength=len(BINS))
        bank.append(np.minimum(a, counts[i]).tolist())
    return dict(subject=sid, counts=counts.tolist(), pairable_within_parcel=bank, ambiguous=ambiguous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run.resolve()
    path = run / "summary.json"
    original = read(path)
    assert read(run / "PILOT_COMPLETE.json")["summary_sha256"] == digest(path)
    items = {r["subject"]:r for r in read(TRACKS / "preparation_protocol.json")["items"]}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(report_case, items[case["subject"]], case) for case in original["records"]]
        records = [f.result() for f in futures]
    counts = np.array([r["counts"] for r in records])
    pairable = np.array([r["pairable_within_parcel"] for r in records])
    report = dict(base_summary_sha256=digest(path), subjects=len(records),
                  regions=["Broca", *NEIGHBORS], bands_mm=["0–2", "2–5", "5–10", "10–15", "15–20", ">20"],
                  counts=counts.sum(axis=0).tolist(), pairable_by_parcel=pairable.sum(axis=0).tolist(),
                  subjects_with_2_to_10_mm_counts=(counts[:, :, 1:3].sum(axis=2) > 0).sum(axis=0).tolist(),
                  subjects_with_2_to_10_mm_pair=((pairable[:, :, 1:3].sum(axis=2)) > 0).sum(axis=0).tolist(),
                  records=records, gpus=0)
    save(run / "adjacent_control_audit.json", report)
    print({key: value for key, value in report.items() if key != "records"})


if __name__ == "__main__":
    main()
