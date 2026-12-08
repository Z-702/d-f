"""Reclassify existing 3001 AF endpoints using the verified full Brainnetome label volume."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


GROUPS = {
    "frontal_core": (29, 33, 35, 37),
    "frontal_extension": (31, 39),
    "pSTG_A22c": (75,),
    "pMTG": (81, 85),
    "pSTS": (121, 123),
    "auditory_A41_42": (71,),
    "angular_A39": (135, 137, 143),
    "parietal_A40c": (141,),
}
FRONTAL = GROUPS["frontal_core"]
TEMPORAL = GROUPS["pSTG_A22c"] + GROUPS["pMTG"]
TEMPORAL_ALL = TEMPORAL + GROUPS["pSTS"] + GROUPS["auditory_A41_42"]
PROFILES = {
    "original": ((29, 35, 37), (75,)),
    "frontal_core_x_A22c": (FRONTAL, (75,)),
    "core_frontotemporal": (FRONTAL, TEMPORAL),
    "core_plus_pSTS": (FRONTAL, TEMPORAL + GROUPS["pSTS"]),
    "core_plus_auditory": (FRONTAL, TEMPORAL + GROUPS["auditory_A41_42"]),
    "core_plus_pSTS_and_auditory": (FRONTAL, TEMPORAL_ALL),
    "all_six_IFG_x_all_temporal": (FRONTAL + GROUPS["frontal_extension"], TEMPORAL_ALL),
    "frontal_core_x_angular_A39": (FRONTAL, GROUPS["angular_A39"]),
    "frontal_core_x_A40c": (FRONTAL, GROUPS["parietal_A40c"]),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def names_from_lut(pilot):
    lut = pilot / "atlas/BN_Atlas_210_LUT.txt"
    source = json.loads((pilot/"atlas/source_manifest.json").read_text())
    assert digest(lut) == source["files"][lut.name]["sha256"]
    names = {}
    for line in lut.read_text().splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            names[int(fields[0])] = fields[1]
    return names


def count_pairs(parcels, frontal, posterior):
    left = np.isin(parcels, frontal)
    right = np.isin(parcels, posterior)
    assert not np.any(left & right)
    return (left[:, 0] & right[:, 1]) | (left[:, 1] & right[:, 0])


def read_vtk(path, xyz):
    with path.open() as file:
        for _ in range(4):
            next(file)
        name, number, _ = next(file).split()
        assert name == "POINTS"
        points = np.loadtxt(file, max_rows=int(number), dtype=np.float64)
        tag, count, _ = next(file).split()
        assert tag == "LINES" and int(count) == len(xyz)
        cells = []
        for _ in range(int(count)):
            length, *indices = map(int, next(file).split())
            assert length == len(indices) and length >= 2
            cells.append(np.array(indices))
    endpoints = np.array([points[c[[0, -1]]] for c in cells])
    assert np.allclose(endpoints, xyz, rtol=0, atol=1e-5)
    return points, cells


def write_vtk(path, points, cells, rows, parcels, groups, connection):
    subcells = [cells[i] for i in rows]
    size = np.array([len(c) for c in subcells])
    offsets = np.r_[0, np.cumsum(size)]
    xyz = points[np.concatenate(subcells)]
    selected_parcels = parcels[rows]
    selected_groups = groups[rows]
    with path.open("w") as file:
        file.write("# vtk DataFile Version 3.0\nCHCP 3001 native Brainnetome AF\nASCII\nDATASET POLYDATA\n")
        file.write(f"POINTS {len(xyz)} float\n")
        np.savetxt(file, xyz, fmt="%.5f")
        file.write(f"LINES {len(rows)} {len(xyz)+len(rows)}\n")
        for i, n in enumerate(size):
            idx = range(offsets[i], offsets[i+1])
            file.write(f"{n} " + " ".join(map(str, idx)) + "\n")
        file.write(f"POINT_DATA {len(xyz)}\n")
        for field, endpoint_data in [
            ("neuroatlas_parcel_id", selected_parcels),
            ("anatomical_group", selected_groups),
        ]:
            data = np.zeros(len(xyz), dtype=np.int16)
            data[offsets[:-1]], data[offsets[1:]-1] = endpoint_data.T
            file.write(f"SCALARS {field} int 1\nLOOKUP_TABLE default\n")
            np.savetxt(file, data, fmt="%d")
        file.write(f"CELL_DATA {len(rows)}\n")
        for field, data in [
            ("source_streamline", rows),
            ("start_parcel_id", selected_parcels[:, 0]),
            ("end_parcel_id", selected_parcels[:, 1]),
            ("frontal_core_connection_group", connection[rows]),
        ]:
            file.write(f"SCALARS {field} int 1\nLOOKUP_TABLE default\n")
            np.savetxt(file, data, fmt="%d")
    with path.open() as file:
        info = next(line for line in file if line.startswith("LINES "))
    assert int(info.split()[1]) == len(rows)
    return dict(lines=len(rows), sha256=digest(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=Path, required=True)
    args = ap.parse_args()
    pilot = args.pilot
    output = pilot/"expanded_rois"
    output.mkdir(exist_ok=True)
    result = json.loads((pilot/"PILOT_COMPLETE.json").read_text())
    assert result["complete"] and result["subject"] == "3001"
    assignment = pilot/"AF_endpoint_assignment.npz"
    with np.load(assignment) as z:
        raw, xyz, original, ids = [z[k] for k in
            ("brainnetome_native_volume_id","xyz_native","label","source_streamline")]
    assert raw.shape == original.shape == (6000,2)
    assert np.array_equal(ids,np.arange(len(raw)))
    lut = names_from_lut(pilot)
    ann = json.loads((pilot/"annotation_audit.json").read_text())["lh"]
    for id_ in sum(GROUPS.values(), ()):
        entry = ann[lut[id_]]
        assert entry["lut_id"] == entry["embedded_index"] == id_
    parcels = np.zeros(raw.shape, dtype=np.int16)
    for id_ in lut:
        if id_ and lut[id_].endswith("_L"):
            parcels[(raw == 1000 + id_) | (raw == 3000 + id_)] = id_
    encoded = np.zeros_like(parcels)
    code_to_group = {i:key for i,key in enumerate(GROUPS, 1)}
    for i, key in code_to_group.items():
        selected = np.isin(parcels,GROUPS[key])
        assert not np.any(encoded[selected])
        encoded[selected] = i
    original_check = np.where(np.isin(parcels,(29,35,37)), 1, np.where(parcels==75,2,0))
    assert np.array_equal(original_check,original)
    counts = {}
    for name,(frontal,posterior) in PROFILES.items():
        mask = count_pairs(parcels,frontal,posterior)
        counts[name] = dict(frontal_endpoints=int(np.isin(parcels,frontal).sum()),
            other_endpoints=int(np.isin(parcels,posterior).sum()), paired_streamlines=int(mask.sum()))
    assert counts["original"]["paired_streamlines"] == result["paired_tracts"]
    groups = {}
    connection = np.zeros(len(raw),dtype=np.int8)
    for i, key in code_to_group.items():
        paired = count_pairs(parcels,FRONTAL,GROUPS[key]) if i>2 else np.zeros(len(raw),bool)
        assert not np.any(connection[paired])
        connection[paired] = i
        groups[key] = dict(
            endpoints=int((encoded==i).sum()), core_frontal_paired_streamlines=int(paired.sum()),
            parcels={lut[j]:dict(id=j, hits=int((parcels==j).sum()), vertices=ann[lut[j]]["vertices"],
                core_frontal_paired_streamlines=int(count_pairs(parcels,FRONTAL,(j,)).sum()) if i>2 else None)
                for j in GROUPS[key]})
    both_target = np.sort(parcels[np.all(encoded>0,axis=1)],axis=1)
    matrix = Counter((int(a),int(b)) for a,b in both_target)
    source_vtk = pilot/"AF_left_Brainnetome_all.vtk"
    assert digest(source_vtk) == result["output_VTK"][0]["sha256"]
    points,cells = read_vtk(source_vtk,xyz)
    exported = {}
    choices = {
        "AF_expanded_core.vtk":count_pairs(parcels,FRONTAL,TEMPORAL),
        "AF_expanded_temporal.vtk":count_pairs(parcels,FRONTAL,TEMPORAL_ALL),
        "AF_frontal_parietal_candidates.vtk":count_pairs(parcels,FRONTAL,GROUPS["angular_A39"] + GROUPS["parietal_A40c"]),
    }
    for name, keep in choices.items():
        exported[name] = write_vtk(output/name,points,cells,np.flatnonzero(keep),parcels,encoded,connection)
    np.savez_compressed(output/"AF_brainnetome_expanded_endpoints.npz",
        source_streamline=ids, xyz_native=xyz, native_volume_label=raw, brainnetome_parcel_id=parcels,
        anatomical_group=encoded, frontal_core_connection_group=connection)
    summary = dict(subject="3001",tracts=len(raw),endpoints=raw.size,
        scope="Existing left AF tracks; reclassification of original verified 3 mm native volume labels.",
        assignment_sha256=digest(assignment),group_codes=code_to_group,
        endpoints_by_group=groups,expansion_profiles=counts,
        detected_parcel_pairs=[dict(ids=[a,b],names=[lut[a],lut[b]],fibers=n) for (a,b),n in sorted(matrix.items())],
        outputs=exported)
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(dict(profiles=counts, groups=groups, vtk=exported),indent=2))


if __name__ == "__main__":
    main()
