"""Train two independent EvLab ROI versus local adjacent-cortex AF classifiers."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

ROOT = Path("/data01/zixi/ISBI/result")
sys.path.insert(0, str(ROOT / "chcp_af_ifg_functional_localizer_20261124/code"))
from ifg_localizer import ATLAS, ATLAS_SHA, AF_RUN, SHARED, af, check_shared, cortical_axes, digest, read, read_bold, save
from prepare_brainnetome import oriented_neighbor_indices

sys.path.insert(0, str(ROOT / "chcp_af_frontal_language_cst_input200_20261123/code"))
from frontal_language import bilateral

import nibabel as nib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier

REGIONS = {"LIFG": (2, ("parsopercularis", "parstriangularis", "parsorbitalis",
                       "caudalmiddlefrontal", "rostralmiddlefrontal", "precentral")),
           "LPostTemp": (5, ("bankssts", "superiortemporal", "middletemporal",
                            "inferiortemporal", "transversetemporal"))}
ARMS = ("zero_bold", "story", "math", "zero_bold_36", "story_math")
WORKERS = 4
MAX_MM = 3.0
MIN_RING, MAX_RING = 2.0, 12.0


def configure(run):
    ids, folds, _ = check_shared(SHARED)
    manifest = AF_RUN / "input_manifest.json"
    protocol = AF_RUN / "preparation_protocol.json"
    proof = read(AF_RUN / "ALL_200_BRAINNETOME_VERIFIED.json")
    assert proof["complete"] and proof["manifest_sha256"] == digest(manifest)
    assert proof["preparation_protocol_sha256"] == digest(protocol) and digest(ATLAS) == ATLAS_SHA
    records = read(manifest)["subjects"]
    tracks = {p["subject"]:p for p in read(protocol)["items"]}
    assert set(ids) == set(records) == set(tracks)
    plan = dict(subjects=ids, folds=folds,
                positive={k:v[0] for k,v in REGIONS.items()},
                controls={k:list(v[1]) for k,v in REGIONS.items()},
                control_ring_mm=[MIN_RING, MAX_RING],
                negative="within local FreeSurfer parcels and surface-distance band; exclude all EvLab parcels",
                labels="1 EvLab target; 0 local control; exactly one eligible endpoint per task",
                mapping="same-subject white ACPC alignment to dMRI; SN220 on homologous registered midthickness vertices",
                max_white_distance_mm=MAX_MM,
                geometry="25 full MNI points, 20 neighbors from complete AF, labelled endpoint first",
                bold="same matched native-white vertex on AP fs_LR; 18 frames each trigger, Math then Story for joint",
                epochs={"dmri":30, **{k:20 for k in ARMS}}, batch_size=64, gpus=0, workers=WORKERS,
                atlas_sha256=ATLAS_SHA,
                source_sha256={str(p):digest(p) for p in (manifest, protocol, Path(__file__).resolve(),
                                                         Path(af.__file__).resolve(), Path(bilateral.__file__).resolve())})
    path = run / "protocol.json"
    if path.exists():
        assert read(path) == plan
    else:
        save(path, plan)
    return plan, digest(path), records, tracks


def native_endpoints(sid, record, track):
    folder = Path(record["native_volume"]).parent
    if sid == "3001":
        cache = folder / "AF_endpoint_assignment.npz"
        assert read(folder / "PILOT_COMPLETE.json")["source_AF_tck_sha256"] == track["track_sha256"]
    else:
        cache = folder / "endpoint_assignments.npz"
        assert digest(cache) == read(folder / "complete.json")["endpoint_sha256"]
    with np.load(cache, allow_pickle=False) as z:
        native = z["xyz_native"]
        assert np.array_equal(z["source_streamline"], np.arange(track["count"]))
    assert native.shape == (track["count"], 2, 3)
    return native


def surface_map(sid):
    root = af.RAW / sid
    native = root / "T1w/fsaverage_LR32k"
    standard = root / "MNINonLinear/fsaverage_LR32k"
    xyz, triangles = [], None
    for hemi in ("L", "R"):
        surf = nib.load(native / f"{sid}.{hemi}.white.32k_fs_LR.surf.gii")
        xyz.append(surf.agg_data("pointset"))
        if hemi == "L":
            triangles = surf.agg_data("triangle")
    mid = nib.load(standard / f"{sid}.L.midthickness.32k_fs_LR.surf.gii")
    mni_xyz = mid.agg_data("pointset")
    assert len(mni_xyz) == len(xyz[0]) and np.array_equal(triangles, mid.agg_data("triangle"))
    atlas = nib.load(ATLAS)
    volume = np.asanyarray(atlas.dataobj)
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(atlas.affine), mni_xyz)).astype(int)
    in_volume = ((ijk >= 0) & (ijk < np.array(volume.shape))).all(1)
    parcel = np.zeros(len(ijk), dtype=np.int16)
    parcel[in_volume] = volume[tuple(ijk[in_volume].T)]
    anatomy = nib.load(standard / f"{sid}.L.aparc.32k_fs_LR.label.gii")
    dk = {int(i):name.lower().split("_")[-1] for i,name in anatomy.labeltable.get_labels_as_dict().items()}
    labels = np.asarray([dk.get(int(a), "") for a in anatomy.agg_data()])
    assert len(labels) == len(mni_xyz) and all(n in dk.values() for _,nms in REGIONS.values() for n in nms)
    return xyz, triangles, parcel, labels


def comparison_masks(xyz, triangles, parcel, anatomy, represented):
    edges = np.vstack((triangles[:, :2], triangles[:, 1:], triangles[:, [0, 2]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[represented[edges].all(1)]
    src, dst = edges.T
    lengths = np.linalg.norm(xyz[src]-xyz[dst], axis=1)
    graph = csr_matrix((np.r_[lengths,lengths], (np.r_[src,dst],np.r_[dst,src])),
                       shape=(len(xyz), len(xyz)))
    out = {}
    sizes = {}
    for region, (code, names) in REGIONS.items():
        target = represented & (parcel == code)
        distances = dijkstra(graph, directed=False, indices=np.flatnonzero(target), min_only=True, limit=MAX_RING)
        control = represented & (parcel == 0) & np.isin(anatomy, names)
        control &= (distances >= MIN_RING) & (distances <= MAX_RING)
        assert int(target.sum()) >= 25 and int(control.sum()) >= 10, (region, target.sum(), control.sum())
        labels = np.full(len(parcel), -1, dtype=np.int8)
        labels[target], labels[control] = 1, 0
        out[region] = labels
        sizes[region] = [int(control.sum()), int(target.sum())]
    return out, sizes


def prepare_one(run, sid, binding, record, track):
    folder = run / "inputs" / sid
    folder.mkdir(parents=True, exist_ok=True)
    marker, path = folder / "complete.json", folder / "features.npz"
    if marker.exists():
        p = read(marker)
        assert p["binding"] == binding and p["sha256"] == digest(path)
        return p
    native = native_endpoints(sid, record, track)
    geometry_path = AF_RUN / "subjects" / sid / "features.npz"
    assert digest(geometry_path) == record["features_sha256"]
    with np.load(geometry_path, allow_pickle=False) as z:
        geom = z["geometry"]
    assert geom.shape == (len(native), 25, 3)
    mni = af.RAW / sid / "MNINonLinear"
    ref = np.linspace(0, 2*len(native)-1, 128, dtype=int)
    error = af.validate_direct_warp(sid, native.reshape(-1, 3)[ref], geom[:, [0, -1]].reshape(-1, 3)[ref],
                                   mni / "xfms/acpc_dc2standard.nii.gz", mni)
    xyz, triangles, parcel, anatomy = surface_map(sid)
    fmri, motion, events, missing = af.language_input(sid)
    assert not missing
    image = nib.load(fmri)
    lookup, tr = cortical_axes(image, xyz)
    labels, sizes = comparison_masks(xyz[0], triangles, parcel, anatomy, lookup[0] >= 0)
    xyz_all = np.concatenate(xyz)
    cols = np.concatenate(lookup)
    cortex = np.flatnonzero(cols >= 0)
    distances, index = cKDTree(xyz_all[cortex]).query(native)
    vertices = cortex[index]
    stores = {}
    rows = []
    qc = {}
    for region, lab in labels.items():
        category = lab[np.minimum(vertices, len(lab)-1)].copy()
        category[(vertices >= len(lab)) | (distances > MAX_MM)] = -1
        hit = category >= 0
        track_rows, side = np.nonzero(hit & (hit.sum(1)[:, None] == 1))
        qc[region] = dict(surface_vertices=sizes[region], ambiguous=int((hit.sum(1) == 2).sum()),
                          counts_before_bold=np.bincount(category[track_rows,side], minlength=2).tolist())
        both = (distances[track_rows] <= MAX_MM).all(1)
        y = category[track_rows,side]
        rows.append((region, track_rows[both], side[both], y[both]))
    track_ids = np.unique(np.concatenate([r[1] for r in rows]))
    used, inverse = np.unique(cols[vertices[track_ids].ravel()], return_inverse=True)
    index_by_track = np.zeros((len(geom), 2), dtype=int)
    index_by_track[track_ids] = inverse.reshape(-1, 2)
    raw, good = read_bold(image, used)
    signal, valid, _ = af.condition_profiles(raw, np.loadtxt(motion, ndmin=2), events, tr)
    good &= valid & np.isfinite(signal).all((1, 2))
    for region, tid, side, y in rows:
        index = index_by_track[tid[:, None], np.stack((side, 1-side), axis=1)]
        keep = good[index].all(1)
        y, tid, side, index = y[keep], tid[keep], side[keep], index[keep]
        query, near = oriented_neighbor_indices(geom, tid, side)
        stores.update({f"{region}_{k}":v for k,v in dict(query=query, neighbors=near, labels=y.astype(np.int64),
                        bold=signal[index], target_vertex=vertices[tid,side], distances=distances[tid]).items()})
        qc[region]["counts"] = np.bincount(y, minlength=2).tolist()
    tmp = folder / "features.tmp.npz"
    np.savez_compressed(tmp, geometry=geom, **stores)
    tmp.replace(path)
    report = dict(subject=sid, binding=binding, sha256=digest(path), regions=qc, fsl_reference_max_mm=error)
    save(marker, report)
    return report


class Pool:
    def __init__(self, torch, paths, region):
        pieces = {k:[] for k in ("geometry", "query", "neighbors", "labels", "bold", "subject")}
        offset = 0
        for i,p in enumerate(paths):
            with np.load(p, allow_pickle=False) as z:
                n = len(z[f"{region}_labels"])
                if not n:
                    continue
                g = z["geometry"]
                xyz = np.concatenate((g,g[:,::-1])).transpose(0, 2, 1) / 100.
                pieces["geometry"].append(np.ascontiguousarray(xyz, dtype=np.float32))
                for k in ("query", "neighbors"):
                    pieces[k].append(z[f"{region}_{k}"] + offset)
                for k in ("labels", "bold"):
                    pieces[k].append(z[f"{region}_{k}"])
                pieces["subject"].append(np.full(n, i, dtype=np.int32))
                offset += len(xyz)
        self.torch = torch
        for k,v in pieces.items():
            setattr(self, k, torch.from_numpy(np.concatenate(v)))
        self.coords = self.geometry[self.query.long()][:, :, [0, -1]].transpose(1, 2).reshape(-1, 6)

    def dmri(self, rows):
        return self.geometry[self.query[rows].long()], self.geometry[self.neighbors[rows].long()]

    def aux(self, rows, logits, arm):
        if arm.startswith("zero_bold"):
            x = self.torch.zeros((len(rows), 2, 36 if arm == "zero_bold_36" else 18))
        else:
            traces = self.bold[rows]
            x = traces.reshape(-1, 2, 36) if arm == "story_math" else traces[:, :, af.CONDITIONS.index(arm)]
        return logits[rows], self.coords[rows], x


def site_status(run, phase, **info):
    record = dict(phase=phase, updated=str(datetime.now()), pid=os.getpid(), gpus=0, **info)
    save(run / "workflow_status.json", record)
    print(record, flush=True)


def fit_region(run, trainer, folder, p, train_rows, test_rows, epochs, seed, binding):
    torch = trainer.torch
    torch.manual_seed(seed)
    m = trainer.fit(run, folder / "dmri", trainer.original.Neighbor3DLogits(2, k=20),
                    p.dmri, p.labels, train_rows, "dmri", epochs[0], seed, binding + "/dmri")
    logits = trainer.inference(m, p.dmri, torch.arange(len(p.labels)))
    result = {"dmri":logits[test_rows].softmax(1)[:, 1].numpy()}
    for name in ARMS:
        site_status(run, "training", fold=folder.name, region=folder.parent.name, stage=name)
        torch.manual_seed(seed)
        model = bilateral.evidence(trainer, m)
        batch = lambda b: p.aux(b, logits, name)
        model = trainer.fit(run, folder / name, model, batch, p.labels, train_rows,
                            name, epochs[1], seed, binding + "/" + name)
        result[name] = trainer.inference(model.forward_cached, batch, test_rows).softmax(1)[:, 1].numpy()
    return result


def preflight(run, binding, records, tracks):
    trainer, torch = bilateral.torch_modules()
    sid = "3001"
    report = prepare_one(run, sid, binding, records[sid], tracks[sid])
    with TemporaryDirectory(dir=run, prefix="preflight_") as directory:
        scratch = Path(directory)
        for region in REGIONS:
            pool = Pool(torch, [run / f"inputs/{sid}/features.npz"], region)
            assert len(torch.unique(pool.labels)) == 2
            chosen = np.concatenate([np.flatnonzero(pool.labels.numpy()==c)[:32] for c in (0,1)])
            fit_region(scratch, trainer, scratch / region, pool, chosen, torch.from_numpy(chosen),
                       (1, 1), 43, binding)
    save(run / "preflight.json", dict(passed=True, binding=binding, subject=report))


def prepare(run, plan, binding, records, tracks):
    ids, ready = plan["subjects"], {}
    site_status(run, "preparing", verified=0, total=len(ids))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        queued = {pool.submit(prepare_one, run, sid, binding, records[sid], tracks[sid]):sid for sid in ids}
        for task in as_completed(queued):
            sid = queued[task]
            ready[sid] = task.result()
            site_status(run, "preparing", verified=len(ready), total=len(ids), subject=sid)
    report = {}
    for name in REGIONS:
        counts = np.array([ready[s]["regions"][name]["counts"] for s in ids])
        for f in plan["folds"]:
            assert (counts[np.isin(ids, f["test_subjects"])].sum(0)>0).all()
        report[name] = dict(counts=counts.sum(0).tolist(), subjects=(counts>0).sum(0).tolist())
    proof = dict(complete=True, binding=binding, regions=report, records={s:ready[s] for s in ids})
    save(run / "inputs_verified.json", proof)
    return proof


def train(run, plan, binding, proof):
    trainer, torch = bilateral.torch_modules()
    ids = plan["subjects"]
    paths = [run / "inputs" / sid / "features.npz" for sid in ids]
    for sid, p in zip(ids, paths):
        assert digest(p) == proof["records"][sid]["sha256"]
    pools = {k: Pool(torch, paths, k) for k in REGIONS}
    fold_of = {s:f["fold"] for f in plan["folds"] for s in f["test_subjects"]}
    ordered = np.asarray([fold_of[s] for s in ids])
    result = {k:[] for k in REGIONS}
    for f in range(1,6):
        for region, p in pools.items():
            folds = ordered[p.subject.numpy()]
            train_rows = np.flatnonzero(folds != f)
            test_rows = torch.from_numpy(np.flatnonzero(folds == f))
            folder = run / region / f"fold_{f}"
            site_status(run, "training", region=region, fold=f, stage="dmri", train_rows=len(train_rows))
            pred = fit_region(run, trainer, folder, p, train_rows, test_rows, (30,20), 42+f,
                              binding + "/" + region)
            target_xyz = p.coords[:, :3].numpy()
            y = p.labels.numpy()
            coordinate = HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=23,
                                                        min_samples_leaf=80,early_stopping=False,random_state=42)
            weights = np.bincount(y[train_rows], minlength=2)
            coordinate.fit(target_xyz[train_rows], y[train_rows], sample_weight=1./weights[y[train_rows]])
            pred["coordinate_only"] = coordinate.predict_proba(target_xyz[test_rows.numpy()])[:,1]
            labels = p.labels[test_rows].numpy()
            subjects = p.subject[test_rows].numpy()
            metrics = {k:trainer.original.metric_record(labels,prob,subjects) for k,prob in pred.items()}
            np.savez_compressed(folder / "held_out.npz", label=labels, subject=subjects, **pred)
            result[region].append(dict(fold=f, models=metrics))
            save(run / "summary.json", dict(complete=False, inputs=proof["regions"], folds=result))
    means = {region:{name:trainer.moments([f["models"][name] for f in folds])
                     for name in folds[0]["models"]} for region,folds in result.items()}
    save(run / "summary.json", dict(complete=True, inputs=proof["regions"], folds=result, means=means))
    save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, summary_sha256=digest(run / "summary.json")))
    site_status(run, "complete", completed_folds_per_region=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, binding, records, tracks = configure(run)
        if args.preflight:
            preflight(run, binding, records, tracks)
            return
        assert read(run / "preflight.json")["binding"] == binding
        if (run / "ALL_5_FOLDS_COMPLETE.json").exists():
            return
        save(run / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()), binding=binding, gpus=0))
        try:
            proof = prepare(run, plan, binding, records, tracks)
            train(run, plan, binding + "/" + digest(run / "inputs_verified.json"), proof)
        except Exception:
            site_status(run, "failed", traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
