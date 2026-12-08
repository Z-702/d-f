"""Screen paired Story- and Math-preferring SLF terminations on verified CHCP surfaces."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

import nibabel as nib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path("/data01/zixi/ISBI/result")
PREVIOUS = ROOT / "chcp_slf3_language_pilot_20261124"
sys.path.insert(0, str(PREVIOUS / "code"))
import slf3_pilot as pilot

af, files, axes, effects = pilot.af, pilot.fmri_files, pilot.cortical_axes, pilot.effects
read, save, digest = pilot.read, pilot.save, pilot.digest
REGIONS = ("IFG", "PCS", "SMG")
BUNDLES = ("SLF_II_left", "SLF_III_left")
CLASS_NAMES = ("IFG_story_to_SMG_story", "PCS_math_to_SMG_math")
MAX_DIST = 3.0
MIN_D = 0.20
MIN_SUPPORT = 0.70
MIN_COMPONENT = 10
WORKERS = 4


def status(run, phase, **fields):
    data = dict(phase=phase, pid=os.getpid(), updated=str(datetime.now()), gpus=0, **fields)
    save(run / "status.json", data)
    print(data, flush=True)


def configure(run, wb):
    ids, _, _ = pilot.check_shared(pilot.SHARED)
    donors = sorted(p.name for p in af.RAW.iterdir() if p.name.isdigit()
                    and p.name not in ids and all(v.is_file() and v.stat().st_size > 0
                                                   for v in files(p.name, "AP").values()))
    tested = read(PREVIOUS / "protocol.json")["subjects"]
    assert len(tested) == len(set(tested)) == 11 and set(tested) <= set(ids)
    assert len(donors) >= 5 and not (set(donors) & set(ids))
    plan = dict(reference="CHCP Language AP, external to the entire shared 200-subject cohort",
                unavailable_reference="HCP S1200 MSMSulc requires authorized download",
                donors=donors, tested=tested, bundles=BUNDLES, classes=CLASS_NAMES,
                maximum_distance_mm=MAX_DIST, min_abs_group_d=MIN_D,
                min_same_sign_fraction=MIN_SUPPORT, min_component_vertices=MIN_COMPONENT,
                geometry="individual native white surfaces in verified FreeSurfer fsLR32k topology",
                files={str(p):digest(p) for p in (Path(__file__).resolve(), Path(pilot.__file__),
                                                 Path(pilot.cc_track.__file__), wb,
                                                 PREVIOUS / "protocol.json", pilot.SHARED / "folds.json")})
    path = run / "protocol.json"
    if path.exists():
        # Compare normalized JSON, including tuples serialized as lists.
        import json
        assert read(path) == json.loads(json.dumps(plan))
    else:
        save(path, plan)
    return plan


def paths(sid, hemisphere):
    root = af.RAW / sid
    name = f"{sid}.{hemisphere}"
    mni = root / "MNINonLinear"
    return dict(native=mni / "Native",
                low=mni / "fsaverage_LR32k",
                white=root / "T1w/fsaverage_LR32k" / f"{name}.white.32k_fs_LR.surf.gii",
                name=name)


def verified_surface(sid, wb):
    left = paths(sid, "L")
    native, low, name = (left[k] for k in ("native", "low", "name"))
    ref = nib.load(low / f"{name}.midthickness.32k_fs_LR.surf.gii")
    with TemporaryDirectory(prefix="slf_sphere_") as temp:
        out = Path(temp) / "resampled.surf.gii"
        subprocess.run([str(wb), "-surface-resample",
                        str(native / f"{name}.midthickness.native.surf.gii"),
                        str(native / f"{name}.sphere.reg.reg_LR.native.surf.gii"),
                        str(low / f"{name}.sphere.32k_fs_LR.surf.gii"), "BARYCENTRIC", str(out)],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        rebuilt = nib.load(out)
        assert np.array_equal(rebuilt.agg_data("triangle"), ref.agg_data("triangle"))
        maximum = float(np.linalg.norm(rebuilt.agg_data("pointset")-ref.agg_data("pointset"), axis=1).max())
        assert maximum <= .001, (sid, maximum)
    white = nib.load(left["white"])
    assert np.array_equal(white.agg_data("triangle"), ref.agg_data("triangle"))
    return maximum, white.agg_data("triangle")


def anatomy(sid):
    p = paths(sid, "L")
    def mask(atlas, accepted):
        image = nib.load(p["low"] / f"{p['name']}.{atlas}.32k_fs_LR.label.gii")
        names = image.labeltable.get_labels_as_dict()
        found = {name.replace("L_", "", 1).replace("ctx-lh-", "", 1).lower(): number
                 for number, name in names.items()}
        assert set(accepted) <= set(found), (sid, atlas, sorted(found))
        return np.isin(image.agg_data(), [found[name] for name in accepted])
    ifg = mask("aparc", ("parsopercularis", "parstriangularis"))
    pcs = mask("aparc.a2009s", ("s_precentral-inf-part", "s_precentral-sup-part"))
    smg = mask("aparc", ("supramarginal",))
    pcs &= ~ifg
    return np.column_stack((ifg, pcs, smg))


def bold_sides(sid):
    xyz = [nib.load(paths(sid, hemi)["white"]).agg_data("pointset") for hemi in "LR"]
    info = files(sid, "AP")
    im = nib.load(info["bold"])
    lookup, tr = axes(im, xyz)
    return xyz, lookup, tr, info, im


def betas(im, lookup, info, tr, vertices):
    output = np.full((len(vertices), 2), np.nan, dtype=np.float32)
    if len(vertices):
        signal, valid = pilot.read_bold(im, lookup[vertices])
        if valid.any():
            output[valid] = effects(signal[:, valid], info, tr)
    return output


def donor(sid, wb):
    error, triangles = verified_surface(sid, wb)
    xyz, lookup, tr, info, im = bold_sides(sid)
    vertex = np.flatnonzero(lookup[0] >= 0)
    output = np.full((len(xyz[0]), 2), np.nan, dtype=np.float32)
    output[vertex] = betas(im, lookup[0], info, tr, vertex)
    assert np.isfinite(output).all(1).sum() >= 25000
    return output, triangles, dict(sphere_max_mm=error, ap_sha256=digest(info["bold"]))


def reference(run, plan, wb):
    coefficients, reports, failures = [], {}, {}
    reference_triangles = None
    for sid in plan["donors"]:
        try:
            beta, triangles, record = donor(sid, wb)
            if reference_triangles is None:
                reference_triangles = triangles
            assert np.array_equal(reference_triangles, triangles)
            coefficients.append(beta)
            reports[sid] = record
        except (AssertionError, OSError, ValueError, subprocess.CalledProcessError):
            failures[sid] = traceback.format_exc()
    save(run / "reference_qc.json", dict(valid=reports, rejected=failures))
    assert len(coefficients) >= 5 and len({v["ap_sha256"] for v in reports.values()}) == len(reports)
    all_beta = np.stack(coefficients).astype(np.float64)
    usable = np.isfinite(all_beta).all(2)
    delta = all_beta[:, :, 0]-all_beta[:, :, 1]
    count = usable.sum(0)
    mean = np.divide(np.nansum(delta, axis=0), np.maximum(count, 1))
    ss = np.nansum((delta-mean)**2, axis=0)
    std = np.sqrt(ss/np.maximum(count-1, 1))
    d = np.divide(mean, std, out=np.full(len(mean), np.nan), where=std > 1e-9)
    minimum = int(np.ceil(MIN_SUPPORT*len(coefficients)))
    eligible = count >= minimum
    story = eligible & (d >= MIN_D) & ((delta > 0).sum(0) >= minimum)
    math = eligible & (d <= -MIN_D) & ((delta < 0).sum(0) >= minimum)
    story &= np.nansum(all_beta[:, :, 0], axis=0) > 0
    math &= np.nansum(all_beta[:, :, 1], axis=0) > 0
    assert not (story & math).any()
    np.savez_compressed(run / "reference_atlas.npz", triangles=reference_triangles, d=d,
                        story=story, math=math, participants=count, donor_ids=list(reports))
    save(run / "reference_summary.json", dict(valid=len(reports), rejected=len(failures),
         selected_left_vertices=[int(story.sum()),int(math.sum())],
         contrast="Story minus Math, individual beta in percentage signal change, group Cohen d"))
    return set(v["ap_sha256"] for v in reports.values())


def components(mask, tri):
    edges = np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]))
    edges = edges[mask[edges].all(1)]
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(mask),)*2)
    _, labels = connected_components(graph, directed=False)
    return mask & (np.bincount(labels)[labels] >= MIN_COMPONENT)


def bundle_path(run, sid, bundle):
    parent = PREVIOUS if bundle == BUNDLES[1] else run
    folder = parent / "subjects" / sid
    if parent == run:
        pilot.cc_track.BUNDLES = (bundle,)
        pilot.cc_track.track(run, sid)
    proof = read(folder / "tracking_complete.json")["bundles"][bundle]
    tck = folder / "tracts" / (bundle+".tck")
    assert proof["sha256"] == digest(tck)
    return tck, proof


def binned_response(beta, indices):
    values = beta[np.unique(indices)]
    values = values[np.isfinite(values).all(1)]
    if not len(values):
        return dict(vertices=0, story_psc=None, math_psc=None, delta_psc=None)
    story, math = values.mean(0, dtype=np.float64)
    return dict(vertices=len(values), story_psc=float(story), math_psc=float(math),
                delta_psc=float(story-math))


def screen(run, sid, wb, donor_hashes):
    error, triangles = verified_surface(sid, wb)
    with np.load(run / "reference_atlas.npz", allow_pickle=False) as z:
        assert np.array_equal(triangles, z["triangles"])
        story, math = z["story"], z["math"]
    xyz, lookup, tr, info, im = bold_sides(sid)
    ap_hash = digest(info["bold"])
    assert ap_hash not in donor_hashes
    anatomical = anatomy(sid) & (lookup[0] >= 0)[:, None]
    gates = np.column_stack([components(m, triangles) for m in
                            (anatomical[:,0]&story, anatomical[:,1]&math,
                             anatomical[:,2]&story, anatomical[:,2]&math)])
    assert (gates.sum(1) <= 1).all()
    vertices = np.flatnonzero(lookup[0] >= 0)
    tree = cKDTree(xyz[0][vertices])
    field = np.full((len(xyz[0]), 2), np.nan, dtype=np.float32)
    covered = np.flatnonzero(gates.any(1))
    field[covered] = betas(im, lookup[0], info, tr, covered)
    report = dict(subject=sid, sphere_max_mm=error, ap_sha256=ap_hash,
                  gate_vertices=gates.sum(0).tolist(),
                  gate_response=[binned_response(field, np.flatnonzero(m)) for m in gates.T],
                  bundles={})
    feat = {}
    for bundle in BUNDLES:
        path, proof = bundle_path(run, sid, bundle)
        lines = nib.streamlines.load(path, lazy_load=True).streamlines
        ends = np.asarray([[line[0],line[-1]] for line in lines])
        assert ends.shape == (proof["count"], 2, 3)
        distance, local = tree.query(ends)
        ids = vertices[local]
        valid = distance <= MAX_DIST
        frontal = gates[ids, :2] & valid[:, :, None]
        parietal = gates[ids, 2:] & valid[:, :, None]
        anatomy_hit = anatomical[ids] & valid[:, :, None]
        def match(f, t):
            return (f[:,0] & t[:,1]) | (f[:,1] & t[:,0])
        semantic = np.column_stack((match(frontal[:,:,0],parietal[:,:,0]),
                                    match(frontal[:,:,1],parietal[:,:,1])))
        semantic &= (semantic.sum(1) == 1)[:, None]
        eligible = semantic & np.isfinite(field[ids]).all((1,2))[:, None]
        rows, y = np.nonzero(eligible)
        first_frontal = frontal[rows,0,y]
        oriented = ids[rows[:,None],np.stack((~first_frontal,first_frontal),axis=1).astype(int)]
        feat.update({bundle+"_rows": rows, bundle+"_labels": y, bundle+"_vertices": oriented})
        report["bundles"][bundle] = dict(
            tracks=len(ends), track_sha256=proof["sha256"],
            anatomical_pairs=[int(match(anatomy_hit[:,:,j],anatomy_hit[:,:,2]).sum()) for j in range(2)],
            functional_frontal_hits=frontal.any(1).sum(0).tolist(),
            functional_parietal_hits=parietal.any(1).sum(0).tolist(),
            functional_pairs=semantic.sum(0).tolist(),
            mixed_pairs=[int(match(frontal[:,:,i],parietal[:,:,1-i]).sum()) for i in range(2)],
            usable_pairs=eligible.sum(0).tolist(),
            by_class_response=[dict(frontal=binned_response(field,oriented[y==k,0]),
                                    parietal=binned_response(field,oriented[y==k,1])) for k in range(2)])
    folder = run / "subjects" / sid
    np.savez_compressed(folder / "paired_endpoints.npz", **feat)
    save(folder / "screen.json", report)
    return report


def aggregate(records):
    totals = {}
    for bundle in BUNDLES:
        rows = [r["bundles"][bundle] for r in records.values()]
        usable = np.asarray([r["usable_pairs"] for r in rows])
        means = []
        for k in range(2):
            result = {}
            for location in ("frontal", "parietal"):
                values = [r["by_class_response"][k][location] for r in rows
                          if r["by_class_response"][k][location]["vertices"]]
                result[location] = dict(subjects=len(values),
                    vertices=sum(v["vertices"] for v in values),
                    mean={m:float(np.mean([v[m] for v in values])) if values else None
                          for m in ("story_psc","math_psc","delta_psc")},
                    subjects_story_gt_math=sum(v["delta_psc"] > 0 for v in values))
            means.append(result)
        totals[bundle] = dict(counts={k:np.sum([r[k] for r in rows],axis=0).tolist() for k in (
            "anatomical_pairs","functional_frontal_hits","functional_parietal_hits",
            "functional_pairs","mixed_pairs","usable_pairs")}, subjects_per_class=(usable>0).sum(0).tolist(),
            subjects_both=int((usable>0).all(1).sum()),
            subjects_both_at_least_20=int((usable>=20).all(1).sum()),
            response=means)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workbench", type=Path, required=True)
    args = parser.parse_args()
    run, wb = args.run.resolve(), args.workbench.resolve()
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / "ALL_SCREENING_COMPLETE.json").exists():
            return
        try:
            status(run, "reference")
            plan = configure(run, wb)
            save(run / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()), gpus=0))
            donor_hashes = reference(run, plan, wb)
            records, failed = {}, {}
            with ProcessPoolExecutor(max_workers=WORKERS) as pool:
                futures = {pool.submit(screen, run, sid, wb, donor_hashes):sid for sid in plan["tested"]}
                for job in as_completed(futures):
                    sid = futures[job]
                    try:
                        records[sid] = job.result()
                    except Exception:
                        failed[sid] = traceback.format_exc()
                        print(failed[sid], flush=True)
                    status(run, "screening", passed=len(records), failed=len(failed), total=len(futures))
            result = dict(complete=not failed, reference=read(run / "reference_summary.json"),
                          classes=CLASS_NAMES, gate_order=["IFG Story","PCS Math","SMG Story","SMG Math"],
                          records=records, failed=failed, training_launched=False)
            if records:
                result["totals"] = aggregate(records)
            summary = run / "summary.json"
            save(summary, result)
            if not failed:
                save(run / "ALL_SCREENING_COMPLETE.json",dict(complete=True, summary_sha256=digest(summary)))
            status(run, "complete" if not failed else "completed_with_errors", passed=len(records), failed=len(failed))
        except Exception:
            status(run, "failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
