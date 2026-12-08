"""Compare HO-constrained HCP MSMSulc and LanA masks on matched CHCP subjects."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

ROOT = Path("/data01/zixi/ISBI/result")
MSM = ROOT / "chcp_slf_hcp_msmsulc_20261126"
BASELINE = ROOT / "chcp_af_ho_lana20_both_accuracy_gate_20261204"
sys.path[:0] = [str(MSM / "code"), str(ROOT / "chcp_af_ho_lana_bold_pilot5_20261203/code")]
import hcp_pairs as hcp
import ho_pilot as ho

REGIONS = ("Broca", "pSTG")
ARMS = ("HO25", "HO25_LanA20", "HO25_HCP_d05", "HO25_HCP_d02", "HO25_HCP_matched_area")
FIELDS = ("story", "math", "delta")


def data(path, key=None):
    return nib.load(path).agg_data(key)


def profile(values, weight=None):
    if not len(values):
        return dict(n=0, story=None, math=None, delta=None)
    story, math = np.average(values, axis=0, weights=weight)
    return dict(n=len(values), story=float(story), math=float(math), delta=float(story-math))


def matched_area(base, field, area, target):
    candidates = np.flatnonzero(base)
    order = candidates[np.argsort(-field[candidates], kind="stable")]
    stop = np.argmin(np.abs(np.r_[0, np.cumsum(area[order])] - target))
    keep = np.zeros(len(base), dtype=bool)
    keep[order[:stop]] = True
    return keep


def prepare_registration(run, sid):
    folder = run / "registrations" / sid
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("init_sphere.surf.gii", "registered.native.surf.gii", "registration_complete"):
        original = MSM / "registrations" / sid / name
        if not (folder / name).exists():
            (folder / name).symlink_to(original)
        assert (folder / name).samefile(original)
    _, _, _, qc = hcp.transform(run, sid)
    values = np.column_stack(data(folder / "hcp_on_native.shape.gii"))
    valid = data(folder / "hcp_on_native_valid.shape.gii") > 0
    assert values.shape == (len(valid), 3)
    return values[:, 2], valid, qc


def cortical_sampling(sid, coords, fs_points, sphere, common, structures):
    # CHCP BOLD lives on its FreeSurfer-aligned fsLR sphere. Sample each
    # CIFTI vertex once from the closest valid native point on that sphere.
    _, lookup, tr, info, image = hcp.pairs.bold_sides(sid)
    lookup = lookup[0]
    native = np.flatnonzero(common)
    vertices = np.flatnonzero(lookup >= 0)
    distance, ix = cKDTree(fs_points[native]).query(sphere[vertices])
    source = native[ix]
    mid = data(hcp.pairs.paths(sid, "L")["low"] /
               f"{sid}.L.midthickness.32k_fs_LR.surf.gii", "pointset")
    physical = np.linalg.norm(coords[source] - mid[vertices], axis=1)
    use = (distance <= 2.) & (physical <= 2.) & np.logical_or.reduce(structures)[source]
    chosen = vertices[use]
    assert len(chosen) > 0
    beta = hcp.pairs.betas(image, lookup, info, tr, chosen)
    good = np.isfinite(beta).all(axis=1)
    return (source[use][good], beta[good],
            ho.tissue_area(mid, data(hcp.pairs.paths(sid, "L")["low"] /
                                     f"{sid}.L.midthickness.32k_fs_LR.surf.gii", "triangle"))[chosen][good],
            dict(valid_cifti_vertices=int(good.sum()), selected_cifti_vertices=len(chosen),
                 coincident_native_count=int(len(np.unique(source[use][good])))))


def subject(run, sid, affine, volumes):
    field, hcp_valid, qc = prepare_registration(run, sid)
    p = hcp.pairs.paths(sid, "L")
    coords, faces = ho.surf(p["native"] / f"{sid}.L.midthickness.native.surf.gii")
    white, triangles = ho.surf(ho.RAW / sid / "T1w/Native" / f"{sid}.L.white.native.surf.gii")
    fs_points = data(p["native"] / f"{sid}.L.sphere.reg.reg_LR.native.surf.gii", "pointset")
    sphere = data(run / "atlas" / hcp.SPHERE, "pointset")
    assert coords.shape == white.shape == fs_points.shape == (len(field), 3)
    assert np.array_equal(np.sort(faces, axis=1), np.sort(triangles, axis=1))
    fs_cortex = nib.freesurfer.read_label(str(ho.RAW / sid / "T1w" / sid / "label/lh.cortex.label"))
    cortex = np.zeros(len(field), dtype=bool)
    cortex[fs_cortex] = coords[fs_cortex, 0] < 0
    area = ho.tissue_area(white, triangles)
    coordinate = nib.affines.apply_affine(np.linalg.inv(affine), coords).T
    prob = {k: map_coordinates(volumes[k], coordinate, order=1, mode="constant")
            for k in ("IFGop", "IFGtri", "pSTG")}
    anatomy = (np.maximum(prob["IFGop"], prob["IFGtri"]) >= 25, prob["pSTG"] >= 25)
    lana_path = ho.LANA / "subjects" / sid / "lh.LanA_probability.mgh"
    lana = np.asanyarray(nib.load(lana_path).dataobj).reshape(-1)
    assert len(field) == len(lana) and np.isfinite(lana).all() and np.isfinite(field[hcp_valid]).all()

    with np.load(ho.DK / "anatomy" / sid / "L/labels.npz") as a, \
         np.load(ho.DK / "bold" / sid / "L.npz") as b, \
         np.load(BASELINE / "labels" / f"{sid}.npz") as reference:
        rows = b["rows"]
        orientation = a["frontal_side"][rows]
        assert np.isin(orientation, [0, 1]).all() and (a["endpoint_distance_mm"][rows] <= 3).all()
        endpoints = np.take_along_axis(a["vertex"][rows], np.c_[orientation, 1-orientation], axis=1)
        assert np.array_equal(rows, reference["rows"])
        reference_masks = (reference["broca_native"], reference["pstg_native"])
        waves, pairs = b["waveforms"].reshape(-1, 2, 18).mean(axis=2), b["wave_index"]

    source, betas, weights, sampling = cortical_sampling(
        sid, coords, fs_points, sphere, cortex & hcp_valid, anatomy)
    report, masks = {}, {}
    for index, (region, structure) in enumerate(zip(REGIONS, anatomy)):
        base = cortex & structure
        old = base & (lana >= .2)
        assert np.array_equal(old, reference_masks[index]), (sid, region)
        verified = base & hcp_valid
        original = old & hcp_valid
        choices = (verified, original, verified & (field > .5), verified & (field >= .2),
                   matched_area(verified, field, area, area[original].sum()))
        endpoint = endpoints[:, index]
        report[region] = dict(
            ho_coverage=float(area[verified].sum()/area[base].sum()),
            lana_coverage=float(area[original].sum()/area[old].sum()),
            atlas={}, dice_area={})
        for name, keep in zip(ARMS, choices):
            cortical = keep[source]
            hit = keep[endpoint]
            endpoint_signal = waves[np.unique(pairs[hit, index])]
            report[region]["atlas"][name] = dict(
                vertices=int(keep.sum()), area_mm2=float(area[keep].sum()), fibers=int(hit.sum()),
                min_hcp_d=float(np.min(field[keep])) if keep.any() else None,
                cortical_glm=profile(betas[cortical], weights[cortical]),
                endpoint_wave=profile(endpoint_signal))
            size = area[keep | original].sum()
            report[region]["dice_area"][name] = (float(2*area[keep & original].sum() /
                                                       (area[keep].sum()+area[original].sum())) if size else None)
            masks[f"{region}_{name}"] = keep
    output = run / "subjects" / sid
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "native_masks.npz", hcp_story_minus_math=field,
                        hcp_valid=hcp_valid, lana=lana, **masks)
    details = dict(subject=sid, qc=qc, sampling=sampling, regions=report)
    ho.save(output / "result.json", details)
    return details


def paired(left, right):
    diff = np.asarray([a-b for a, b in zip(left, right) if a is not None and b is not None])
    report = dict(n=len(diff), mean=None, ci95=None, p_signflip=None)
    if len(diff) >= 2:
        rng = np.random.default_rng(20261205)
        samples = rng.choice(diff, size=(12000, len(diff)), replace=True).mean(axis=1)
        shuffled = np.fromiter((np.dot(signs, diff) for signs in itertools.product((-1, 1), repeat=len(diff))), float)
        report.update(mean=float(diff.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                      p_signflip=float(np.mean(abs(shuffled) >= abs(diff.sum())-1e-12)))
    return report


def summarize(records):
    output = {}
    for region in REGIONS:
        values = [r["regions"][region] for r in records]
        out = output[region] = {}
        for arm in ARMS:
            matches = [a["atlas"][arm] for a in values]
            result = out[arm] = dict(area_mm2_mean=float(np.mean([m["area_mm2"] for m in matches])),
                                     fibers_total=sum(m["fibers"] for m in matches),
                                     subjects_with_roi=sum(m["vertices"] > 0 for m in matches),
                                     dice_area_mean=float(np.mean([a["dice_area"][arm] for a in values])))
            for measure in ("cortical_glm", "endpoint_wave"):
                stats = [m[measure] for m in matches]
                baseline = [r["atlas"]["HO25_LanA20"][measure]["delta"] for r in values]
                effect = [m["delta"] for m in stats]
                means = {}
                for key in FIELDS:
                    usable = [m[key] for m in stats if m[key] is not None]
                    means[f"{key}_mean"] = float(np.mean(usable)) if usable else None
                result[measure] = dict(
                    subjects=sum(x is not None for x in effect),
                    vertices=sum(x["n"] for x in stats),
                    **means,
                    delta_vs_lana=paired(effect, baseline))
    return output


def main(run, preflight):
    os.environ["LD_LIBRARY_PATH"] = hcp.WB_ENV["LD_LIBRARY_PATH"]
    plan = ho.read(MSM / "protocol.json")
    ids = plan["subjects"]
    assert len(ids) == len(set(ids)) == 11
    archive = MSM / "atlas"
    if not (run / "atlas").exists():
        (run / "atlas").symlink_to(archive, target_is_directory=True)
    assert (run / "atlas").samefile(archive)
    for name, field in ((hcp.MAP, "source_sha256"), (hcp.SPHERE, "sphere_sha256")):
        assert ho.digest(run / "atlas" / name) == plan["atlas"][field]
    im = nib.load(run / "atlas" / hcp.MAP)
    label = im.header.get_axis(0).name
    assert label[plan["atlas"]["columns"][2]] == "tfMRI_LANGUAGE_STORY-MATH"
    assert ho.digest(MSM / "code/register_surface.pre_parallel.sh") == plan["command_sha256"]
    assert ho.digest(run / "atlas/MSMSulcStrainFinalconf") == plan["config_sha256"]
    affine, volumes, _ = ho.atlas()
    ho.save(run / "protocol.json", dict(subjects=ids, gpus=0, ho=25, lana=.20,
            plans=list(ARMS), source=plan["atlas"], source_axis_index=int(plan["atlas"]["columns"][2]),
            workbench_sha256=ho.digest(hcp.WB),
            registration_runner_sha256=ho.digest(run / "code/register_surface.sh"),
            cortex="Common valid left native cortex; cortical GLM on unique Language AP CIFTI vertices",
            endpoint="Original 3-mm AF endpoint set; use each BOLD vertex once within each ROI"))
    if preflight:
        subject(run, ids[0], affine, volumes)
        return
    done = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for pending in as_completed([pool.submit(subject, run, sid, affine, volumes) for sid in ids]):
            record = pending.result()
            done.append(record)
            print(f"{len(done)}/{len(ids)} {record['subject']}", flush=True)
    done.sort(key=lambda r: r["subject"])
    output = run / "comparison_summary.json"
    ho.save(output, dict(complete=True, n=len(done), results=summarize(done), subjects=done))
    ho.save(run / "ALL_11_COMPLETE.json", dict(complete=True, subjects=len(done), sha256=ho.digest(output)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--preflight", action="store_true")
    arguments = parser.parse_args()
    main(arguments.run.resolve(), arguments.preflight)
