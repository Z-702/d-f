"""Prepare all 200 matched-area HCP labels, then run the existing AF Evidence benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import sys
import traceback

from compare_atlases import BASELINE, MSM, ROOT, data, hcp, ho, matched_area, prepare_registration
import nibabel as nib
import numpy as np

HO = ROOT / "chcp_af_ho200_accuracy_gate_20261203"
sys.path.insert(0, str(HO / "code"))
import run_ho_gate as core

SCRIPT = Path(__file__).resolve()
TRAINER = Path(core.__file__).resolve()
CPU_WORKERS = 8


def configure(run, entry):
    source = BASELINE / "protocol.json"
    plan = ho.read(source)
    marker = ho.read(BASELINE / "ALL_5_FOLDS_COMPLETE.json")
    assert marker["complete"] and marker["binding"] == ho.digest(source)
    assert ho.digest(BASELINE / "comparison_summary.json") == marker["summary_sha256"]
    ids = plan["subjects"]
    assert len(ids) == len(set(ids)) == 200
    assert sorted(s for fold in plan["folds"] for s in fold["test"]) == sorted(ids)
    for fold in plan["folds"]:
        assert [len(fold[k]) for k in core.ROLES] == [128, 24, 8, 40]
        assert len(set().union(*(fold[k] for k in core.ROLES))) == 200
    assert plan["threshold"] == 25 and plan["lana_broca_threshold"] == plan["lana_pstg_threshold"] == .20
    assert plan["gpus"] == [1, 2] and plan["max_concurrent_workers"] == 2
    hcp_plan = ho.read(MSM / "protocol.json")
    atlas = hcp_plan["atlas"]
    assert atlas["registration"] == "MSMSulc"
    assert ho.digest(run / "atlas" / hcp.MAP) == atlas["source_sha256"]
    assert ho.digest(run / "atlas" / hcp.SPHERE) == atlas["sphere_sha256"]
    assert ho.digest(run / "atlas/MSMSulcStrainFinalconf") == hcp_plan["config_sha256"]
    assert ho.digest(run / "bin/msm_ubuntu_v3") == hcp_plan["msm_sha256"]
    contrast = int(atlas["columns"][2])
    assert nib.load(run / "atlas" / hcp.MAP).header.get_axis(0).name[contrast] == "tfMRI_LANGUAGE_STORY-MATH"
    plan.update(
        label_definition="Within each CHCP native HO25 Broca/pSTG mask, rank valid HCP Story−Math "
                         "effects and select the area closest to native HO25 intersect LanA20.",
        primary="Real-BOLD Gate versus dMRI Accuracy on matched HCP labels",
        secondary=["original Evidence and Zero-BOLD paired controls", "Broca and pSTG Accuracy and F1"],
        hcp_atlas=atlas, hcp_contrast_index=contrast, cpu_preprocessing_workers=CPU_WORKERS,
        input_hashes={str(p): ho.digest(p) for p in (
            entry, SCRIPT.with_name("compare_atlases.py"), TRAINER, Path(hcp.__file__), source,
            BASELINE / "HO_INPUTS_200_COMPLETE.json", HO / "HO_INPUTS_200_COMPLETE.json",
            run / "code/register_surface.sh", hcp.WB, ho.DK / "BOLD_200_COMPLETE.json",
            core.SOURCE / "GEOMETRY_L_200_COMPLETE.json")})
    path = run / "protocol.json"
    if path.exists():
        assert ho.read(path) == plan
    else:
        ho.save(path, plan)
    return plan, ho.digest(path)


def subject(run, sid, baseline, anatomy, bold, binding):
    output = run / "labels" / f"{sid}.npz"
    marker = output.with_suffix(".json")
    if marker.exists():
        previous = ho.read(marker)
        assert previous["binding"] == binding and previous["sha256"] == ho.digest(output)
        return previous

    if (MSM / "registrations" / sid / "registration_complete").is_file():
        field, valid, quality = prepare_registration(run, sid)
    else:
        _, _, _, quality = hcp.transform(run, sid)
        folder = run / "registrations" / sid
        field = data(folder / "hcp_on_native.shape.gii")[2]
        valid = data(folder / "hcp_on_native_valid.shape.gii") > 0
    white, faces = ho.surf(ho.RAW / sid / "T1w/Native" / f"{sid}.L.white.native.surf.gii")
    assert field.shape == valid.shape == (len(white),)
    assert np.isfinite(field[valid]).all()
    area = ho.tissue_area(white, faces)
    base_path = BASELINE / "labels" / f"{sid}.npz"
    ho_path = HO / "labels" / f"{sid}.npz"
    endpoints_path = ho.DK / "anatomy" / sid / "L/labels.npz"
    assert ho.digest(base_path) == baseline["sha256"]
    assert ho.digest(ho_path) == anatomy["sha256"]
    assert ho.digest(endpoints_path) == bold["anatomy_sha256"]["L"]
    with np.load(base_path) as old, np.load(ho_path) as boundary, np.load(endpoints_path) as inputs:
        rows = old["rows"]
        assert np.array_equal(rows, boundary["rows"]) and np.array_equal(rows, inputs["source_streamline"][rows])
        side = inputs["frontal_side"][rows]
        assert np.isin(side, [0, 1]).all() and (inputs["endpoint_distance_mm"][rows] <= 3).all()
        vertices = np.take_along_axis(inputs["vertex"][rows], np.c_[side, 1-side], axis=1)
        masks, qc = [], {}
        for name in ("broca_native", "pstg_native"):
            base, lana = boundary[name], old[name]
            assert base.shape == lana.shape == (len(white),)
            assert not (lana & ~base).any()
            eligible = base & valid
            target = float(area[lana].sum())
            available = float(area[eligible].sum())
            assert target > 0 and available >= target * .98, (sid, name, target, available)
            mask = matched_area(eligible, field, area, target)
            actual = float(area[mask].sum())
            assert mask.any() and abs(actual-target)/target <= .025, (sid, name, actual, target)
            masks.append(mask)
            qc[name] = dict(target_mm2=target, matched_mm2=actual, candidate_mm2=available,
                            min_hcp_effect=float(field[mask].min()),
                            dice=float(2*area[mask & lana].sum()/(actual+target)))
        truth = masks[0][vertices[:, 0]].astype(np.int8) + 2*masks[1][vertices[:, 1]]
        baseline_counts = np.bincount(old["labels"], minlength=4).tolist()
    temp = output.with_suffix(".tmp.npz")
    np.savez_compressed(temp, rows=rows, labels=truth, broca_native=masks[0], pstg_native=masks[1])
    temp.replace(output)
    record = dict(subject=sid, binding=binding, sha256=ho.digest(output), rows=len(rows),
                  counts=np.bincount(truth, minlength=4).tolist(), baseline_counts=baseline_counts,
                  area_qc=qc, registration=quality)
    ho.save(marker, record)
    return record


def prepare(run, plan, binding, status):
    done_path = run / "HO_INPUTS_200_COMPLETE.json"
    ids = plan["subjects"]
    if done_path.exists():
        record = ho.read(done_path)
        assert record["complete"] and record["binding"] == binding and record["rows"] == 1018287
        assert set(record["subjects"]) == set(ids)
        return record
    (run / "labels").mkdir(exist_ok=True)
    old = ho.read(BASELINE / done_path.name)["subjects"]
    anatomy = ho.read(HO / done_path.name)["subjects"]
    bold = ho.read(ho.DK / "BOLD_200_COMPLETE.json")["records"]
    assert set(old) == set(anatomy) == set(bold) == set(ids)
    records, failures = {}, {}
    status(run, "preparing_HCP_atlas", prepared=0, total=200, cpu_workers=CPU_WORKERS, gpus=0)
    with ProcessPoolExecutor(max_workers=CPU_WORKERS) as pool:
        jobs = {pool.submit(subject, run, s, old[s], anatomy[s], bold[s], binding):s for s in ids}
        for finished in as_completed(jobs):
            sid = jobs[finished]
            try:
                records[sid] = finished.result()
                print(f"HCP verified {sid} ({len(records)}/200)", flush=True)
            except Exception:
                failures[sid] = traceback.format_exc()
                ho.save(run / "preprocessing_failures.json", failures)
                print(failures[sid], flush=True)
            status(run, "preparing_HCP_atlas", prepared=len(records), total=200,
                   failed=len(failures), cpu_workers=CPU_WORKERS, gpus=0)
    if failures:
        raise RuntimeError(f"Failed anatomical quality checks for {sorted(failures)}")
    assert set(records) == set(ids)
    counts = np.sum([a["counts"] for a in records.values()], axis=0).tolist()
    baseline_counts = np.sum([a["baseline_counts"] for a in records.values()], axis=0).tolist()
    assert sum(counts) == sum(baseline_counts) == 1018287
    for fold in plan["folds"]:
        for role in core.ROLES:
            assert min(np.sum([records[s]["counts"] for s in fold[role]], axis=0)) > 0
    record = dict(complete=True, binding=binding, count=200, subjects=records, counts=counts,
                  baseline_counts=baseline_counts, rows=sum(counts), broca_hits=counts[1]+counts[3],
                  pstg_hits=counts[2]+counts[3])
    ho.save(done_path, record)
    status(run, "HCP_atlas_complete", prepared=200, counts=counts)
    return record


def preflight(run, sid):
    plan, binding = configure(run, SCRIPT)
    assert sid in plan["subjects"]
    (run / "labels").mkdir(exist_ok=True)
    options = [ho.read(p)["subjects"][sid] for p in
               (BASELINE / "HO_INPUTS_200_COMPLETE.json", HO / "HO_INPUTS_200_COMPLETE.json")]
    bold = ho.read(ho.DK / "BOLD_200_COMPLETE.json")["records"][sid]
    print(subject(run, sid, *options, bold, binding), flush=True)


if __name__ == "__main__":
    os.environ["LD_LIBRARY_PATH"] = hcp.WB_ENV["LD_LIBRARY_PATH"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--worker", nargs=2)
    parser.add_argument("--preflight")
    args = parser.parse_args()
    core.configure, core.prepare, core.__file__ = configure, prepare, str(SCRIPT)
    run = args.run.resolve()
    if args.worker:
        core.work(run, int(args.worker[0]), args.worker[1])
    else:
        with (run / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                if args.preflight:
                    preflight(run, args.preflight)
                else:
                    core.controller(run)
            except Exception:
                core.status(run, "failed", error=traceback.format_exc())
                raise
