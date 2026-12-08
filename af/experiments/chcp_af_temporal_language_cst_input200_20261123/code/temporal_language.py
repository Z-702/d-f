"""Apply the Broca Story/Math input and training protocol to Wernicke labels."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

ROOT = Path("/data01/zixi/ISBI/result")
SOURCE = ROOT / "chcp_af_temporal_cst_input200_20261123"
BROCA_LANGUAGE = ROOT / "chcp_af_frontal_language_cst_input200_20261123"
BROCA_GEOMETRY = ROOT / "chcp_af_frontal_cst_input200_20261123"
for dependency in (SOURCE, BROCA_LANGUAGE, BROCA_GEOMETRY):
    sys.path.insert(0, str(dependency / "code"))

import temporal_cst_input as temporal
import frontal_language as language
import continue_geometry_only as geometry
from frontal_cst_input import bilateral, digest, read, save

RUN = ROOT / "chcp_af_temporal_language_cst_input200_20261123"

# These bindings apply only to this executable. Both original jobs keep their
# pinned Python files, settings, and protocol hashes.
language.SOURCE = SOURCE
language.cst = SimpleNamespace(GROUP=temporal.GROUP, input_signatures=temporal.cst.input_signatures)
geometry.RUN = SOURCE
geometry.cst = SimpleNamespace(GROUP=temporal.GROUP)


def source_config():
    protocol = SOURCE / "protocol.json"
    manifest = SOURCE / "inputs_verified.json"
    config, binding, _, _ = temporal.configure(SOURCE)
    proof = read(manifest)
    assert proof["complete"] and proof["binding"] == binding == digest(protocol)
    ids = config["subjects"]
    assert len(ids) == len(set(ids)) == 200 and set(ids) == set(proof["records"])
    geometry_binding = binding + "/" + digest(manifest) + "/" + temporal.GROUP + "/dmri"
    return config, proof, geometry_binding


def language_config():
    original, proof, geometry_binding = source_config()
    broca = BROCA_LANGUAGE / "protocol.json"
    reference = read(broca)
    assert reference["subjects"] == original["subjects"] and reference["folds"] == original["folds"]
    assert reference["batch_size"] == original["batch_size"]
    assert reference["models"] == {arm: language.EPOCHS for arm in language.ARMS}
    assert all(digest(Path(p)) == sha for p, sha in reference["code_sha256"].items())
    plan = {k: reference[k] for k in ("bold", "models", "batch_size", "workers", "gpus")}
    plan.update({k: original[k] for k in ("subjects", "folds", "labels", "geometry", "endpoints", "neighbors")})
    plan.update(frozen_geometry="same Wernicke fold's verified dMRI epoch 30",
                rows="existing Wernicke rows with valid Story and Math at both endpoints",
                source_sha256={str(p): digest(p) for p in (SOURCE / "protocol.json",
                                                           SOURCE / "inputs_verified.json", broca)},
                code_sha256={str(p): digest(p) for p in (Path(__file__).resolve(),
                                                        Path(language.__file__).resolve())})
    path = RUN / "protocol.json"
    if path.exists():
        assert read(path) == plan
    else:
        save(path, plan)
    return plan, digest(path), geometry_binding, proof["records"]


def motor_artifacts():
    artifacts = geometry.cleanup_candidates()
    complete = SOURCE / "ALL_5_FOLDS_COMPLETE.json"
    if complete.exists():
        assert not complete.is_symlink() and complete.is_file()
        artifacts.append(complete)
    return artifacts


def retire_motor(prior, protocol_binding):
    marker = SOURCE / geometry.RECORD
    if marker.exists():
        report = read(marker)
        assert report["protocol_sha256"] == protocol_binding
    else:
        report = dict(state="planned", protocol_sha256=protocol_binding, original_launch=prior,
                      requested_scope="Wernicke Motor AP and its matched 288-frame zero-BOLD comparison",
                      artifacts=[dict(path=str(p.relative_to(SOURCE)), bytes=p.stat().st_size, sha256=digest(p))
                                 for p in motor_artifacts()])
        save(marker, report)
    selected = set(motor_artifacts())
    for item in report["artifacts"]:
        path = SOURCE / item["path"]
        if path.exists():
            assert path in selected and digest(path) == item["sha256"]
            path.unlink()
    assert not motor_artifacts()
    report.update(state="complete", completed=str(datetime.now()), deleted_files=len(report["artifacts"]),
                  deleted_bytes=sum(p["bytes"] for p in report["artifacts"]))
    save(marker, report)


def continue_geometry():
    config, proof, binding = source_config()
    with (SOURCE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read(SOURCE / "launch.json")
        prior = previous.get("original_launch", previous)
        save(SOURCE / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()), gpus=0,
                                         role="geometry_only", protocol_sha256=proof["binding"],
                                         original_launch=prior))
        try:
            retire_motor(prior, proof["binding"])
            geometry.geometry_only(config, binding, proof)
        except Exception:
            bilateral.status(SOURCE, "failed", task="geometry_only", traceback=traceback.format_exc())
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--continue-geometry", action="store_true")
    args = parser.parse_args()
    if args.continue_geometry:
        continue_geometry()
        return
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, binding, geometry_binding, records = language_config()
        if args.preflight:
            language.preflight(RUN, binding, records)
            print("planned_motor_cleanup", [str(p.relative_to(SOURCE)) for p in motor_artifacts()])
            return
        test = read(RUN / "preflight.json")
        assert test["passed"] and test["binding"] == binding
        assert read(SOURCE / geometry.RECORD)["state"] == "complete"
        if (RUN / "ALL_5_FOLDS_COMPLETE.json").exists():
            return
        save(RUN / "launch.json", dict(pid=os.getpid(), started=str(datetime.now()), gpus=0, protocol_sha256=binding))
        try:
            proof = language.prepare(RUN, plan, binding, records)
            language.train(RUN, plan, binding, geometry_binding, proof)
        except Exception:
            bilateral.status(RUN, "failed", traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
