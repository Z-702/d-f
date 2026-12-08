"""Compare native-surface BOLD neighborhoods for frozen DK AF proposals."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import nibabel as nib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path("/data01/zixi/ISBI/result")
DK = ROOT / "chcp_af_dk200_bold4_20261129"
GATE = ROOT / "chcp_af_dk200_accuracy_gate_20261130"
sys.path.insert(0, str(DK / "code"))
from dk_bold import AF, LANG, RAW, digest, read, save
from run_dk200 import status

RADII = (3, 5, 7)
ARMS = ("vertex", *(str(r) for r in RADII))
ENDS = ("Broca", "pSTG")


def mesh_graph(surface, valid):
    points = surface.agg_data("pointset")
    faces = surface.agg_data("triangle")
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[valid[edges].all(axis=1)]
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    assert (lengths > 0).all()
    a, b = edges.T
    return csr_matrix((np.tile(lengths, 2), (np.r_[a, b], np.r_[b, a])),
                      shape=(len(points), len(points)))


def local_features(graph, centers, contrast):
    data = np.empty((len(centers), len(RADII), 4), dtype=np.float32)
    counts = np.empty((len(centers), len(RADII)), dtype=np.int16)
    for start in range(0, len(centers), 64):
        subset = centers[start:start + 64]
        distances = dijkstra(graph, directed=False, indices=subset, limit=max(RADII))
        for index, dist in enumerate(distances, start):
            for arm, radius in enumerate(RADII):
                values = contrast[dist <= radius]
                assert len(values) and np.isfinite(values).all()
                counts[index, arm] = len(values)
                data[index, arm] = (values.mean(), values.max(), values.std(), (values > 0).mean())
    assert (np.diff(counts, axis=1) >= 0).all()
    return data, counts


def subject(run, sid, proof, binding):
    output = run / "features" / f"{sid}.npz"
    marker = output.with_suffix(".json")
    if marker.is_file():
        old = read(marker)
        assert old["binding"] == binding and old["sha256"] == digest(output)
        return old
    prior = DK / "bold" / sid / "L.npz"
    assert digest(prior) == proof["sides"]["L"]["sha256"]
    with np.load(prior, allow_pickle=False) as a:
        cols = a["vertex_col"]
        wave = a["waveforms"]
        pair = a["wave_index"]
        rows = a["rows"]
        labels = a["labels"]
    fmri, motion, events, missing = AF.language_input(sid)
    assert not missing
    surface = RAW / sid / "T1w/fsaverage_LR32k" / f"{sid}.L.midthickness.32k_fs_LR.surf.gii"
    match = RAW / sid / "MNINonLinear/fsaverage_LR32k" / surface.name
    files = (fmri, motion, *events, surface, match)
    signatures = LANG.cst.input_signatures(files)
    for path in (fmri, motion, *events, match):
        assert signatures[str(path)] == proof["signatures"][str(path)]
    mesh, mni = nib.load(surface), nib.load(match)
    assert np.array_equal(mesh.agg_data("triangle"), mni.agg_data("triangle"))
    img = nib.load(fmri)
    time, brain = [img.header.get_axis(i) for i in (0, 1)]
    left = "CIFTI_STRUCTURE_CORTEX_LEFT"
    left_cols = np.flatnonzero(brain.name == left)
    assert np.isin(cols, left_cols).all()
    assert len(mesh.agg_data("pointset")) == brain.nvertices[left]
    times, good = LANG.read_bold(img, left_cols)
    profile, valid, windows = AF.condition_profiles(times, np.loadtxt(motion, ndmin=2), events, time.step)
    good &= valid & np.isfinite(profile).all((1, 2)) & (profile.std(2) > 1e-8).all(1)
    order = [AF.CONDITIONS.index(k) for k in ("story", "math")]
    profile = profile[:, order, :]
    lookup = np.searchsorted(left_cols, cols)
    assert good[lookup].all() and windows == proof["event_windows"]
    np.testing.assert_allclose(profile[lookup].reshape(-1, 36), wave, atol=3e-5, rtol=1e-4)
    center = brain.vertex[cols]
    represented = brain.vertex[left_cols[good]]
    good_mesh = np.zeros(brain.nvertices[left], dtype=bool)
    good_mesh[represented] = True
    contrast = np.full(len(good_mesh), np.nan)
    means = profile[good].mean(axis=2, dtype=np.float64)
    contrast[represented] = means[:, 0] - means[:, 1]
    local, counts = local_features(mesh_graph(mesh, good_mesh), center, contrast)
    assert LANG.cst.input_signatures(files) == signatures
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, rows=rows, labels=labels, pair=pair, wave=wave,
                        local=local, counts=counts)
    temporary.replace(output)
    record = dict(subject=sid, binding=binding, rows=len(rows), sha256=digest(output),
                  vertices=len(center), counts_median=np.median(counts, axis=0).tolist())
    save(marker, record)
    return record


def support(train, wave, features, indices, target, arm):
    observed, counts = np.unique(np.column_stack((indices[train], target[train])),
                                 axis=0, return_counts=True)
    x = wave if arm == 0 else np.column_stack((wave, features[:, arm - 1]))
    fit = x[observed[:, 0]]
    scale = StandardScaler().fit(fit, sample_weight=counts)
    model = LogisticRegression(C=1., max_iter=300).fit(
        scale.transform(fit), observed[:, 1], sample_weight=counts)
    assert np.array_equal(model.classes_, [0, 1])
    return model.predict_proba(scale.transform(x))[:, 1]


def score_proposals(label, old, new, probability):
    changed = old != new
    correct = new[changed] == label[changed]
    score = (new[changed].astype(int) - old[changed].astype(int)) * (2 * probability[changed] - 1)
    budget = int(.20 * len(score))
    chosen = np.argsort(-score, kind="stable")[:budget]
    fixed = int(correct[chosen].sum())
    return dict(n_candidates=len(score), auc=float(roc_auc_score(correct, score)),
                accepted_top20=budget, corrected=fixed, harmed=budget - fixed, net=2*fixed - budget)


def analyze(run, plan, baseline):
    raw, pair, y, groups, rows, coverage = [], [], [], [], [], []
    offset = 0
    for index, sid in enumerate(plan["subjects"]):
        path = run / "features" / f"{sid}.npz"
        with np.load(path, allow_pickle=False) as a:
            wave = a["wave"]
            raw.append((wave, a["local"]))
            pair.append(a["pair"] + offset)
            y.append(a["labels"])
            groups.append(np.full(len(y[-1]), index, dtype=np.int32))
            rows.append(a["rows"])
            coverage.append(a["counts"])
        offset += len(wave)
    wave, local = map(np.concatenate, zip(*raw))
    pair, y, groups, rows = map(np.concatenate, (pair, y, groups, rows))
    assert len(y) == baseline["n_rows"]
    indices = {sid: i for i, sid in enumerate(plan["subjects"])}
    result = dict(complete=False, vertices=len(wave), radius_mm=list(RADII),
                  median_vertices_per_neighborhood=np.median(np.concatenate(coverage), axis=0).tolist(),
                  folds=[])
    for fold in plan["folds"]:
        n = fold["fold"]
        held = np.isin(groups, [indices[s] for s in fold["test"]])
        train = np.isin(groups, [indices[s] for s in fold["train"]])
        assert len(np.unique(groups[train])) == 128 and len(np.unique(groups[held])) == 40
        source_fold = next(a for a in baseline["folds"] if a["fold"] == n)
        path = GATE / f"fold_{n}/held_out.npz"
        assert digest(path) == source_fold["prediction_sha256"]
        with np.load(path, allow_pickle=False) as a:
            assert np.array_equal(a["subject"], groups[held])
            assert np.array_equal(a["rows"], rows[held]) and np.array_equal(a["labels"], y[held])
            baseline_class = a["dmri"].argmax(axis=1)
            proposal_class = a["original_evidence"].argmax(axis=1)
        report = {"fold": n}
        for endpoint, name in enumerate(ENDS):
            bit = 1 << endpoint
            target = (y & bit) > 0
            old, new = ((a & bit) > 0 for a in (baseline_class, proposal_class))
            arms = {}
            for a, tag in enumerate(ARMS):
                prob = support(train, wave, local, pair[:, endpoint], target, a)[pair[held, endpoint]]
                arms[tag] = dict(hit_auc=float(roc_auc_score(target[held], prob)),
                                 hit_accuracy=float(accuracy_score(target[held], prob >= .5)),
                                 proposals=score_proposals(target[held], old, new, prob))
            report[name] = arms
        result["folds"].append(report)
        save(run / "comparison_summary.json", result)
        status(run, "evaluating_radii", complete_folds=len(result["folds"]))
    result["complete"] = True
    save(run / "comparison_summary.json", result)
    save(run / "ALL_5_FOLDS_COMPLETE.json",
         dict(complete=True, summary_sha256=digest(run / "comparison_summary.json")))


def main(run, preflight_only):
    gate_protocol = GATE / "protocol.json"
    gate_summary = GATE / "comparison_summary.json"
    marker = read(GATE / "ALL_5_FOLDS_COMPLETE.json")
    assert marker["complete"] and marker["summary_sha256"] == digest(gate_summary)
    plan, baseline = read(gate_protocol), read(gate_summary)
    manifest = DK / "BOLD_200_COMPLETE.json"
    known = read(manifest)
    assert known["complete"] and set(known["records"]) == set(plan["subjects"])
    assert len(plan["subjects"]) == 200
    setup = dict(radii=list(RADII), subject_count=200, gpus=0,
                 input="Mean, max, SD, positive fraction of Story−Math, appended to the same waveform",
                 mesh="5 mm is compared against 3 and 7; shortest paths on T1w 32k cortical surface edges",
                 baseline_sha256=digest(gate_summary), plan_sha256=digest(gate_protocol),
                 input_sha256=digest(manifest), code_sha256=digest(Path(__file__)))
    run.mkdir(parents=True, exist_ok=True)
    (run / "features").mkdir(exist_ok=True)
    protocol = run / "protocol.json"
    if protocol.exists():
        assert read(protocol) == setup
    else:
        save(protocol, setup)
    binding = digest(protocol)
    first = plan["subjects"][0]
    proof = subject(run, first, known["records"][first], binding)
    save(run / "PREFLIGHT.json", proof)
    if preflight_only:
        print(proof, flush=True)
        return
    count = 1
    status(run, "preparing_local_bold", prepared=count, total=200)
    with ProcessPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(subject, run, sid, known["records"][sid], binding)
                 for sid in plan["subjects"] if sid != first]
        for task in as_completed(tasks):
            task.result()
            count += 1
            if count % 10 == 0:
                status(run, "preparing_local_bold", prepared=count, total=200)
    status(run, "evaluating_radii", complete_folds=0)
    analyze(run, plan, baseline)
    status(run, "complete", complete_folds=5)


if __name__ == "__main__":
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main(args.run, args.preflight_only)
        except Exception:
            status(args.run, "failed", error=traceback.format_exc())
            raise
