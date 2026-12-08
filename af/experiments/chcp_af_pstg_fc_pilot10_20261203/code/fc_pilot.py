"""Evaluate static and track-weighted temporal FC on the matched ten-person pSTG pilot."""

import argparse
import fcntl
import sys
from pathlib import Path

ROOT = Path("/data01/zixi/ISBI/result")
PILOT = ROOT / "chcp_af_pstg_task_encoder_pilot10_20261203"
COUPLING = ROOT / "chcp_af_language_coupling_20261121"
sys.path[:0] = [str(PILOT / "code"), str(COUPLING / "code")]
from task_encoder import BATCH, DK, EPOCHS, GEOMETRY, BinaryEvidence, digest, inputs, metrics, read, save
from language_coupling import MOTION_LIMIT, UPSAMPLE, af, task_design

import nibabel as nib
import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch import nn
from torch.nn import functional as F

WINDOW_SECONDS = 30
STEP_SECONDS = 5
LAG_SECONDS = 4
ARMS = ("wave_only", "static_task_fc", "endpoint_dynamic_fc", "track_weighted_dynamic_fc")


def standardized(y):
    x = y - y.mean(0)
    scale = np.linalg.norm(x, axis=0)
    assert np.isfinite(scale).all() and (scale > 1e-8).all()
    return x / scale


def pair_fc(residual, pairs, mask):
    x = standardized(residual[mask])
    a, b = pairs.T
    r = (x[:, a] * x[:, b]).sum(0)
    return np.arctanh(r.clip(-.999, .999))


def frame_windows(n, tr, clean):
    width, step = round(WINDOW_SECONDS/tr), round(STEP_SECONDS/tr)
    windows = []
    for start in range(0, n - width + 1, step):
        window = np.arange(start, start + width)
        good = window[clean[window]]
        if len(good) >= .75 * width:
            windows.append(good)
    assert len(windows) >= 10
    return windows


def condition_masks(boxes, tr, clean):
    frames = np.arange(len(clean)) - round(LAG_SECONDS/tr)
    shifted = boxes[np.maximum(frames, 0)*UPSAMPLE] > 0
    both = shifted.sum(1) > 1
    masks = [(frames >= 0) & ~both & clean & shifted[:, i] for i in (0, 1)]
    assert min(m.sum() for m in masks) >= 20
    return masks


def temporal_stats(series):
    p10, p90 = np.quantile(series, [.10, .90], axis=1)
    flips = np.mean(np.signbit(series[:, :-1]) != np.signbit(series[:, 1:]), axis=1)
    return np.column_stack((series.mean(1), series.std(1), p90-p10, flips))


def track_weighted(geometry, series):
    # Each tract contributes once to every occupied voxel in a 2 mm MNI grid.
    n, points, _ = geometry.shape
    voxels = np.floor(geometry.reshape(-1, 3) / 2.0 + .5).astype(np.int32)
    coords, vox = np.unique(voxels, axis=0, return_inverse=True)
    ids = np.unique(np.column_stack((np.repeat(np.arange(n), points), vox)), axis=0)
    occupancy = csr_matrix((np.ones(len(ids), dtype=np.float32), (ids[:, 0], ids[:, 1])),
                           shape=(n, len(coords)))
    voxel_curves = (occupancy.T @ series) / np.asarray(occupancy.sum(0)).ravel()[:, None]
    track_curves = (occupancy @ voxel_curves) / np.asarray(occupancy.sum(1))
    return track_curves, coords, voxel_curves


def fc_subject(run, sid, geometry_records):
    with np.load(DK / "bold" / sid / "L.npz", allow_pickle=False) as a:
        columns, pairs, rows = a["vertex_col"], a["wave_index"].astype(np.int64), a["rows"]
    fmri, motion, events, missing = af.language_input(sid)
    assert not missing
    img = nib.load(fmri)
    time, brain = [img.header.get_axis(i) for i in (0, 1)]
    assert np.all(brain.name[columns] == "CIFTI_STRUCTURE_CORTEX_LEFT")
    tr = float(time.step)
    ts = np.asanyarray(img.dataobj)[:, columns].astype(np.float64)
    n = len(ts)
    assert n in (320, 321) and np.isfinite(ts).all() and (ts.std(0) > 1e-8).all()
    del img
    fd = np.loadtxt(motion.parent / "Movement_RelativeRMS.txt", ndmin=1)
    clean = fd <= MOTION_LIMIT
    assert len(fd) == n and np.isfinite(fd).all() and clean.mean() >= .8
    mov = np.loadtxt(motion, ndmin=2)
    mov = mov - mov[clean].mean(0)
    good = mov[clean].std(0) > 1e-8
    mov = mov[:, good] / mov[clean][:, good].std(0)
    events_dict = {e.stem: e for e in events}
    boxes, hrf, tasks, derivative, event_info = task_design(n, tr, events_dict)
    dct = np.cos(np.pi * (np.arange(n)[:, None] + .5) * np.arange(1, int(2*n*tr/128)+1)/n)
    design = np.column_stack((tasks, derivative, mov, np.ones(n), np.linspace(-1, 1, n), dct))
    coef = np.linalg.lstsq(design[clean], ts[clean], rcond=None)[0]
    residual = ts - design @ coef
    unique, inv = np.unique(pairs, axis=0, return_inverse=True)
    story, math = condition_masks(boxes, tr, clean)
    z_all = pair_fc(residual, unique, clean)
    z_story = pair_fc(residual, unique, story)
    z_math = pair_fc(residual, unique, math)
    static = np.column_stack((z_all, z_story, z_math, z_story - z_math))[inv]
    windows = frame_windows(n, tr, clean)
    series = np.column_stack([pair_fc(residual, unique, w) for w in windows])[inv].astype(np.float32)
    path = GEOMETRY / "geometry" / sid / "L.npz"
    assert digest(path) == geometry_records[sid]["sha256"]
    with np.load(path, allow_pickle=False) as geo:
        assert np.array_equal(rows, geo["rows"])
        geometry = geo["geometry"]
        sampled = geometry[geo["query"] % len(geometry)]
    weighted, voxels, voxel_series = track_weighted(sampled, series)
    pack = np.stack((np.zeros_like(static), static, temporal_stats(series), temporal_stats(weighted)))
    assert pack.shape == (len(ARMS), len(rows), 4) and np.isfinite(pack).all()
    out = run / "features" / f"{sid}.npz"
    temp = out.with_suffix(".tmp.npz")
    np.savez_compressed(temp, rows=rows, fc=pack.astype(np.float32), voxel_index_2mm=voxels,
                        voxel_series=voxel_series.astype(np.float32), window_range=np.asarray(
                            [[int(w[0]), int(w[-1])] for w in windows]))
    temp.replace(out)
    return pack, dict(subject=sid, rows=len(rows), unique_pairs=len(unique),
                      valid_frames=int(clean.sum()), story_frames=int(story.sum()),
                      math_frames=int(math.sum()), windows=len(windows), voxels=len(voxels),
                      sha256=digest(out))


class ConnectivityEvidence(BinaryEvidence):
    def __init__(self):
        super().__init__(False)
        self.connection = nn.Linear(4, 2, bias=False)
        nn.init.zeros_(self.connection.weight)

    def forward(self, base, xyz, wave, fc):
        x = wave.reshape(-1, 1, 36)
        response = F.adaptive_avg_pool1d(self.conv(x), 2).transpose(1, 2).reshape(-1, 32)
        logits = self.head(torch.cat((self.xyz(xyz), response), dim=1))
        evidence = F.softplus(logits + self.connection(fc))
        alpha = 1 + evidence
        log = alpha.log()
        centered = log - log.mean(dim=1, keepdim=True)
        total = evidence.sum(dim=1, keepdim=True)
        gate = total / (total + 2 * self.prior.exp().clamp(.1, 100.))
        return base + 2 * gate * torch.tanh(centered / 2), alpha


def fit(base, xyz, wave, signals, y, train, held, seed):
    mean = signals[train].mean(0)
    scale = signals[train].std(0, unbiased=False).clamp_min(1e-6)
    signals = (signals-mean)/scale
    torch.manual_seed(seed)
    model = ConnectivityEvidence()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        for idx in train[torch.randperm(len(train), generator=gen)].split(BATCH):
            opt.zero_grad(set_to_none=True)
            logits, alpha = model(base[idx], xyz[idx], wave[idx], signals[idx])
            right = alpha.gather(1, y[idx, None]).squeeze(1)
            aux = (torch.digamma(alpha.sum(1)) - torch.digamma(right)
                   + .01*(alpha.sum(1) - right - 1)).mean()
            loss = F.cross_entropy(logits, y[idx]) + .1*aux
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(base[i], xyz[i], wave[i], signals[i])[0].softmax(1)[:, 1]
                          for i in held.split(4096)]).numpy()


def main(run):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ids, base, xyz, wave, y, groups, source_hash = inputs()
    first = read(PILOT / "protocol.json")
    previous = read(PILOT / "comparison_summary.json")
    assert previous["complete"] and ids == first["subjects"] and source_hash == first["source_prediction_sha256"]
    run.joinpath("features").mkdir(exist_ok=True)
    protocol = dict(subjects=ids, rows=len(y), positive_rows=int(y.sum()), gpus=0, epochs=EPOCHS,
                    source_prediction_sha256=source_hash, window_seconds=WINDOW_SECONDS,
                    step_seconds=STEP_SECONDS, condition_lag_seconds=LAG_SECONDS, arms=list(ARMS),
                    voxel_size_mm=2, code_sha256=digest(Path(__file__)))
    save(run / "protocol.json", protocol)
    geometry = read(GEOMETRY / "GEOMETRY_L_200_COMPLETE.json")["subjects"]
    features, qc = [], []
    for sid in ids:
        pack, proof = fc_subject(run, sid, geometry)
        features.append(pack)
        qc.append(proof)
        print("prepared", len(qc), "/", len(ids), proof, flush=True)
    signals = torch.from_numpy(np.concatenate(features, axis=1).astype(np.float32))
    assert signals.shape == (len(ARMS), len(y), 4)
    result = dict(complete=False, protocol=protocol, qc=qc, folds=[])
    for fold, test in enumerate(np.array_split(np.arange(10), 5), 1):
        mask = np.isin(groups, test)
        train, held = [torch.from_numpy(np.flatnonzero(m)) for m in (~mask, mask)]
        ids_test = [ids[i] for i in test]
        assert ids_test == previous["folds"][fold-1]["held"]
        target = y[held].numpy()
        models = dict(dmri=metrics(target, base[held].softmax(1)[:, 1].numpy()))
        for mode, signal in zip(ARMS, signals):
            probability = fit(base, xyz, wave, signal, y, train, held, 42+fold)
            models[mode] = metrics(target, probability)
        assert models["dmri"] == previous["folds"][fold-1]["models"]["dmri"]
        result["folds"].append(dict(fold=fold, held=ids_test, models=models))
        save(run / "comparison_summary.json", result)
        print("fold", fold, models, flush=True)
    result["summary"] = {}
    for mode in ("dmri", *ARMS):
        items = [f["models"][mode] for f in result["folds"]]
        result["summary"][mode] = {
            k: (sum(x[k] for x in items) if k in ("tn", "fp", "fn", "tp")
                else dict(mean=float(np.mean([x[k] for x in items])),
                          sd=float(np.std([x[k] for x in items], ddof=1))))
            for k in items[0]}
    result["complete"] = True
    path = run / "comparison_summary.json"
    save(path, result)
    save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, summary_sha256=digest(path)))
    print(result["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.run)
