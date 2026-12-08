"""Compare matched posterior-end BOLD encoders on a ten-subject pSTG pilot."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path("/data01/zixi/ISBI/result")
GATE = ROOT / "chcp_af_dk200_accuracy_gate_20261130"
GEOMETRY = ROOT / "chcp_af_dk200_tractcloud_evidence20plus30_20261129"
DK = ROOT / "chcp_af_dk200_bold4_20261129"
SOURCE_FOLD = 1
MODES = ("zero_bold", "concat_story_math", "separate_story_math")
EPOCHS = 3
BATCH = 256


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


class BinaryEvidence(nn.Module):
    def __init__(self, split):
        super().__init__()
        self.split = split
        self.xyz = nn.Sequential(nn.Linear(6, 16), nn.GELU())
        self.conv = nn.Sequential(nn.Conv1d(1, 12, 5, padding=2), nn.GELU(),
                                  nn.Conv1d(12, 16, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 2))
        self.prior = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, base, xyz, wave):
        if self.split:
            x = wave.reshape(-1, 1, 18)
            bold = self.conv(x).mean(-1).reshape(-1, 32)
        else:
            x = wave.reshape(-1, 1, 36)
            bold = F.adaptive_avg_pool1d(self.conv(x), 2).transpose(1, 2).reshape(-1, 32)
        e = F.softplus(self.head(torch.cat((self.xyz(xyz), bold), dim=1)))
        alpha = 1 + e
        signal = alpha.log()
        center = signal - signal.mean(dim=1, keepdim=True)
        total = e.sum(dim=1, keepdim=True)
        gate = total / (total + 2 * self.prior.exp().clamp(.1, 100.))
        return base + 2 * gate * torch.tanh(center / 2), alpha


def inputs():
    summary = GATE / "comparison_summary.json"
    assert read(GATE / "ALL_5_FOLDS_COMPLETE.json")["summary_sha256"] == digest(summary)
    review = next(x for x in read(summary)["folds"] if x["fold"] == SOURCE_FOLD)
    plan = read(GATE / "protocol.json")
    fold = next(x for x in plan["folds"] if x["fold"] == SOURCE_FOLD)
    ids = sorted(fold["test"])[:10]
    assert len(ids) == 10 and not set(ids) & (set(fold["train"]) | set(fold["calibration"]))
    geometry = read(GEOMETRY / "GEOMETRY_L_200_COMPLETE.json")["subjects"]
    path = GATE / f"fold_{SOURCE_FOLD}/held_out.npz"
    assert digest(path) == review["prediction_sha256"]
    parts = []
    with np.load(path, allow_pickle=False) as held:
        for i, sid in enumerate(ids):
            gid = plan["subjects"].index(sid)
            keep = held["subject"] == gid
            rec = geometry[sid]
            gp = GEOMETRY / "geometry" / sid / "L.npz"
            bp = DK / "bold" / sid / "L.npz"
            assert digest(gp) == rec["sha256"] and digest(bp) == rec["source_bold_sha256"]
            with np.load(bp, allow_pickle=False) as b, np.load(gp, allow_pickle=False) as g:
                assert np.array_equal(b["rows"], held["rows"][keep])
                assert np.array_equal(b["labels"], held["labels"][keep])
                assert np.array_equal(g["rows"], b["rows"])
                y = ((b["labels"] & 2) != 0).astype(np.int64)
                wave = b["waveforms"][b["wave_index"][:, 1].astype(np.int64)]
                curves, query = g["geometry"], g["query"]
                assert query.min() >= 0 and query.max() < 2 * len(curves)
                oriented = np.concatenate((curves, curves[:, ::-1]))
                xyz = (oriented[query][:, [0, -1], :] / 100).reshape(-1, 6)
            d = held["dmri"][keep]
            p = np.column_stack((d[:, :2].sum(1), d[:, 2:].sum(1)))
            base = np.log(np.maximum(p, 1e-38))
            assert len(y) and wave.shape == (len(y), 36) and np.isfinite(wave).all()
            parts.append((base, xyz, wave, y, np.full(len(y), i, dtype=np.int64)))
    columns = list(map(np.concatenate, zip(*parts)))
    x = [torch.from_numpy(a.astype(np.float32)) for a in columns[:3]]
    return ids, *x, torch.from_numpy(columns[3]), columns[4], digest(path)


def fit(mode, base, xyz, wave, y, train, held, seed):
    if mode == "zero_bold":
        wave = torch.zeros_like(wave)
    torch.manual_seed(seed)
    model = BinaryEvidence(mode == "separate_story_math")
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        for idx in train[torch.randperm(len(train), generator=gen)].split(BATCH):
            opt.zero_grad(set_to_none=True)
            logits, alpha = model(base[idx], xyz[idx], wave[idx])
            correct = alpha.gather(1, y[idx, None]).squeeze(1)
            aux = (torch.digamma(alpha.sum(1)) - torch.digamma(correct)
                   + .01 * (alpha.sum(1) - correct - 1)).mean()
            loss = F.cross_entropy(logits, y[idx]) + .1 * aux
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(base[i], xyz[i], wave[i])[0].softmax(1)[:, 1]
                          for i in held.split(4096)]).numpy()


def metrics(y, probability):
    tn, fp, fn, tp = np.bincount(2*y + (probability >= .5), minlength=4)
    return dict(accuracy=float((tp + tn) / len(y)), recall=float(tp / (tp + fn)),
                specificity=float(tn / (tn + fp)), f1=float(2 * tp / (2 * tp + fp + fn)),
                auc=float(roc_auc_score(y, probability)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def main(run):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ids, base, xyz, wave, y, group, source_hash = inputs()
    protocol = dict(subjects=ids, source_outer_fold=SOURCE_FOLD, source_prediction_sha256=source_hash,
                    rows=len(y), positive_rows=int(y.sum()), epochs=EPOCHS, batch=BATCH, gpus=0,
                    arms=list(MODES), code_sha256=digest(Path(__file__)))
    save(run / "protocol.json", protocol)
    report = dict(complete=False, protocol=protocol, folds=[])
    for fold, subjects in enumerate(np.array_split(np.arange(10), 5), 1):
        include = np.isin(group, subjects)
        train, held = map(lambda m: torch.from_numpy(np.flatnonzero(m)), (~include, include))
        assert len(np.unique(group[train])) == 8 and len(np.unique(group[held])) == 2
        target = y[held].numpy()
        models = {"dmri": metrics(target, base[held].softmax(1)[:, 1].numpy())}
        for mode in MODES:
            models[mode] = metrics(target, fit(mode, base, xyz, wave, y, train, held, 42+fold))
        report["folds"].append(dict(fold=fold, held=[ids[i] for i in subjects], models=models))
        save(run / "comparison_summary.json", report)
        print("fold", fold, models, flush=True)
    report["summary"] = {}
    for mode in ("dmri", *MODES):
        values = [f["models"][mode] for f in report["folds"]]
        report["summary"][mode] = {
            k: (sum(x[k] for x in values) if k in ("tn", "fp", "fn", "tp")
                else dict(mean=float(np.mean([x[k] for x in values])),
                          sd=float(np.std([x[k] for x in values], ddof=1))))
            for k in values[0]}
    report["complete"] = True
    path = run / "comparison_summary.json"
    save(path, report)
    save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, summary_sha256=digest(path)))
    print(report["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.run)
