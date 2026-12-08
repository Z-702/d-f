"""Compare frontal, opposite and dual endpoint BOLD on identical Broca folds."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import argparse
from datetime import datetime
import fcntl
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import numpy as np

SOURCE = Path("/data01/zixi/ISBI/result/chcp_af_broca_volume200_20261126")
sys.path.insert(0, str(SOURCE / "code"))
import train_volume200 as source

read, save, digest = source.read, source.save, source.digest
ARMS = {"frontal": slice(0, 1), "opposite": slice(1, 2), "bilateral_max": slice(None)}
EPOCHS = 20
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "auc", "subject_mean_accuracy")


def configure(run, trainer):
    protocol = SOURCE / "protocol.json"
    manifest = SOURCE / "inputs_verified.json"
    plan, proof = read(protocol), read(manifest)
    subjects, folds = plan["subjects"], plan["folds"]
    assert proof["complete"] and proof["binding"] == digest(protocol)
    assert len(subjects) == len(set(subjects)) == 200 and set(subjects) == set(proof["subjects"])
    assert sorted(s for f in folds for s in f["test_subjects"]) == sorted(subjects)
    for f in folds:
        train, held = set(f["train_subjects"]), set(f["test_subjects"])
        assert len(train) == 160 and len(held) == 40 and not train & held
        assert train | held == set(subjects)
    paths = (Path(__file__), protocol, manifest, Path(source.__file__), Path(trainer.__file__),
             Path(sys.modules[trainer.original.FMRISeriesEncoder.__module__].__file__))
    config = dict(subjects=subjects, folds=folds, class_counts=proof["counts"], arms=list(ARMS),
                  gpus=0, training_threads=trainer.torch.get_num_threads(), epochs=EPOCHS,
                  batch=trainer.BATCH, input_shape=[2, 36], frames_per_condition=18,
                  endpoint_order="original verified order; labelled frontal, opposite",
                  temporal_layout="Language AP: Story 18 then Math 18, each endpoint",
                  model="existing 256-d 1D-CNN and same single linear head in all arms;"
                        " reuse the same encoder for both ends and max-pool for bilateral",
                  optimizer="AdamW 1e-4, matrix weight decay .001, cosine, class-weighted CE,"
                            " max gradient norm 5; same initialization and minibatch order",
                  evaluation="fixed epoch20, same 40 held-out subjects in each arm",
                  hashes={str(p): digest(p) for p in paths})
    file = run / "protocol.json"
    if file.is_file():
        assert read(file) == config
    else:
        save(file, config)
    return config, proof, digest(file)


def load_pool(torch, subjects, proof):
    traces, labels, groups = [], [], []
    for group, sid in enumerate(subjects):
        path = SOURCE / "inputs" / sid / "features.npz"
        rec = proof["subjects"][sid]
        assert digest(path) == rec["sha256"]
        with np.load(path, allow_pickle=False) as z:
            b, y = z["bold"], z["label"]
        assert b.shape == (len(y), 2, 36) and b.dtype == np.float32 and np.isfinite(b).all()
        assert y.dtype == np.int64 and np.bincount(y, minlength=2).tolist() == rec["counts"]
        traces.append(b)
        labels.append(y)
        groups.append(np.full(len(y), group, np.int32))
    return tuple(torch.from_numpy(np.concatenate(values)) for values in (traces, labels, groups))


def build(trainer, bilateral):
    torch = trainer.torch
    nn = torch.nn

    class BoldClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = trainer.original.FMRISeriesEncoder(in_ch=1, feat_dim=256)
            self.head = nn.Linear(256, 2)

        def forward(self, bold):
            features = self.encoder(bold[:, :1])
            if bilateral:
                features = torch.maximum(features, self.encoder(bold[:, 1:2]))
            return self.head(features)

    return BoldClassifier()


def fit(trainer, folder, model, batch, y, train, seed, epochs, binding):
    torch = trainer.torch
    folder.mkdir(parents=True, exist_ok=True)
    marker, weights, checkpoint = (folder / name for name in
                                  ("complete.json", "weights.pt", "epoch_resume.pt"))
    if marker.is_file():
        proof = read(marker)
        assert binding == proof["binding"] and digest(weights) == proof["weights_sha256"]
        assert len(proof["history"]) == epochs and all(x["rows"] == len(train) for x in proof["history"])
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return model.eval()
    class_count = torch.bincount(y[train], minlength=2)
    assert torch.all(class_count > 0)
    loss_for = torch.nn.CrossEntropyLoss(weight=len(train) / (2 * class_count.float()))
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in params if p.ndim > 1], "weight_decay": .001},
         {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.}], lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = []
    if checkpoint.is_file():
        old = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert binding == old["binding"]
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        scheduler.load_state_dict(old["scheduler"])
        torch.set_rng_state(old["rng"])
        history = old["history"]
    for epoch in range(len(history) + 1, epochs + 1):
        model.train()
        rng = torch.Generator().manual_seed(seed * 1000 + epoch)
        order = train[torch.randperm(len(train), generator=rng)]
        loss_sum, count = 0., 0
        for rows in trainer.index_batches(order):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model(*batch(rows)), y[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.)
            optimizer.step()
            loss_sum += loss.detach().item() * len(rows)
            count += len(rows)
        assert count == len(train) and np.isfinite(loss_sum)
        scheduler.step()
        history.append(dict(epoch=epoch, loss=loss_sum / count, rows=count))
        trainer.atomic_pt(checkpoint, dict(binding=binding, model=model.state_dict(),
                          optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                          rng=torch.get_rng_state(), history=history))
        progress = dict(fold=folder.parent.name, arm=folder.name, epoch=epoch, epochs=epochs,
                        rows=count, updated=str(datetime.now()))
        save(folder / "epoch_status.json", progress)
        print(progress, flush=True)
    trainer.atomic_pt(weights, model.state_dict())
    save(marker, dict(binding=binding, history=history, weights_sha256=digest(weights)))
    checkpoint.unlink()
    return model.eval()


def compare_models(trainer, folder, bold, labels, train, held, seed, epochs, binding):
    torch = trainer.torch
    predictions = {}
    for arm, endpoint in ARMS.items():
        torch.manual_seed(seed)
        model = build(trainer, arm == "bilateral_max")
        def batch(rows):
            return (bold[rows, endpoint, :].contiguous(),)
        model = fit(trainer, folder / arm, model, batch, labels, train, seed, epochs,
                    binding + "/" + arm)
        output = trainer.inference(model, batch, held)
        assert output.shape == (len(held), 2) and torch.isfinite(output).all()
        predictions[arm] = output.softmax(1)[:, 1].numpy()
    return predictions


def preflight(run, trainer, config, proof, binding):
    marker = run / "preflight.json"
    if marker.is_file():
        assert read(marker)["binding"] == binding and read(marker)["passed"]
        return
    torch = trainer.torch
    fold = config["folds"][0]
    ids = [fold[key][0] for key in ("train_subjects", "test_subjects")]
    bold, y, group = load_pool(torch, ids, proof)
    train = torch.cat([torch.where((group == 0) & (y == k))[0][:16] for k in (0, 1)])
    held = torch.cat([torch.where((group == 1) & (y == k))[0][:16] for k in (0, 1)])
    assert len(train) == len(held) == 32
    with TemporaryDirectory(dir=run, prefix="bold_smoke_") as temp:
        preds = compare_models(trainer, Path(temp), bold, y, train, held, 43, 1, binding)
        assert all(np.ptp(v) > 0 for v in preds.values())
    model = build(trainer, True).eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(bold[held]), model(bold[held].flip(1)))
    save(marker, dict(binding=binding, passed=True, gpus=0, subject_pair=ids, arms=list(ARMS)))


def evaluate_fold(run, trainer, config, fold, data, binding, completed):
    torch = trainer.torch
    bold, y, groups = data
    number = fold["fold"]
    binding += f"/fold_{number}"
    folder = run / f"fold_{number}"
    marker, output_file = folder / "metrics.json", folder / "held_out.npz"
    if marker.is_file():
        saved = read(marker)
        assert saved["binding"] == binding and saved["prediction_sha256"] == digest(output_file)
        for arm in ARMS:
            stamp = read(folder / arm / "complete.json")
            assert stamp["binding"] == binding + "/" + arm and len(stamp["history"]) == EPOCHS
            assert stamp["weights_sha256"] == digest(folder / arm / "weights.pt")
        return saved
    test_ids = [config["subjects"].index(s) for s in fold["test_subjects"]]
    mask = np.isin(groups.numpy(), test_ids)
    train, held = (torch.from_numpy(np.flatnonzero(m)) for m in (~mask, mask))
    assert len(torch.unique(groups[train])) == 160 and len(torch.unique(groups[held])) == 40
    source.status(run, "training", active_fold=number, completed_folds=completed)
    preds = compare_models(trainer, folder, bold, y, train, held, 42 + number, EPOCHS, binding)
    labels, subject = y[held].numpy(), groups[held].numpy()
    tmp = output_file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rows=held.numpy(), labels=labels, subject=subject, **preds)
    tmp.replace(output_file)
    scores = {arm: source.metrics(trainer, labels, prob, subject) for arm, prob in preds.items()}
    result = dict(fold=number, test_rows=len(held), test_subjects=40, models=scores,
                  binding=binding, prediction_sha256=digest(output_file))
    save(marker, result)
    return result


def summarize(run, records, total_rows):
    complete = len(records) == 5
    mean_sd = {}
    for arm in ARMS:
        mean_sd[arm] = {}
        for metric in METRICS:
            values = [r["models"][arm][metric] for r in records]
            mean_sd[arm][metric] = dict(mean=float(np.mean(values)),
                                       sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)
    report = dict(complete=complete, folds=records, mean_sd=mean_sd,
                  held_subjects=40 * len(records), held_rows=sum(r["test_rows"] for r in records))
    if complete:
        paths = [run / f"fold_{r['fold']}" / "held_out.npz" for r in records]
        held = []
        for path in paths:
            with np.load(path, allow_pickle=False) as z:
                held.append(z["rows"])
        assert np.array_equal(np.sort(np.concatenate(held)), np.arange(total_rows))
    path = run / "comparison_summary.json"
    save(path, report)
    if complete:
        save(run / "ALL_5_FOLDS_COMPLETE.json", dict(complete=True, summary_sha256=digest(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run.resolve()
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / "ALL_5_FOLDS_COMPLETE.json").is_file():
            return
        try:
            source.status(run, "preflight")
            trainer, torch = source.language.bilateral.torch_modules()
            config, proof, binding = configure(run, trainer)
            preflight(run, trainer, config, proof, binding)
            source.status(run, "loading_verified_bold")
            data = load_pool(torch, config["subjects"], proof)
            total = len(data[1])
            assert total == sum(config["class_counts"])
            records = []
            for fold in config["folds"]:
                records.append(evaluate_fold(run, trainer, config, fold, data, binding, len(records)))
                summarize(run, records, total)
            source.status(run, "complete", completed_folds=5)
        except Exception:
            source.status(run, "failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
