"""Train the original AF Evidence model through every eligible AF endpoint."""
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_brainnetome import SHARED, MOTOR_FRAMES, read, save, digest, check_shared

import train_af_joint as original
import numpy as np
import torch
from torch.nn import functional as F

BATCH = original.BATCH
SCHEDULE = {"dmri":30, "endpoint_only_short":20, "endpoint_only_motor_length":20,
            "math":20, "story":20, "motor":20, "relative_dmri":30,
            "relative_endpoint_only":20, "relative_motor":20}
PAIRS = {"math":"endpoint_only_short", "story":"endpoint_only_short",
         "motor":"endpoint_only_motor_length", "relative_motor":"relative_endpoint_only"}
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "auc", "subject_mean_accuracy")


def setup_cpu():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


class Endpoints:
    """Index each curve, oriented neighbor and BOLD vertex only once per subject."""

    def __init__(self, paths):
        geom, source, neighbors, lang, motor, vertices, labels, groups = [], [], [], [], [], [], [], []
        track_offset, vertex_offset = 0, 0
        for subject_index, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as data:
                x, local, near = data["geometry"], data["source_streamline"], data["neighbor_index"]
                side, y, signal = data["endpoint_index"], data["label"], data["signal_index"]
                l, m = data["condition_signal"], data["motor_signal"]
            n, k, v = len(y), len(x), len(l)
            assert x.shape == (k,25,3) and k > 20 and near.shape == (n,20)
            assert l.shape == (v,2,18) and m.shape == (v,MOTOR_FRAMES)
            assert local.shape == side.shape == y.shape == signal.shape == (n,)
            assert y.dtype == np.int64 and np.isin(y,[0,1]).all() and len(np.unique(y)) == 2
            assert np.isin(side,[0,1]).all() and np.all((0 <= local) & (local < k))
            assert np.all((0 <= near) & (near < 2*k)) and not (near % k == local[:,None]).any()
            assert np.all((0 <= signal) & (signal < v))
            assert len(np.unique(2*local+side)) == n
            assert all(np.isfinite(a).all() for a in (x,l,m))
            # Store both orientations once, so a batch uses ordinary indexed gathers.
            geom.append(np.ascontiguousarray(np.concatenate((x, x[:,::-1])).transpose(0,2,1)
                                             / 100., dtype=np.float32))
            source.append(local + side.astype(np.int32)*k + track_offset)
            neighbors.append(near + track_offset)
            lang.append(l)
            motor.append(m)
            vertices.append(signal + vertex_offset)
            labels.append(y)
            groups.append(np.full(n,subject_index,dtype=np.int32))
            track_offset += 2*k
            vertex_offset += v
        arrays = [geom,source,neighbors,lang,motor,vertices,labels,groups]
        (self.geom,self.query,self.near,self.lang,self.motor,self.vertex,self.y,self.groups) = (
            torch.from_numpy(np.concatenate(values)) for values in arrays)
        self.coord = self.geom[self.query.long()][:,:,[0,24]].transpose(1,2).reshape(-1,6)

    def geometry(self, rows, relative):
        x, n = self.geom[self.query[rows].long()], self.geom[self.near[rows].long()]
        if relative:
            delta = x[:,:,:1]
            return x-delta, n-delta[:,None]
        return x,n

    def auxiliary(self, rows, logits, mode, relative):
        coord = self.coord[rows]
        if relative:
            ends = coord.reshape(-1,2,3)
            coord = (ends - ends[:,:1]).reshape(-1,6)
        vertex = self.vertex[rows].long()
        if mode in ("math","story"):
            signal = self.lang[vertex, int(mode == "story")]
        elif mode in ("motor","relative_motor"):
            signal = self.motor[vertex]
        else:
            frames = 18 if mode == "endpoint_only_short" else MOTOR_FRAMES
            signal = torch.zeros((len(rows),frames), dtype=torch.float32)
        return logits[rows], coord, signal


def index_batches(rows):
    for start in range(0,len(rows),BATCH):
        end = min(start+BATCH,len(rows))
        if len(rows)-end == 1:
            yield rows[start:]
            break
        yield rows[start:end]


def atomic_pt(path,value):
    temp = path.with_suffix(".tmp")
    torch.save(value,temp)
    temp.replace(path)


def fit(run, folder, model, get_batch, y, rows, mode, epochs, seed, binding):
    folder.mkdir(parents=True,exist_ok=True)
    marker, weights, checkpoint = (folder/f for f in ("complete.json","weights.pt","epoch_resume.pt"))
    if marker.exists():
        record = read(marker)
        assert binding == record["binding"] and digest(weights) == record["weights_sha256"]
        assert len(record["history"]) == epochs and all(v["rows"] == len(rows) for v in record["history"])
        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        return model.eval()
    geometry = mode.endswith("dmri")
    classes = torch.bincount(y[rows],minlength=2)
    assert torch.all(classes>0) and len(rows)>=2
    class_weights = len(rows)/(2*classes.float())
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [dict(params=[p for p in params if p.ndim>=2],weight_decay=.001),
              dict(params=[p for p in params if p.ndim<2],weight_decay=0.)]
    optimizer = torch.optim.AdamW(groups,lr=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
    frozen = {k: v.detach().clone() for k,v in model.frozen.state_dict().items()} if not geometry else {}
    forward = model if geometry else model.forward_cached
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert state["binding"] == binding
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        history = state["history"]
    for epoch in range(len(history)+1,epochs+1):
        model.train()
        order = rows[torch.randperm(len(rows),generator=torch.Generator().manual_seed(seed*1000+epoch))]
        loss_sum, correct, count = 0.,0,0
        for batch in index_batches(order):
            optimizer.zero_grad(set_to_none=True)
            labels = y[batch]
            logits = forward(*get_batch(batch))
            loss = F.cross_entropy(logits,labels,weight=class_weights)
            if not geometry:
                loss = loss + .1*model.auxiliary_loss(labels)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5.)
            optimizer.step()
            loss_sum += loss.item()*len(batch)
            correct += int((logits.argmax(1)==labels).sum())
            count += len(batch)
        assert count == len(rows)
        scheduler.step()
        history.append(dict(epoch=epoch, loss=loss_sum/count, accuracy=correct/count, rows=count))
        atomic_pt(checkpoint,dict(binding=binding, model=model.state_dict(),
            optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            rng=torch.get_rng_state(),history=history))
        state = dict(phase="training",fold=folder.parent.name,stage=mode,epoch=epoch,epochs=epochs,
                     rows=count,gpus=0,pid=os.getpid(),updated=str(datetime.now()))
        save(run/"training_status.json",state)
        print(state,flush=True)
    if not geometry:
        assert all(torch.equal(v,model.frozen.state_dict()[k]) for k,v in frozen.items())
    atomic_pt(weights,model.state_dict())
    save(marker,dict(binding=binding,history=history,weights_sha256=digest(weights)))
    checkpoint.unlink()
    return model.eval()


def inference(forward,get_batch,rows):
    with torch.inference_mode():
        logits = torch.cat([forward(*get_batch(b)) for b in index_batches(rows)])
    return logits.clone()


def stage(run, folder, pool, train, test, relative, epochs, seed, binding, inference_rows=None):
    geometry_mode = "relative_dmri" if relative else "dmri"
    auxiliary_modes = ("relative_endpoint_only","relative_motor") if relative else tuple(PAIRS)[:3] + (
        "endpoint_only_short","endpoint_only_motor_length")
    def get_geometry(rows):
        return pool.geometry(rows,relative)
    torch.manual_seed(seed)
    print(datetime.now(), folder.name, "start", geometry_mode, flush=True)
    backbone = fit(run,folder/geometry_mode,original.Neighbor3DLogits(2,k=20),get_geometry,
                   pool.y,train,geometry_mode,epochs[geometry_mode],seed,binding+"/"+geometry_mode)
    if inference_rows is None:
        logits = inference(backbone,get_geometry,torch.arange(len(pool.y)))
    else:
        logits = torch.zeros((len(pool.y),2))
        logits[inference_rows] = inference(backbone,get_geometry,inference_rows)
    result = {geometry_mode:logits[test].softmax(1)[:,1].numpy()}
    for mode in auxiliary_modes:
        torch.manual_seed(seed)
        print(datetime.now(), folder.name, "start", mode, flush=True)
        def get_aux(rows):
            return pool.auxiliary(rows,logits,mode,relative)
        model = original.EndpointEvidence(backbone)
        model.eval()
        with torch.inference_mode():
            torch.testing.assert_close(model.forward_cached(*get_aux(test[:2])),logits[test[:2]],rtol=0,atol=0)
        model = fit(run,folder/mode,model,get_aux,pool.y,train,mode,epochs[mode],seed,binding+"/"+mode)
        final = inference(model.forward_cached,get_aux,test)
        result[mode] = final.softmax(1)[:,1].numpy()
    return result


def moments(rows):
    return dict(mean={m:float(np.mean([r[m] for r in rows])) for m in METRICS},
                sd={m:float(np.std([r[m] for r in rows],ddof=1)) for m in METRICS})


def paired_deltas(scores):
    result = {}
    for bold,control in PAIRS.items():
        rows = [{m:a[m]-b[m] for m in METRICS} for a,b in zip(scores[bold],scores[control])]
        result[bold] = dict(reference=control,fold_differences=rows,
                            accuracy_wins=sum(r["accuracy"]>0 for r in rows))
        if len(rows)>=2:
            result[bold].update(moments(rows))
    return result


def preflight(run):
    path = run/"subjects/3001/features.npz"
    report = read(path.with_name("complete.json"))
    pool = Endpoints([path])
    assert torch.bincount(pool.y,minlength=2).tolist() == report["eligible_endpoint_counts"]
    assert report["selected_endpoint_counts"] == report["eligible_endpoint_counts"]
    assert len(pool.y) > 128
    examples = torch.stack([torch.where(pool.y==c)[0][:17] for c in (0,1)]).T.reshape(-1)
    train,test = examples[:32],examples[32:]
    with TemporaryDirectory(prefix="all_eligible_check_",dir=run) as temporary:
        folder = Path(temporary)
        epochs = dict.fromkeys(SCHEDULE,1)
        modes = {}
        for relative in (False,True):
            result = stage(folder,folder/"fold_test",pool,train,test,relative,epochs,43,
                           "preflight",examples)
            modes.update(result)
        assert set(modes) == set(SCHEDULE) and all(np.isfinite(v).all() for v in modes.values())
        assert sum(len(b) for b in index_batches(torch.arange(2*BATCH+1))) == 2*BATCH+1
        assert all(len(b)>1 for b in index_batches(torch.arange(2*BATCH+1)))
    save(run/"training_preflight.json",dict(passed=True,subject="3001",gpus=0,
         eligible_rows=len(pool.y),counts=report["eligible_endpoint_counts"],
         stages=list(modes),feature_sha256=digest(path),train_sha256=digest(Path(__file__))))


def train(run):
    ids, folds, _ = check_shared(SHARED)
    marker = read(run/"ALL_200_BRAINNETOME_VERIFIED.json")
    manifest_path = run/"input_manifest.json"
    manifest = read(manifest_path)
    assert marker["complete"] and marker["subjects"] == len(ids) == 200
    assert marker["manifest_sha256"] == digest(manifest_path)
    assert marker["preparation_protocol_sha256"] == digest(run/"preparation_protocol.json")
    assert manifest["complete"] and manifest["binding"] == marker["preparation_protocol_sha256"]
    assert set(manifest["subjects"]) == set(ids) and not manifest["failed"]
    paths = []
    for sid in ids:
        rec = manifest["subjects"][sid]
        path = run/"subjects"/sid/"features.npz"
        assert rec == read(path.with_name("complete.json")) and rec["subject"] == sid and rec["usable"]
        assert rec["binding"] == manifest["binding"] and digest(path) == rec["features_sha256"]
        assert rec["selected_endpoint_counts"] == rec["eligible_endpoint_counts"]
        paths.append(path)
    pool = Endpoints(paths)
    groups = pool.groups.numpy()
    for i,sid in enumerate(ids):
        labels = pool.y[pool.groups==i]
        assert torch.bincount(labels,minlength=2).tolist() == manifest["subjects"][sid]["eligible_endpoint_counts"]
    assert len(pool.y) == marker["rows"] == len(groups)
    fold_map = {s:f["fold"] for f in folds for s in f["test_subjects"]}
    fold_ids = np.array([fold_map[ids[i]] for i in groups],dtype=np.uint8)
    protocol = dict(subjects=ids, rows=len(groups), schedule=SCHEDULE, paired_BOLD_comparisons=PAIRS,
        folds_sha256=digest(SHARED/"folds.json"), manifest_sha256=digest(manifest_path),
        train_sha256=digest(Path(__file__)), model_impl_sha256=digest(Path(original.__file__)),
        geometry_model_sha256=digest(original.ARCHIVE/"utils/model.py"),
        evidence_model_sha256=digest(original.ARCHIVE/"novel_fusion_batch2_models.py"),
        policy="every eligible endpoint, fixed-final epochs, paired held-out rows, no test tuning",
        classes="inverse frequency weighted cross entropy from training rows only",
        gpu_count=0,cpu_threads=4,batch_size=BATCH)
    pp = run/"training_protocol.json"
    if pp.exists():
        assert read(pp) == protocol
    else:
        save(pp,protocol)
    binding = digest(pp)
    scores = {mode:[] for mode in SCHEDULE}
    probs = {mode:np.full(len(groups),np.nan,dtype=np.float32) for mode in SCHEDULE}
    for f in folds:
        fold = f["fold"]
        test, train = (torch.from_numpy(np.flatnonzero(mask)) for mask in (fold_ids==fold,fold_ids!=fold))
        assert {ids[i] for i in groups[test.numpy()]} == set(f["test_subjects"])
        assert {ids[i] for i in groups[train.numpy()]} == set(f["train_subjects"])
        directory = run/f"fold_{fold}"
        for relative in (False,True):
            part = stage(run,directory,pool,train,test,relative,SCHEDULE,42+fold,binding)
            for mode,p in part.items():
                assert np.isfinite(p).all() and len(p)==len(test)
                probs[mode][test.numpy()] = p
                scores[mode].append(original.metric_record(pool.y[test].numpy(),p,groups[test.numpy()]))
        save(directory/"held_out_metrics.json",{mode:rs[-1] for mode,rs in scores.items()})
        save(run/"comparison_summary.json",dict(complete=False,completed_folds=fold,
             fold_metrics=scores,paired_deltas=paired_deltas(scores)))
    assert all(len(rs)==5 for rs in scores.values()) and all(np.isfinite(p).all() for p in probs.values())
    temp=run/"out_of_fold_predictions.tmp.npz"
    np.savez_compressed(temp,label=pool.y.numpy(),subject_index=groups,fold=fold_ids,**probs)
    temp.replace(run/"out_of_fold_predictions.npz")
    result = {mode:dict(**moments(rs),folds=rs,pooled=original.metric_record(pool.y.numpy(),probs[mode],groups))
              for mode,rs in scores.items()}
    save(run/"comparison_summary.json",dict(complete=True,completed_folds=5,subjects=len(ids),
         rows=len(groups),results=result,paired_deltas=paired_deltas(scores)))
    save(run/"ALL_5_FOLDS_COMPLETE.json",dict(complete=True,binding=binding,subjects=len(ids),rows=len(groups),
         completed_folds=5,completed_stages=len(SCHEDULE)*5,
         summary_sha256=digest(run/"comparison_summary.json"),finished=str(datetime.now())))
    save(run/"training_status.json",dict(phase="complete",completed_folds=5,gpus=0))
