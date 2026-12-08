import numpy as np
from scipy.spatial.distance import cdist

def motor_residual(data, motion, tr):
    frames = len(data)
    assert motion.ndim == 2 and motion.shape[0] == frames and np.isfinite(motion).all()
    motion = (motion - motion.mean(0)) / np.maximum(motion.std(0), 1e-8)
    frequencies = np.arange(1, int(np.floor(2 * frames * tr / 128)) + 1)
    dct = np.cos(np.pi * (np.arange(frames)[:, None] + .5) * frequencies / frames)
    design = np.c_[np.ones(frames), np.linspace(-1, 1, frames), motion, dct]
    data = (data - data.mean(0)) / np.maximum(data.std(0), 1e-8)
    residual = data - design @ np.linalg.lstsq(design, data, rcond=None)[0]
    scale = residual.std(0)
    return np.asarray((residual / np.maximum(scale, 1e-8)).T, np.float32), scale > 1e-6

def oriented_neighbor_indices(geometry, source, side):
    tracks = len(geometry)
    views = np.concatenate((geometry, geometry[:, ::-1])).reshape(2 * tracks, -1)
    query_ids = source + side * tracks
    near = np.empty((len(source), 20), dtype=np.int32)
    assert tracks > 20
    for start in range(0, len(source), 128):
        stop = min(start + 128, len(source))
        distance = cdist(views[query_ids[start:stop]], views, metric="sqeuclidean")
        forward, reverse = distance[:, :tracks], distance[:, tracks:]
        best = np.minimum(forward, reverse)
        best[np.arange(len(distance)), source[start:stop]] = np.inf
        # Stable sorting also fixes the tie-break when the tracking file contains duplicates.
        idx = np.argsort(best, axis=1, kind="stable")[:, :20]
        pref = np.take_along_axis(reverse, idx, axis=1) < np.take_along_axis(forward, idx, axis=1)
        near[start:stop] = idx + pref * tracks
    assert not (near % tracks == source[:, None]).any()
    return query_ids, near
