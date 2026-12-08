"""Track five right AF bundles using existing MSMT-CSD and TractSeg inputs."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import nibabel as nib

ROOT = Path("/data01/zixi/ISBI/result")
ORIGINAL = ROOT / "chcp144_msmt_wm3mm_20261103/tracking_work"
SUBJECTS = ("3001", "3009", "3033", "3092", "3098")
TRACK = Path("/data01/zixi/ISBI/code/tractseg_env/bin/Tracking")
MR = "/data01/software/miniconda3/py310_23.3.1-0/bin"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def track(task):
    run, sid = task
    folder = run / "tracking" / sid
    folder.mkdir(parents=True, exist_ok=True)
    original = ORIGINAL / sid
    peaks = original / "msmt_fod/peaks.nii.gz"
    maps = original / "tractseg"
    inputs = [peaks, maps/"TOM/AF_right.nii.gz", maps/"bundle_segmentations/AF_right.nii.gz",
              *(maps/"endings_segmentations").glob("AF_right_?.nii.gz")]
    assert len(inputs) == 5 and all(p.is_file() and p.stat().st_size for p in inputs)
    outfile = folder / "tracts/AF_right.tck"
    marker = folder / "complete.json"
    proof = dict(subject=sid, input_paths=[str(p) for p in inputs], seed=20261118+int(sid), gpus=0)
    if marker.exists():
        current = read(marker)
        assert current["sha256"] == digest(outfile)
        return current
    for name in ("TOM","endings_segmentations","bundle_segmentations"):
        target = folder / name
        if not target.exists():
            target.symlink_to(maps/name, target_is_directory=True)
        assert target.resolve() == (maps/name).resolve()
    env = dict(os.environ, PATH=MR+":"+os.environ["PATH"], MRTRIX_RNG_SEED=str(proof["seed"]),
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    command = [str(TRACK), "-i", str(peaks), "-o", str(folder), "--tracking_dir", "tracts",
               "--bundles", "AF_right", "--nr_fibers", "6000", "--tracking_format", "tck",
               "--nr_cpus", "2"]
    with (folder/"tracking.log").open("ab",buffering=0) as log:
        subprocess.run(command,env=env,cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
    count = int(nib.streamlines.load(str(outfile),lazy_load=True).header["count"])
    assert count == 6000
    proof.update(count=count,sha256=digest(outfile),track=str(outfile))
    save(marker,proof)
    print(sid, count, flush=True)
    return proof


if __name__=="__main__":
    run = Path(sys.argv[1]).resolve()
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(track, [(run,s) for s in SUBJECTS]))
        save(run/"RIGHT_TRACKS_COMPLETE.json",dict(complete=True,subjects=rows))
    except Exception as exc:
        save(run/"RIGHT_TRACKS_FAILED.json",dict(error=repr(exc)))
        raise
