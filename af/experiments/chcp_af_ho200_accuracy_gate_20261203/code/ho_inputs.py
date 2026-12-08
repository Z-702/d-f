"""Build the full cohort's HO 25% labels using the verified five-person definitions."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import nibabel as nib
import numpy as np

ROOT = Path("/data01/zixi/ISBI/result")
PILOT = ROOT / "chcp_af_ho_lana_bold_pilot5_20261203"
REFERENCE = ROOT / "chcp_af_dk200_accuracy_gate_20261130"
SOURCE = ROOT / "chcp_af_dk200_tractcloud_evidence20plus30_20261129"
sys.path.insert(0, str(PILOT / "code"))
from ho_pilot import DK, HO_NII, HO_XML, RAW, atlas, digest, map_coordinates, read, save, surf


def configure(run, code_file):
    old = read(REFERENCE / "protocol.json")
    assert read(REFERENCE / "ALL_5_FOLDS_COMPLETE.json")["summary_sha256"] == digest(REFERENCE / "comparison_summary.json")
    ids, folds = old["subjects"], old["folds"]
    assert len(ids) == len(set(ids)) == 200 and len(folds) == 5
    assert read(SOURCE/"protocol.json")["subjects"] == ids
    assert sorted(s for f in folds for s in f["test"]) == sorted(ids)
    roles = ("train", "gate_fit", "threshold_fit", "test")
    for f in folds:
        assert [len(f[k]) for k in roles] == [128,24,8,40]
        assert len(set().union(*(f[k] for k in roles))) == 200
    b, g = DK/"BOLD_200_COMPLETE.json", SOURCE/"GEOMETRY_L_200_COMPLETE.json"
    assert set(read(b)["records"]) == set(read(g)["subjects"]) == set(ids)
    marker = read(PILOT/"ALL_5_SUBJECTS_COMPLETE.json")
    pilot = PILOT/"comparison_summary.json"
    assert marker["complete"] and marker["summary_sha256"] == digest(pilot)
    protocol = dict(subjects=ids, folds=folds, seed=42, threshold=25, epochs={"dmri":20,"evidence":30,"gate":20},
                    primary="pooled held-out Accuracy, Real-BOLD Accuracy Gate versus matched HO dMRI",
                    secondary=["Real Gate versus original Real Evidence and Zero-BOLD Gate",
                               "Broca and pSTG binary head outcomes derived from four-class predictions"],
                    target_accuracy_absolute=.01, roles=dict(zip(roles,[128,24,8,40])),
                    gpus=[1,2], max_concurrent_workers=2, auxiliary_weight=.1,
                    label_definition="native FreeSurfer vertices sampled from HO MNI152; same 3mm and DK eligibility; HO IFGop/IFGtri and HO pSTG",
                    input_hashes={str(x):digest(x) for x in (code_file, Path(__file__), HO_NII, HO_XML,
                                  REFERENCE/"protocol.json", pilot,b,g)})
    p = run/"protocol.json"
    if p.exists():
        assert read(p) == protocol
    else:
        save(p,protocol)
    return protocol, digest(p)


def subject(run, sid, b, aff, maps, pilot, binding):
    out = run/"labels"/f"{sid}.npz"
    mark = out.with_suffix(".json")
    if mark.exists():
        rec = read(mark)
        assert rec["binding"] == binding and rec["sha256"] == digest(out)
        return rec
    t1 = RAW/sid/"T1w"
    fs = t1/sid
    white, faces = surf(t1/"Native"/f"{sid}.L.white.native.surf.gii")
    mni, tri = surf(RAW/sid/"MNINonLinear/Native"/f"{sid}.L.midthickness.native.surf.gii")
    assert white.shape == mni.shape and np.array_equal(np.sort(faces,axis=1),np.sort(tri,axis=1))
    orig = nib.load(fs/"mri/orig.mgz")
    surface, _ = nib.freesurfer.read_geometry(str(fs/"surf/lh.white"))
    xyz = nib.affines.apply_affine(orig.affine@np.linalg.inv(orig.header.get_vox2ras_tkr()),surface)
    error = float(np.linalg.norm(white-xyz,axis=1).max())
    assert error < .01
    cortex = np.zeros(len(white),bool)
    cortex[nib.freesurfer.read_label(str(fs/"label/lh.cortex.label"))] = True
    left = cortex & (mni[:,0] < 0)
    coords = nib.affines.apply_affine(np.linalg.inv(aff),mni).T
    p = {k:map_coordinates(maps[k],coords,order=1,mode="constant") for k in ("IFGop","IFGtri","pSTG")}
    broca = left & (np.maximum(p["IFGop"],p["IFGtri"])>=25)
    pstg = left & (p["pSTG"]>=25)
    assert broca.any() and pstg.any() and not (broca&pstg).any()
    ap, bp = DK/"anatomy"/sid/"L/labels.npz", DK/"bold"/sid/"L.npz"
    assert digest(ap)==b["anatomy_sha256"]["L"] and digest(bp)==b["sides"]["L"]["sha256"]
    with np.load(ap,allow_pickle=False) as a,np.load(bp,allow_pickle=False) as signals:
        rows = signals["rows"]
        old = signals["labels"]
        assert np.array_equal(rows,a["source_streamline"][rows]) and np.array_equal(old,a["label"][rows])
        assert (a["endpoint_distance_mm"][rows]<=3).all()
        side = a["frontal_side"][rows]
        assert np.isin(side,[0,1]).all()
        vertices = np.take_along_axis(a["vertex"][rows],np.column_stack((side,1-side)),axis=1)
    y = broca[vertices[:,0]].astype(np.int8)+2*pstg[vertices[:,1]]
    if sid in pilot:
        path = PILOT/sid/"masks_and_labels.npz"
        assert digest(path)==pilot[sid]["artifact_sha256"]
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(rows,z["rows"]) and np.array_equal(y,z["HO25_classes"])
            assert np.array_equal(broca,z["HO25_Broca"]) and np.array_equal(pstg,z["HO25_pSTG"])
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,rows=rows,labels=y,broca_native=broca,pstg_native=pstg)
    tmp.replace(out)
    rec = dict(subject=sid,binding=binding,rows=len(rows),counts=np.bincount(y,minlength=4).tolist(),
               roi_vertices=[int(broca.sum()),int(pstg.sum())],scanner_surface_error_mm=error,
               sha256=digest(out),verified_pilot=sid in pilot)
    save(mark,rec)
    return rec


def prepare(run, plan, binding, status):
    path = run/"HO_INPUTS_200_COMPLETE.json"
    if path.exists():
        x = read(path)
        assert x["complete"] and x["binding"]==binding and set(x["subjects"])==set(plan["subjects"])
        return x
    affine, maps, channels = atlas()
    bold = read(DK/"BOLD_200_COMPLETE.json")["records"]
    pilot = {x["subject"]:x for x in read(PILOT/"comparison_summary.json")["subjects"]}
    (run/"labels").mkdir(exist_ok=True)
    recs = {sid:subject(run,sid,bold[sid],affine,maps,pilot,binding) for sid in pilot}
    status(run,"preparing_HO",prepared=len(recs),total=200)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(subject,run,s,bold[s],affine,maps,{},binding)
                for s in plan["subjects"] if s not in recs]
        for job in as_completed(jobs):
            x=job.result()
            recs[x["subject"]]=x
            if len(recs)%10==0:
                status(run,"preparing_HO",prepared=len(recs),total=200)
    for f in plan["folds"]:
        for role in ("train","gate_fit","threshold_fit","test"):
            assert min(np.sum([recs[s]["counts"] for s in f[role]],axis=0))>0
    rows = sum(z["rows"] for z in recs.values())
    assert rows==1018287 and len(recs)==200 and sum(x["verified_pilot"] for x in recs.values())==5
    result = dict(complete=True,binding=binding,count=200,rows=rows,
                  counts=np.sum([x["counts"] for x in recs.values()],axis=0).tolist(),
                  subjects=recs,ho_channels=channels)
    save(path,result)
    return result


def labels(run, subjects, records, rows):
    group_rows, group_y = [],[]
    for sid in subjects:
        f=run/"labels"/f"{sid}.npz"
        assert records[sid]["sha256"]==digest(f)
        with np.load(f,allow_pickle=False) as a:
            group_rows.append(a["rows"])
            group_y.append(a["labels"])
    assert np.array_equal(np.concatenate(group_rows),rows)
    return np.concatenate(group_y).astype(np.int64)
