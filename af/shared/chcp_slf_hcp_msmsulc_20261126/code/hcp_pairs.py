"""Map HCP group task effects to CHCP cortex and screen left SLF endpoint pairs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import fcntl
import os
import subprocess
import sys
import traceback

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path("/data01/zixi/ISBI/result")
PILOT = ROOT / "chcp_slf_story_math_pairs_20261126"
sys.path.insert(0, str(PILOT / "code"))
import slf_pairs as pairs

READ, SAVE, DIGEST = pairs.read, pairs.save, pairs.digest
WB_ROOT = Path("/tmp/slf-workbench.iPufUMvP")
WB = WB_ROOT / "usr/bin/wb_command"
MAP = "HCP_S1200_997_tfMRI_ALLTASKS_level2_cohensd_hp200_s2_MSMSulc.dscalar.nii"
SPHERE = "S1200.L.sphere.32k_fs_LR.surf.gii"
THRESHOLD = .20
NAMES = ("Story", "Math", "Story-Math")
WB_ENV = {**os.environ, "LD_LIBRARY_PATH":str(WB_ROOT / "usr/lib/x86_64-linux-gnu"),
          "OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1"}


def wb(*arguments):
    proc = subprocess.run([str(WB), *map(str, arguments)], capture_output=True, text=True, env=WB_ENV)
    if proc.returncode:
        raise RuntimeError(proc.stderr or proc.stdout)


def metric(path, values, names):
    if values.ndim == 1:
        values = values[:,None]
    arrays = [nib.gifti.GiftiDataArray(np.asarray(values[:,i],dtype=np.float32), intent="NIFTI_INTENT_SHAPE",
              meta=nib.gifti.GiftiMetaData({"Name":name})) for i,name in enumerate(names)]
    nib.save(nib.gifti.GiftiImage(darrays=arrays,
             meta=nib.gifti.GiftiMetaData({"AnatomicalStructurePrimary":"CortexLeft"})), path)


def extract(run):
    atlas = run / "atlas"
    path = atlas / MAP
    im = nib.load(path)
    scalar, gray = im.header.get_axis(0), im.header.get_axis(1)
    select = [np.flatnonzero(scalar.name == "tfMRI_LANGUAGE_" + s.upper()) for s in NAMES]
    assert im.shape == (86,91282) and all(len(x) == 1 for x in select)
    reverse = np.flatnonzero(scalar.name == "tfMRI_LANGUAGE_MATH-STORY")
    assert len(reverse) == 1
    group_sphere = nib.load(atlas / SPHERE)
    dst = np.zeros((len(group_sphere.agg_data("pointset")), len(NAMES)), dtype=np.float32)
    mask = np.zeros(len(dst), dtype=bool)
    for hemi, indexes, part in gray.iter_structures():
        if hemi != "CIFTI_STRUCTURE_CORTEX_LEFT":
            continue
        voxels = part.vertex
        assert len(voxels) == 29696 and len(np.unique(voxels)) == len(voxels)
        assert part.nvertices[hemi] == len(dst) == 32492
        values = np.stack([im.dataobj[int(i[0]),indexes] for i in select],axis=1)
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values[:,2], -im.dataobj[int(reverse[0]),indexes], atol=1e-6, rtol=1e-6)
        dst[voxels] = values
        mask[voxels] = True
    assert mask.sum() == 29696
    metric(atlas / "Language.L.shape.gii", dst, NAMES)
    metric(atlas / "Cortex.L.shape.gii", mask, ("cortical_validity",))
    report = dict(file=MAP, source_sha256=DIGEST(path), sphere_sha256=DIGEST(atlas / SPHERE),
                  n=997, smoothing_mm=2, registration="MSMSulc",
                  columns=[int(x[0]) for x in select], left_vertices=int(mask.sum()))
    SAVE(run / "hcp_contrasts.json", report)
    return report


def resample(src, in_sphere, out_sphere, dest, in_roi=None, dest_roi=None):
    extra = []
    if in_roi:
        extra += ["-current-roi",in_roi]
    if dest_roi:
        extra += ["-valid-roi-out",dest_roi]
    wb("-metric-resample",src,in_sphere,out_sphere,"BARYCENTRIC",dest,*extra)
    data = nib.load(dest).agg_data()
    return np.column_stack(data) if isinstance(data,tuple) else data


def meshstats(before, after, faces):
    def oriented(points):
        vertices = points[faces]
        cross = np.cross(vertices[:,1]-vertices[:,0], vertices[:,2]-vertices[:,0])
        return np.einsum("ij,ij->i",cross,vertices.mean(1)), np.linalg.norm(cross,axis=1)
    u,a = oriented(before)
    v,b = oriented(after)
    assert np.isfinite(after).all() and (a>0).all() and (b>0).all()
    change = np.abs(np.log2(b/a))
    return dict(flipped=int((u*v<=0).sum()), faces=len(faces), area_abs_log2_p95=float(np.percentile(change,95)))


def transform(run, sid):
    shell = run / "code/register_surface.sh"
    subprocess.run(["bash",str(shell),str(run),sid], check=True)
    max_fs_error, triangles = pairs.verified_surface(sid, WB)
    p = pairs.paths(sid,"L")
    native, low, name = p["native"], p["low"], p["name"]
    atlas = run / "atlas"
    folder = run / "registrations" / sid
    sphere = atlas / SPHERE
    fs = native / f"{name}.sphere.reg.reg_LR.native.surf.gii"
    msm = folder / "registered.native.surf.gii"
    original = native / f"{name}.sphere.native.surf.gii"
    target = nib.load(low / f"{name}.sphere.32k_fs_LR.surf.gii")
    group = nib.load(sphere)
    assert np.array_equal(target.agg_data("pointset"),group.agg_data("pointset"))
    assert np.array_equal(group.agg_data("triangle"),triangles)
    mesh = nib.load(msm)
    old = nib.load(original)
    assert np.array_equal(mesh.agg_data("triangle"),old.agg_data("triangle"))
    native_stats = meshstats(old.agg_data("pointset"),mesh.agg_data("pointset"),old.agg_data("triangle"))
    assert native_stats["flipped"] <= native_stats["faces"]*.001, (sid,native_stats)
    applied = folder / "CHCP32k_in_MSMSulc.surf.gii"
    wb("-surface-sphere-project-unproject",sphere,fs,msm,applied)
    registered = nib.load(applied)
    assert np.array_equal(registered.agg_data("triangle"),triangles)
    low_stats = meshstats(group.agg_data("pointset"),registered.agg_data("pointset"),triangles)
    assert low_stats["flipped"] <= low_stats["faces"]*.001, (sid,low_stats)
    src, src_roi = atlas / "Language.L.shape.gii", atlas / "Cortex.L.shape.gii"
    keep = folder / "hcp_on_chcp_valid.shape.gii"
    direct = resample(src,sphere,applied,folder / "hcp_on_chcp.shape.gii",src_roi,keep)
    direct_valid = nib.load(keep).agg_data() > 0
    assert direct.shape == (32492,3) and direct_valid.sum() >= 29000
    # Check the sphere composition with the independent two-resampling route.
    mid = folder / "hcp_on_native.shape.gii"
    mid_roi = folder / "hcp_on_native_valid.shape.gii"
    resample(src,sphere,msm,mid,src_roi,mid_roi)
    two_roi = folder / "two_steps_valid.shape.gii"
    two = resample(mid,fs,sphere,folder / "two_steps.shape.gii",mid_roi,two_roi)
    common = direct_valid & (nib.load(two_roi).agg_data() > 0)
    route_r = [float(np.corrcoef(direct[common,i],two[common,i])[0,1]) for i in range(3)]
    assert common.sum() >= 29000 and min(route_r) >= .98, (sid,route_r)

    sulc = nib.load(native / f"{name}.sulc.native.shape.gii").agg_data()
    roi = nib.load(native / f"{name}.roi.native.shape.gii").agg_data() > 0
    std_sphere = native.parent / f"{name}.sphere.164k_fs_LR.surf.gii"
    std_sulc = native.parent / f"{name}.refsulc.164k_fs_LR.shape.gii"
    correlations = {}
    for method,dest_sphere in (("initial",folder / "init_sphere.surf.gii"),("freesurfer",fs),("msmsulc",msm)):
        m = resample(std_sulc,std_sphere,dest_sphere,folder / (method+"_refsulc.shape.gii"))
        correlations[method] = float(np.corrcoef(sulc[roi],m[roi])[0,1])
    assert correlations["msmsulc"] >= .50 and correlations["msmsulc"] > correlations["initial"]
    report = dict(fs_reconstruction_error_mm=max_fs_error, native_mesh=native_stats, mesh32k=low_stats,
                  correlation_direct_vs_two_step=route_r, structural_sulc_r=correlations,
                  covered_hcp_vertices=int(direct_valid.sum()))
    SAVE(folder / "qc.json",report)
    return direct, direct_valid, triangles, report


def tract(sid,bundle):
    base = PILOT if bundle==pairs.BUNDLES[0] else pairs.PREVIOUS
    folder = base / "subjects" / sid
    path = folder / "tracts" / (bundle+".tck")
    proof = READ(folder / "tracking_complete.json")["bundles"][bundle]
    assert proof["sha256"] == DIGEST(path)
    curves = nib.streamlines.load(path,lazy_load=True).streamlines
    ends = np.asarray([[curve[0],curve[-1]] for curve in curves])
    assert ends.shape == (proof["count"],2,3)
    return ends, proof["sha256"]


def label_rows(first, second, field, vertices):
    hit = np.stack((first[:,0]&second[:,1], first[:,1]&second[:,0]),axis=1)
    unique = hit.sum(1)==1
    eligible = unique & np.isfinite(field[vertices]).all((1,2))
    rows = np.flatnonzero(eligible)
    direction = hit[rows].argmax(1)
    ordered = vertices[rows[:,None],np.stack((direction,1-direction),axis=1)]
    summary = dict(raw=int(unique.sum()), usable=len(rows),
                   frontal=pairs.binned_response(field,ordered[:,0]),
                   parietal=pairs.binned_response(field,ordered[:,1]))
    return rows, ordered, summary


def screen(run,sid):
    contrast, mask, tri, quality = transform(run,sid)
    xyz, lookup, tr, info, im = pairs.bold_sides(sid)
    anatomy = pairs.anatomy(sid) & (lookup[0]>=0)[:,None]
    story = mask & (contrast[:,0]>=THRESHOLD) & (contrast[:,2]>=THRESHOLD)
    math = mask & (contrast[:,1]>=THRESHOLD) & (contrast[:,2]<=-THRESHOLD)
    gates = np.column_stack([pairs.components(m,tri) for m in
         (anatomy[:,0]&story, anatomy[:,1]&math, anatomy[:,2]&story, anatomy[:,2]&math)])
    assert (gates.sum(1)<=1).all()
    field = np.full((len(xyz[0]),2),np.nan,dtype=np.float32)
    included = np.flatnonzero(gates.any(1))
    field[included] = pairs.betas(im,lookup[0],info,tr,included)
    vertices = np.flatnonzero(lookup[0]>=0)
    tree = cKDTree(xyz[0][vertices])
    result = dict(subject=sid, qc=quality, gate_vertices=gates.sum(0).tolist(),
                  gate_response=[pairs.binned_response(field,np.flatnonzero(g)) for g in gates.T],bundles={})
    arrays = {}
    for bundle in pairs.BUNDLES:
        ends, source_hash = tract(sid,bundle)
        distance, indices = tree.query(ends)
        ids = vertices[indices]
        valid = distance <= pairs.MAX_DIST
        g = gates[ids] & valid[:,:,None]
        anatomical = anatomy[ids] & valid[:,:,None]
        counts = [int(((anatomical[:,0,k]&anatomical[:,1,2]) |
                       (anatomical[:,1,k]&anatomical[:,0,2])).sum()) for k in (0,1)]
        groups = {}
        for label,a,b in (("story",0,2),("math",1,3),("same_ifg_math",0,3)):
            rows, endpoint, report = label_rows(g[:,:,a],g[:,:,b],field,ids)
            groups[label] = report
            arrays[bundle+"_"+label+"_rows"] = rows
            arrays[bundle+"_"+label+"_vertices"] = endpoint
        result["bundles"][bundle] = dict(tracks=len(ends), track_sha256=source_hash,
                                        anatomy_pairs=counts, gate_hits=g.any(1).sum(0).tolist(),
                                        groups=groups)
    folder = run / "subjects" / sid
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "pairs.npz", **arrays)
    SAVE(folder / "screen.json",result)
    return result


def totals(records):
    full = {}
    for b in pairs.BUNDLES:
        cohort = [r["bundles"][b] for r in records.values()]
        groups = {}
        for name in ("story","math","same_ifg_math"):
            all_rows = [r["groups"][name] for r in cohort]
            group = dict(pairs=sum(x["usable"] for x in all_rows),
                         subjects=sum(x["usable"]>0 for x in all_rows))
            for end in ("frontal","parietal"):
                valid = [x[end] for x in all_rows if x[end]["vertices"]>0]
                group[end] = dict(subjects=len(valid), vertex_count=sum(x["vertices"] for x in valid),
                                  story_gt_math=sum(x["delta_psc"]>0 for x in valid))
                for name_psc in ("story_psc","math_psc","delta_psc"):
                    group[end]["mean_" + name_psc] = (
                        float(np.mean([x[name_psc] for x in valid])) if valid else None
                    )
            groups[name] = group
        def coverage(second, minimum):
            return sum(r["groups"]["story"]["usable"]>=minimum and
                       r["groups"][second]["usable"]>=minimum for r in cohort)
        full[b] = dict(groups=groups, anatomy_pairs=np.sum([r["anatomy_pairs"] for r in cohort],0).tolist(),
                       gate_hits=np.sum([r["gate_hits"] for r in cohort],0).tolist(),
                       strict_both_subjects=coverage("math",1), strict_both_at_least_20=coverage("math",20),
                       same_ifg_both_subjects=coverage("same_ifg_math",1),
                       same_ifg_both_at_least_20=coverage("same_ifg_math",20))
    return full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run = parser.parse_args().run.resolve()
    os.environ["LD_LIBRARY_PATH"] = WB_ENV["LD_LIBRARY_PATH"]
    plan = READ(PILOT / "protocol.json")
    subjects = plan["tested"]
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run / "ALL_SCREENING_COMPLETE.json").exists():
            return
        pairs.status(run,"preflight")
        meta = extract(run)
        SAVE(run / "protocol.json",dict(atlas=meta, subjects=subjects,
             method="HCP pipeline v4.3.0 strain MSMSulc and Workbench spherical composition",
             threshold=THRESHOLD, max_endpoint_mm=pairs.MAX_DIST, min_cluster=pairs.MIN_COMPONENT,
             screen_code_sha256=DIGEST(Path(__file__)),
             command_sha256=DIGEST(run/"code/register_surface.sh"),
             msm_sha256=DIGEST(run/"bin/msm_ubuntu_v3"),
             config_sha256=DIGEST(run/"atlas/MSMSulcStrainFinalconf")))
        try:
            records = {"3001":screen(run,"3001")}
            SAVE(run / "preflight.json",records["3001"])
            pairs.status(run,"screening",passed=1,failed=0,total=len(subjects))
            failed = {}
            with ProcessPoolExecutor(max_workers=4) as pool:
                future = {pool.submit(screen,run,s):s for s in subjects if s!="3001"}
                for job in as_completed(future):
                    sid = future[job]
                    try:
                        records[sid] = job.result()
                    except Exception:
                        failed[sid] = traceback.format_exc()
                        print(failed[sid],flush=True)
                    pairs.status(run,"screening",passed=len(records),failed=len(failed),total=len(subjects))
            path = run / "summary.json"
            SAVE(path,dict(complete=not failed,atlas=meta,n=len(records),records=records,
                           totals=totals(records),failed=failed,training_launched=False))
            if not failed:
                SAVE(run/"ALL_SCREENING_COMPLETE.json",dict(complete=True,summary_sha256=DIGEST(path)))
            pairs.status(run,"complete" if not failed else "completed_with_errors",passed=len(records),failed=len(failed))
        except Exception:
            pairs.status(run,"failed",error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
