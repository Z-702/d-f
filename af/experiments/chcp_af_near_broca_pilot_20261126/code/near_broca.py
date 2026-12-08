"""Find AF paths that pass through segmented white matter near Broca."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import gzip
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

PILOT = Path("/data01/zixi/ISBI/result/chcp_af_freesurfer_broca_pilot_20261126")
sys.path.insert(0, str(PILOT / "code"))
from broca_pilot import RAW, TRACKS, digest, read, save, geodesic

RADII = (3, 5, 8)
TRIMS = (5, 10, 15)
MAIN_TRIM = 10
STEP = .5
RUN_MM = 2.
EROSION_MM = 1.
INWARD_MM = .25
LOCAL_GRAY_MM = 1.
GLOBAL_GRAY_MM = 2.
ROI_NAMES = ("parsopercularis", "parstriangularis", "parsorbitalis", "precentral")
WORKERS = 4


def aligned_surfaces(sid):
    base = RAW / sid / "T1w"
    fs = base / sid
    left = nib.load(base / "Native" / f"{sid}.L.white.native.surf.gii")
    outer = nib.load(base / "Native" / f"{sid}.L.pial.native.surf.gii")
    white, face = left.agg_data("pointset"), left.agg_data("triangle")
    pial = outer.agg_data("pointset")
    assert np.array_equal(face, outer.agg_data("triangle"))
    orig = nib.load(fs / "mri/orig.mgz")
    tkras, fs_face = nib.freesurfer.read_geometry(str(fs / "surf/lh.white"))
    xyz = nib.affines.apply_affine(orig.affine @ np.linalg.inv(orig.header.get_vox2ras_tkr()), tkras)
    error = float(np.linalg.norm(xyz-white, axis=1).max())
    assert error < .01 and np.array_equal(np.sort(fs_face,axis=1), np.sort(face,axis=1))
    annot = fs / "label/lh.aparc.annot"
    dk, _, names = nib.freesurfer.read_annot(str(annot))
    names = [n.decode() for n in names]
    cortex = np.zeros(len(white), bool)
    cortex[nib.freesurfer.read_label(str(fs / "label/lh.cortex.label"))] = True
    region = np.select([dk == names.index(name) for name in ROI_NAMES], [1, 2, 3, 4])
    broca = cortex & ((region==1) | (region==2))
    outward = pial - white
    thickness = np.linalg.norm(outward, axis=1)
    assert np.isfinite(thickness).all() and np.median(thickness[broca]) > 1
    np.divide(outward, thickness[:, None], out=outward, where=thickness[:,None]>0)
    return fs, orig, white, pial, face, cortex, broca, region, outward, error, annot


class Neighborhood:
    def __init__(self, fs, orig, white, cortex, broca, outward):
        seg_img = nib.load(fs / "mri/aseg.mgz")
        ribbon_img = nib.load(fs / "mri/ribbon.mgz")
        for image in (seg_img, ribbon_img):
            assert image.shape == orig.shape and np.allclose(image.affine, orig.affine, atol=1e-4)
        self.seg = np.asanyarray(seg_img.dataobj)
        self.ribbon = np.asanyarray(ribbon_img.dataobj)
        self.i2w = seg_img.affine
        self.w2i = np.linalg.inv(self.i2w)
        voxel_mm = np.asarray(seg_img.header.get_zooms())
        assert np.allclose(self.i2w[:3,:3].T @ self.i2w[:3,:3], np.diag(voxel_mm**2), atol=1e-4)
        broca_ijk = nib.affines.apply_affine(self.w2i, white[broca])
        pad = np.ceil((max(RADII)+4)/voxel_mm).astype(int)
        self.lo = np.maximum(0, np.floor(broca_ijk.min(0)).astype(int)-pad)
        hi = np.minimum(self.seg.shape, np.ceil(broca_ijk.max(0)).astype(int)+pad+1)
        region = tuple(slice(l,h) for l,h in zip(self.lo,hi))
        self.wm = (self.seg[region] == 2) & (self.ribbon[region] == 2)
        self.core = distance_transform_edt(self.wm, sampling=voxel_mm) > EROSION_MM
        self.white = white
        self.outward = outward
        self.broca = broca
        self.cortex_ids = np.flatnonzero(cortex)
        self.cortical_tree = cKDTree(white[cortex])
        self.broca_tree = cKDTree(white[broca])
        self.voxel_mm = voxel_mm

    def sample(self, xyz):
        voxel = np.rint(nib.affines.apply_affine(self.w2i, xyz)).astype(int)
        in_grid = ((voxel >= 0) & (voxel < np.asarray(self.seg.shape))).all(1)
        seg = np.zeros(len(xyz), np.uint16)
        ribbon = np.zeros(len(xyz), np.uint8)
        seg[in_grid] = self.seg[tuple(voxel[in_grid].T)]
        ribbon[in_grid] = self.ribbon[tuple(voxel[in_grid].T)]
        gray = ((seg==3) | (ribbon==3))
        both_wm = (seg==2) & (ribbon==2)
        relative = voxel - self.lo
        local = ((relative >= 0)&(relative < np.asarray(self.core.shape))).all(1)
        interior = np.zeros(len(xyz), bool)
        interior[local] = self.core[tuple(relative[local].T)]
        assert np.all(both_wm[interior])
        broca_dist, _ = self.broca_tree.query(xyz)
        under = np.zeros(len(xyz), bool)
        near = np.flatnonzero(interior & (broca_dist <= max(RADII)))
        if len(near):
            _, near_vertex = self.cortical_tree.query(xyz[near])
            vertex = self.cortex_ids[near_vertex]
            inward = np.einsum("ij,ij->i", xyz[near]-self.white[vertex], self.outward[vertex])
            under[near] = self.broca[vertex] & (inward <= -INWARD_MM)
        return broca_dist, both_wm, gray, under

    def voxels_for_plot(self):
        ijk = np.argwhere(self.core) + self.lo
        points = nib.affines.apply_affine(self.i2w, ijk)
        dist, wm, gray, under = self.sample(points)
        assert np.all(wm[under]) and not np.any(gray[under])
        keep = under & (dist <= max(RADII))
        return points[keep], dist[keep]


def boundary_geodesic(white, face, cortex, broca):
    edges = np.concatenate([face[:, ij] for ij in ([0,1],[0,2],[1,2])])
    edges = np.unique(np.sort(edges,axis=1),axis=0)
    edges = edges[cortex[edges].all(1)]
    length = np.linalg.norm(white[edges[:,0]]-white[edges[:,1]],axis=1)
    seeds = np.unique(edges[broca[edges].sum(1)==1])
    assert len(seeds) > 0
    return geodesic(edges,length,seeds,len(white),np.inf)


def arc_length(line):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(line,axis=0).astype(np.float64),axis=1))]


def sampled(line):
    positions, idx = np.unique(arc_length(line),return_index=True)
    queries = np.arange(min(TRIMS), max(min(TRIMS), positions[-1]-min(TRIMS)+1e-6), STEP)
    points = np.column_stack([np.interp(queries,positions,line[idx,k]) for k in range(3)])
    return positions[-1], queries, points


def longest_span(eligible):
    edges = np.flatnonzero(np.diff(np.r_[False,eligible,False]))
    return max(0, int((edges[1::2]-edges[0::2]).max())-1)*STEP if len(edges) else 0.


def quantiles(a):
    a=np.asarray(a)
    a=a[np.isfinite(a)]
    return [float(q) for q in np.percentile(a,[10,25,50,75,90])] if len(a) else None


def describe(arrays, rows):
    endpoint=arrays["frontal_xyz_ras_mm"][rows]
    return dict(n=int(rows.sum()),
                roi_counts=np.bincount(arrays["dk_roi_code"][rows],minlength=len(ROI_NAMES)+1)[1:].tolist(),
                length_mm=quantiles(arrays["length_mm"][rows]),
                min_distance_to_broca_white_vertex_mm=quantiles(arrays["min_interior_distance_mm"][rows]),
                frontal_geodesic_to_broca_boundary_mm=quantiles(arrays["frontal_broca_boundary_mm"][rows]),
                frontal_xyz_ras_mm=[quantiles(endpoint[:,k]) for k in range(3)],
                gray_flag=int(arrays["possible_gray_crossing"][rows,TRIMS.index(MAIN_TRIM)].sum()))


def process(run, previous, item):
    sid=previous["subject"]
    track_path=Path(item["track"])
    assert digest(track_path)==item["track_sha256"]==previous["track_sha256"]
    source=PILOT/"subjects"/sid/"frontal_assignments.npz"
    assert digest(source)==previous["assignment_sha256"]
    with np.load(source,allow_pickle=False) as z:
        arrays={f:z[f] for f in z.files}
    ids=arrays["source_streamline"]
    assert len(np.unique(ids))==len(ids) and np.all(np.diff(ids)>0)
    roi_group=arrays["roi_group"]
    pos=roi_group==1
    neg=~pos
    fs,orig,white,pial,face,cortex,broca,region,outward,error,annot=aligned_surfaces(sid)
    assert digest(annot)==previous["annotation_sha256"]
    vertices=arrays["frontal_vertex"]
    dk=region[vertices]
    assert np.array_equal(broca[vertices],pos)
    assert np.array_equal(dk==3,roi_group==2) and np.array_equal(dk==4,roi_group==3)
    arrays["dk_roi_code"]=dk.astype(np.uint8)
    arrays["frontal_broca_boundary_mm"]=boundary_geodesic(white,face,cortex,broca)[vertices].astype(np.float32)
    zone=Neighborhood(fs,orig,white,cortex,broca,outward)
    zones, zone_dist=zone.voxels_for_plot()
    assert all(np.any(zone_dist<=d) for d in RADII)
    footprint=np.array([np.sum(zone_dist<=d) for d in RADII])
    rows_by_id={int(row):i for i,row in enumerate(ids)}
    spatial=np.zeros((len(ids),3),np.float32)
    stacks=[]
    distances=[]
    lengths=np.zeros(len(ids))
    tracked=0
    for i,line in enumerate(nib.streamlines.load(str(track_path),lazy_load=True).streamlines):
        tracked+=1
        index=rows_by_id.get(i)
        if index is not None:
            spatial[index]=line[0] if arrays["frontal_side"][index]==0 else line[-1]
            lengths[index], s, points=sampled(line)
            distances.append(s)
            stacks.append(points)
    assert tracked==previous["tracked"] and len(stacks)==len(ids) and np.all(lengths>0)
    nearest_distance, cortical_index=zone.cortical_tree.query(spatial)
    assert np.array_equal(zone.cortex_ids[cortical_index],vertices)
    np.testing.assert_allclose(nearest_distance, arrays["frontal_distance_mm"], atol=1e-5, rtol=0)
    arrays["frontal_xyz_ras_mm"]=spatial
    arrays["length_mm"]=lengths.astype(np.float32)
    sizes=np.r_[0,np.cumsum([len(v) for v in stacks])]
    distance, wm, gray, under=zone.sample(np.concatenate(stacks))
    reach=np.zeros((len(ids),len(TRIMS),len(RADII)),np.float32)
    loose_reach=np.zeros_like(reach)
    spatial_reach=np.zeros_like(reach)
    danger=np.zeros((len(ids),len(TRIMS)),bool)
    minimum=np.full((len(ids),len(TRIMS)),np.nan,np.float32)
    for i,s in enumerate(distances):
        if not len(s):
            continue
        k=slice(sizes[i],sizes[i+1])
        for t,trim in enumerate(TRIMS):
            inside=(s>=trim) & (s<=lengths[i]-trim+1e-6)
            if not inside.any():
                continue
            dist, gray_local=distance[k], gray[k]
            minimum[i,t]=dist[inside].min()
            danger[i,t]=(longest_span(inside & gray_local & (dist<=max(RADII)))>=LOCAL_GRAY_MM or
                         longest_span(inside & gray_local)>=GLOBAL_GRAY_MM)
            for v,d in enumerate(RADII):
                range_mask=inside & (dist<=d)
                spatial_reach[i,t,v]=longest_span(range_mask)
                loose_reach[i,t,v]=longest_span(range_mask & wm[k])
                reach[i,t,v]=longest_span(range_mask & under[k])
    arrays["interior_run_under_broca_wm_mm"]=reach
    arrays["interior_run_near_broca_raw_wm_mm"]=loose_reach
    arrays["interior_run_within_distance_mm"]=spatial_reach
    arrays["min_interior_distance_mm"]=minimum[:,TRIMS.index(MAIN_TRIM)]
    arrays["min_interior_distance_other_trims_mm"]=minimum
    arrays["possible_gray_crossing"]=danger
    qualified=reach>=RUN_MM
    negative=neg[:,None,None] & qualified & ~danger[:,:,None]
    arrays["near_broca_negative"]=negative
    assert np.all(~negative[pos]) and np.all((reach>=RUN_MM)<= (loose_reach>=RUN_MM))
    folder=run/"subjects"/sid
    folder.mkdir(parents=True,exist_ok=True)
    cache=folder/"candidate_fibers.npz"
    np.savez_compressed(cache,**arrays)
    stats=[]
    for buffered in (False,True):
        reliable=~arrays["near_roi_boundary"] if buffered else np.ones(len(ids),bool)
        for t,trim in enumerate(TRIMS):
            for v,d in enumerate(RADII):
                raw=neg & reliable
                putative=raw & qualified[:,t,v]
                hard=negative[:,t,v] & reliable
                stats.append(dict(buffered=buffered, trim_mm=trim, radius_mm=d,
                                  positive=int((pos & reliable).sum()), ordinary_negative=int(raw.sum()),
                                  near_broca_negative=int(hard.sum()),
                                  ordinary_without_near=int((raw & ~hard).sum()),
                                  near_fraction=float(hard.sum()/raw.sum()) if raw.any() else None,
                                  spatial_distance_only=int((raw & (spatial_reach[:,t,v]>=RUN_MM)).sum()),
                                  wm_without_topology_or_erosion=int((raw & (loose_reach[:,t,v]>=RUN_MM)).sum()),
                                  pre_gray_gate=int(putative.sum()), rejected_for_gray=int((putative & danger[:,t]).sum()),
                                  near_by_roi=np.bincount(dk[hard],minlength=5)[1:].tolist()))
    main=TRIMS.index(MAIN_TRIM)
    distribution=[]
    for buffered in (False,True):
        use=~arrays["near_roi_boundary"] if buffered else np.ones(len(ids),bool)
        distribution.append(dict(buffered=buffered, positive=describe(arrays,pos & use),
                                 ordinary_negative=describe(arrays,neg & use),
                                 near_by_radius={str(d):describe(arrays,negative[:,main,k]&use)
                                                 for k,d in enumerate(RADII)}))
    proof=dict(subject=sid,original_track_sha256=digest(track_path),input_labels_sha256=digest(source),
               candidates_sha256=digest(cache), surface_agreement_max_mm=error,
               wm_voxels=footprint.tolist(), aseg_sha256=digest(fs/"mri/aseg.mgz"),
               ribbon_sha256=digest(fs/"mri/ribbon.mgz"), counts=stats, distributions=distribution)
    save(folder/"summary.json",proof)
    print(sid, [(v["radius_mm"],v["near_broca_negative"]) for v in stats if v["trim_mm"]==MAIN_TRIM and not v["buffered"]],flush=True)
    return proof


def reports(run, cases):
    count_keys=("positive","ordinary_negative","near_broca_negative","ordinary_without_near",
                "spatial_distance_only","wm_without_topology_or_erosion","pre_gray_gate","rejected_for_gray")
    flat=[dict(subject=r["subject"],**v) for r in cases for v in r["counts"]]
    keys=list(flat[0])
    with (run/"subject_counts.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    totals=[]
    groups=[(b,t,r) for b in (False,True) for t in TRIMS for r in RADII]
    for buffered,trim,radius in groups:
        rows=[r for r in flat if (r["buffered"],r["trim_mm"],r["radius_mm"])==(buffered,trim,radius)]
        check={k:sum(v[k] for v in rows) for k in count_keys}
        totals.append(dict(buffered=buffered,trim_mm=trim,radius_mm=radius,**check,
                           near_fraction=check["near_broca_negative"]/check["ordinary_negative"],
                           near_subjects=sum(v["near_broca_negative"]>0 for v in rows),
                           near_at_least_20_subjects=sum(v["near_broca_negative"]>=20 for v in rows),
                           median_near_per_subject=float(np.median([v["near_broca_negative"] for v in rows])),
                           near_by_roi=np.sum([r["near_by_roi"] for r in rows],axis=0).tolist()))
    return totals


def export_ids(run, cases):
    path=run/"candidate_ids.csv.gz"
    temp=path.with_suffix(".tmp")
    with gzip.open(temp,"wt",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(["subject","source_streamline_0based","frontal_roi","frontal_end_0_or_1",
                         "category","within_2mm_of_roi_boundary","internal_gray_flag",
                         *[f"near_negative_radius_{d}mm" for d in RADII]])
        for case in cases:
            sid=case["subject"]
            with np.load(run/"subjects"/sid/"candidate_fibers.npz",allow_pickle=False) as z:
                trim=TRIMS.index(MAIN_TRIM)
                for i,row in enumerate(z["source_streamline"]):
                    pass_flags=z["near_broca_negative"][i,trim]
                    group="positive" if z["roi_group"][i]==1 else "ordinary_negative"
                    writer.writerow([sid,row,ROI_NAMES[z["dk_roi_code"][i]-1],z["frontal_side"][i],group,
                                     int(z["near_roi_boundary"][i]),int(z["possible_gray_crossing"][i,trim]),
                                     *map(int,pass_flags)])
    temp.replace(path)
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    run=args.run.resolve()
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/"PILOT_COMPLETE.json").is_file():
            return
        pilot=PILOT/"summary.json"
        assert read(PILOT/"PILOT_COMPLETE.json")["summary_sha256"]==digest(pilot)
        cases=read(pilot)["records"]
        assert len({case["subject"] for case in cases})==20
        source=TRACKS/"preparation_protocol.json"
        items={r["subject"]:r for r in read(source)["items"]}
        plan=dict(base_sha256=digest(pilot),code_sha256=digest(Path(__file__)),
                  source_sha256=digest(source),subjects=[r["subject"] for r in cases],
                  radii_mm=RADII, trims_mm=TRIMS, primary_trim_mm=MAIN_TRIM,
                  sampling_step_mm=STEP, minimum_continuous_passage_mm=RUN_MM,
                  white_matter_erosion_mm=EROSION_MM, minimum_inward_mm=INWARD_MM,
                  local_gray_span_mm=LOCAL_GRAY_MM, global_gray_span_mm=GLOBAL_GRAY_MM,
                  input_labels="original 3mm native FreeSurfer endpoints and original optional ROI-boundary QC",
                  distance="nearest Broca white-surface vertex after 0.5 mm arc-length sampling",
                  roi_names=ROI_NAMES,gpus=0)
        save(run/"protocol.json",plan)
        all_results={}
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            pending={pool.submit(process,run,c,items[c["subject"]]):c["subject"] for c in cases}
            for task in as_completed(pending):
                result=task.result()
                all_results[result["subject"]]=result
        ordered=[all_results[s] for s in plan["subjects"]]
        totals=reports(run,ordered)
        ids=export_ids(run,ordered)
        from render_near_broca import render
        plotted=render(run,ordered,items)
        path=run/"summary.json"
        save(path,dict(complete=True,subjects=len(ordered),totals=totals,cases=ordered,
                       qc_plots=plotted,protocol_sha256=digest(run/"protocol.json")))
        save(run/"PILOT_COMPLETE.json",dict(complete=True,summary_sha256=digest(path),ids_sha256=digest(ids),
                                               counts_sha256=digest(run/"subject_counts.csv")))


if __name__=="__main__":
    main()
