"""Repeat the primary near-path checks after six one-millimeter rigid shifts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from near_broca import (
    GLOBAL_GRAY_MM, LOCAL_GRAY_MM, MAIN_TRIM, PILOT, RADII, RUN_MM, TRACKS, TRIMS,
    Neighborhood, aligned_surfaces, digest, longest_span, read, sampled, save,
)
from broca_pilot import cortical_rois

SHIFTS = np.concatenate((np.eye(3), -np.eye(3)))
COLUMNS = ["+R", "+A", "+S", "-R", "-A", "-S"]


def evaluate(run, record, item):
    sid=record["subject"]
    path=run/"subjects"/sid/"candidate_fibers.npz"
    assert digest(path)==record["candidates_sha256"]
    with np.load(path,allow_pickle=False) as data:
        eligible=data["near_broca_negative"][:,TRIMS.index(MAIN_TRIM),RADII.index(5)]
        original_ids=data["source_streamline"][eligible]
        sides=data["frontal_side"][eligible]
        groups=data["roi_group"][eligible]
        clean=~data["near_roi_boundary"][eligible]
    outcomes=np.zeros((len(original_ids),len(SHIFTS)),bool)
    if len(original_ids):
        fs,orig,white,pial,face,cortex,broca,region,outward,_,annot=aligned_surfaces(sid)
        zone=Neighborhood(fs,orig,white,cortex,broca,outward)
        dk,_,names=nib.freesurfer.read_annot(str(annot))
        names=[v.decode() for v in names]
        roi_groups,_=cortical_rois(white,face,dk,names,cortex)
        track=Path(item["track"])
        assert digest(track)==record["original_track_sha256"]
        selection={int(i):j for j,i in enumerate(original_ids)}
        paths=[]
        endpoints=[]
        for i,line in enumerate(nib.streamlines.load(str(track),lazy_load=True).streamlines):
            if i in selection:
                length,s,xyz=sampled(line)
                keep=(s>=MAIN_TRIM)&(s<=length-MAIN_TRIM+1e-6)
                endpoints.append(line[[0,-1]])
                paths.append(xyz[keep])
        edges=np.r_[0,np.cumsum([len(p) for p in paths])]
        xyz=np.concatenate(paths)
        endpoints=np.asarray(endpoints)
        assert endpoints.shape==(len(original_ids),2,3)
        row=np.arange(len(endpoints))
        for j,delta in enumerate(SHIFTS):
            d,v=zone.cortical_tree.query(endpoints + delta)
            observed=np.where(d<=3,roi_groups[zone.cortex_ids[v]],0)
            anatomy=(observed[row,sides]==groups)&(observed[row,1-sides]==0)
            broca_dist,wm,gray,under=zone.sample(xyz+delta)
            hit=(broca_dist<=5)&under
            local=(broca_dist<=max(RADII))&gray
            for i in np.flatnonzero(anatomy):
                view=slice(edges[i],edges[i+1])
                outcomes[i,j]=(longest_span(hit[view])>=RUN_MM and
                               longest_span(local[view])<LOCAL_GRAY_MM and
                               longest_span(gray[view])<GLOBAL_GRAY_MM)
    return dict(subject=sid,primary_candidates=len(original_ids),retained_each_shift=outcomes.sum(0).tolist(),
                retained_all_six=int(outcomes.all(1).sum()), primary_buffered=int(clean.sum()),
                retained_buffered_each_shift=outcomes[clean].sum(0).tolist(),
                retained_buffered_all_six=int(outcomes[clean].all(1).sum()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    run=parser.parse_args().run.resolve()
    result=read(run/"summary.json")
    assert read(run/"PILOT_COMPLETE.json")["summary_sha256"]==digest(run/"summary.json")
    items={x["subject"]:x for x in read(TRACKS/"preparation_protocol.json")["items"]}
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(evaluate,run,case,items[case["subject"]]) for case in result["cases"]]
        cases=[job.result() for job in jobs]
    totals={}
    for key in cases[0]:
        if key!="subject":
            totals[key]=np.sum([r[key] for r in cases],axis=0).tolist()
    save(run/"registration_sensitivity_1mm.json",dict(shift_directions=COLUMNS, magnitude_mm=1,
                                                       radius_mm=5, trim_mm=MAIN_TRIM,
                                                       totals=totals, cases=cases,
                                                       assessment="fixed-segmentation shift sensitivity"))
    print(totals,flush=True)


if __name__=="__main__":
    main()
