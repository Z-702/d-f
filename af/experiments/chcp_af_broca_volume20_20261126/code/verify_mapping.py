"""Verify paired records and quantify sampling-grid sensitivity."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

from compare_volume import CST, PARCELS, RESULT, TRACKS, cst, digest, mapper, read, save

NEAR = RESULT/"chcp_af_near_broca_pilot_20261126"


def quantiles(parts):
    values=np.concatenate(parts)
    values=values[np.isfinite(values)]
    return np.percentile(values,[25,50,75]).tolist() if len(values) else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    run=parser.parse_args().run.resolve()
    summary=read(run/"summary.json")
    assert summary["complete"] and len(summary["records"])==20
    assert read(run/"PILOT_COMPLETE.json")["summary_sha256"]==digest(run/"summary.json")
    near=read(NEAR/"summary.json")
    assert read(NEAR/"PILOT_COMPLETE.json")["summary_sha256"]==digest(NEAR/"summary.json")
    params=read(NEAR/"protocol.json")
    main_trim=params["trims_mm"].index(10)
    radius=params["radii_mm"].index(5)
    near_hashes={r["subject"]:r["candidates_sha256"] for r in near["cases"]}
    items={x["subject"]:x for x in read(TRACKS/"preparation_protocol.json")["items"]}
    matrix=np.zeros((4,4),int)
    native_matrix=np.zeros_like(matrix)
    hard=np.zeros((2,4),int)
    native_diff_endpoint=0
    num_endpoints=0
    near_jointly_matched=0
    dists={s:[] for s in ("agreed","flipped","surface_only","volume_only")}
    per_subject=[]
    for case in summary["records"]:
        sid=case["subject"]
        folder=run/"subjects"/sid
        paired=folder/"mapping_pairs.npz"
        assert digest(paired)==case["pairs_sha256"]
        with np.load(paired,allow_pickle=False) as z:
            i,a,b,geo,raw=(z[k] for k in ("source_streamline","surface_label","volume_label",
                                         "frontal_distance_to_roi_edge_mm","volume_endpoint_values"))
        assert np.array_equal(i,np.arange(len(i))) and len(i)==case["tracks"]
        cross=np.zeros_like(matrix)
        np.add.at(cross,(a+2,b+2),1)
        assert cross.tolist()==case["legacy_rule"]["confusion"]
        matrix+=cross
        both=(a>=0)&(b>=0)
        for name,mask in (("agreed",both&(a==b)),("flipped",both&(a!=b)),("surface_only",(a>=0)&(b<0)),
                          ("volume_only",(a<0)&(b>=0))):
            dists[name].append(geo[mask])

        track=Path(items[sid]["track"])
        assert digest(track)==items[sid]["track_sha256"]
        starts,ends=cst.read_endpoints(track)
        ids={name:int(index) for index,name,*_ in
             [l.split() for l in (run/"freesurfer_subjects"/sid/"aparc.broca_pilot.ctab").read_text().splitlines()]}
        mapper.LABEL_VALUES={offset+ids[name]:("broca" if name in PARCELS[:2] else "non_broca")
                             for name in PARCELS for offset in (1000,3000)}
        mapper.LABEL_IDS={"non_broca":0,"broca":1}
        wm_path=folder/"broca_wm_3mm.mgz"
        assert digest(wm_path)==case["volume_qa"]["native_volume_sha256"]
        native=nib.load(wm_path)
        native_results=mapper.classify_streamlines(starts,ends,native,np.asanyarray(native.dataobj))
        c=native_results["labels"]
        local=np.zeros_like(matrix)
        np.add.at(local,(c+2,b+2),1)
        native_matrix+=local
        both_volume=(c>=0)&(b>=0)
        native_diff_endpoint+=int(np.sum(raw!=np.c_[native_results["start_values"],native_results["end_values"]]))
        num_endpoints+=len(i)*2

        candidates=NEAR/"subjects"/sid/"candidate_fibers.npz"
        assert digest(candidates)==near_hashes[sid]
        with np.load(candidates,allow_pickle=False) as z:
            mask=z["near_broca_negative"][:,main_trim,radius]
            ids=z["source_streamline"]
            assert np.all(a[ids[mask]]==0)
            for group,include in enumerate((mask,mask&~z["near_roi_boundary"])):
                hard[group]+=np.bincount(b[ids[include]]+2,minlength=4)
        per_subject.append(dict(subject=sid,native_dwi_both=int(both_volume.sum()),
                                native_dwi_flips=int(((c!=b)&both_volume).sum()),
                                native_labelled=int((c>=0).sum()),dwi_labelled=int((b>=0).sum())))
    assert matrix.tolist()==summary["legacy_rule"]["confusion"]
    part=native_matrix[2:,2:]
    output=dict(verified=True,n=20,paired_track_count=int(matrix.sum()),
                mapping_matrix=matrix.tolist(),status_names=summary["labels"],
                frontal_boundary_geodesic_q25_q50_q75_mm={k:quantiles(v) for k,v in dists.items()},
                near_negative_mapped_by_volume={"without_boundary_buffer":hard[0].tolist(),
                                                "with_boundary_buffer":hard[1].tolist()},
                native_vs_dwi_volume_matrix=native_matrix.tolist(),
                native_vs_dwi_volume_label_agreement=float(np.trace(part)/part.sum()),
                exact_raw_voxel_label_endpoint_disagreements=native_diff_endpoint,total_endpoints=num_endpoints,
                subjects=per_subject)
    save(run/"verified_comparison.json",output)
    print({k:v for k,v in output.items() if k!="subjects"},flush=True)


if __name__=="__main__":
    main()
