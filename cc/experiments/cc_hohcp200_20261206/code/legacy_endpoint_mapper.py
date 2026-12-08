#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
from collections import Counter

import nibabel as nib
import numpy as np
from scipy import ndimage


LABEL_VALUES = {
    1034: "hand",
    2034: "hand",
    1035: "face",
    2035: "face",
    1036: "trunk",
    2036: "trunk",
    1037: "leg",
    2037: "leg",
}

LABEL_IDS = {
    "face": 0,
    "hand": 1,
    "leg": 2,
    "trunk": 3,
}


def run(cmd, env=None):
    subprocess.run(cmd, check=True, env=env)


def read_tck_endpoints(path):
    with open(path, "rb") as f:
        offset = None
        count = None
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"No END marker found in {path}")
            text = line.decode("utf-8", errors="ignore").strip()
            if text.startswith("file:"):
                offset = int(text.split()[-1])
            elif text.startswith("count:"):
                try:
                    count = int(text.split(":", 1)[1])
                except ValueError:
                    count = None
            elif text == "END":
                break
        if offset is None:
            raise RuntimeError(f"No file offset found in {path}")
        f.seek(offset)
        points = np.fromfile(f, dtype="<f4").reshape(-1, 3)

    finite = np.isfinite(points).all(axis=1)
    separators = np.flatnonzero(~finite)
    starts = []
    ends = []
    prev = 0
    for sep in separators:
        if sep - prev >= 2:
            starts.append(points[prev].copy())
            ends.append(points[sep - 1].copy())
        prev = sep + 1

    starts = np.asarray(starts, dtype=np.float32)
    ends = np.asarray(ends, dtype=np.float32)
    if count is not None and count != len(starts):
        raise RuntimeError(f"TCK count mismatch for {path}: header={count}, parsed={len(starts)}")
    return starts, ends


def dilate_label_image(data, iterations):
    if iterations <= 0:
        return data.copy()

    label_values = np.asarray(list(LABEL_VALUES), dtype=np.int32)
    out = data.copy()
    original = np.isin(out, label_values)
    mask = original.copy()
    structure = ndimage.generate_binary_structure(3, 1)

    # For each newly grown voxel, copy the nearest original motor ROI label.
    _, nearest = ndimage.distance_transform_edt(~original, return_indices=True)
    for _ in range(iterations):
        grown = ndimage.binary_dilation(mask, structure=structure) & ~mask
        coords = np.argwhere(grown)
        if coords.size == 0:
            break
        src = tuple(nearest[:, coords[:, 0], coords[:, 1], coords[:, 2]])
        out[coords[:, 0], coords[:, 1], coords[:, 2]] = data[src]
        mask |= grown
    return out


def sample_values(points, image, data):
    inv_affine = np.linalg.inv(image.affine)
    homogeneous = np.c_[points, np.ones(len(points), dtype=np.float32)]
    ijk = np.rint(homogeneous @ inv_affine.T)[:, :3].astype(np.int64)
    shape = np.asarray(data.shape, dtype=np.int64)
    inside = np.all((ijk >= 0) & (ijk < shape), axis=1)
    values = np.zeros(len(points), dtype=np.int32)
    q = ijk[inside]
    values[inside] = data[q[:, 0], q[:, 1], q[:, 2]]
    return values, inside


def classify_streamlines(starts, ends, image, data):
    start_values, start_inside = sample_values(starts, image, data)
    end_values, end_inside = sample_values(ends, image, data)

    labels = np.full(len(starts), -1, dtype=np.int64)
    roi_values = np.zeros(len(starts), dtype=np.int32)
    status = np.full(len(starts), "unlabeled", dtype=object)

    for idx, (a, b) in enumerate(zip(start_values, end_values)):
        names = []
        values = []
        for value in (int(a), int(b)):
            if value in LABEL_VALUES:
                names.append(LABEL_VALUES[value])
                values.append(value)
        unique_names = sorted(set(names))
        if len(unique_names) == 1:
            name = unique_names[0]
            labels[idx] = LABEL_IDS[name]
            roi_values[idx] = values[0]
            status[idx] = "labeled"
        elif len(unique_names) > 1:
            labels[idx] = -2
            status[idx] = "ambiguous"

    return {
        "labels": labels,
        "roi_values": roi_values,
        "status": status,
        "start_values": start_values,
        "end_values": end_values,
        "start_inside": start_inside,
        "end_inside": end_inside,
    }


def process_hemi(subject, hemi, tck_path, roi_image, roi_data, output_dir):
    starts, ends = read_tck_endpoints(tck_path)
    result = classify_streamlines(starts, ends, roi_image, roi_data)

    labels = result["labels"]
    valid = np.flatnonzero(labels >= 0).astype(np.int64)
    ambiguous = np.flatnonzero(labels == -2).astype(np.int64)
    unlabeled = np.flatnonzero(labels == -1).astype(np.int64)

    prefix = os.path.join(output_dir, f"CST_{hemi}")
    np.save(prefix + "_labels_all.npy", labels)
    np.save(prefix + "_valid_indices.npy", valid)
    np.save(prefix + "_valid_labels.npy", labels[valid])
    np.save(prefix + "_ambiguous_indices.npy", ambiguous)
    np.save(prefix + "_unlabeled_indices.npy", unlabeled)
    np.save(prefix + "_endpoint_roi_values.npy", np.c_[result["start_values"], result["end_values"]])

    counts = Counter()
    for label in labels[valid]:
        label_name = next(name for name, idx in LABEL_IDS.items() if idx == int(label))
        counts[label_name] += 1

    return {
        "hemi": hemi,
        "tck_path": tck_path,
        "streamlines": int(len(labels)),
        "labeled": int(len(valid)),
        "unlabeled": int(len(unlabeled)),
        "ambiguous": int(len(ambiguous)),
        "labeled_fraction": float(len(valid) / len(labels)) if len(labels) else 0.0,
        "class_counts": dict(sorted(counts.items())),
        "start_inside_fraction": float(result["start_inside"].mean()) if len(labels) else 0.0,
        "end_inside_fraction": float(result["end_inside"].mean()) if len(labels) else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True)
    parser.add_argument("--chcp-root", default="/data01/zixi/ISBI/dataset/chcp_unzip")
    parser.add_argument("--tract-root", default="/data01/zixi/ISBI/result/chcp_cst_tract")
    parser.add_argument("--roi-root", default="/data01/zixi/ISBI/result/chcp_label/roi_label")
    parser.add_argument("--output-root", default="/data01/zixi/ISBI/result/chcp_cst_map_label")
    parser.add_argument("--freesurfer-home", default="/data01/software/freesurfer")
    parser.add_argument("--dilation", type=int, default=2)
    args = parser.parse_args()

    subject = args.subject
    subject_dir = os.path.join(args.chcp_root, subject, "T1w", subject)
    diffusion_ref = os.path.join(args.chcp_root, subject, "T1w", "Diffusion", "data.nii.gz")
    reg = os.path.join(subject_dir, "mri", "transforms", "1mm2hires.dat")
    roi_mgz = os.path.join(args.roi_root, subject, "motor_cortex.mgz")
    output_dir = os.path.join(args.output_root, subject)
    os.makedirs(output_dir, exist_ok=True)

    roi_diff = os.path.join(output_dir, "motor_cortex_in_diffusion.nii.gz")
    env = os.environ.copy()
    env["FREESURFER_HOME"] = args.freesurfer_home
    env["SUBJECTS_DIR"] = os.path.join(args.chcp_root, subject, "T1w")
    env["PATH"] = os.path.join(args.freesurfer_home, "bin") + os.pathsep + env.get("PATH", "")

    run([
        os.path.join(args.freesurfer_home, "bin", "mri_vol2vol"),
        "--mov", roi_mgz,
        "--targ", diffusion_ref,
        "--reg", reg,
        "--nearest",
        "--o", roi_diff,
    ], env=env)

    roi_image = nib.load(roi_diff)
    diffusion_image = nib.load(diffusion_ref)
    if roi_image.shape[:3] != diffusion_image.shape[:3] or not np.allclose(roi_image.affine, diffusion_image.affine):
        raise RuntimeError("Resampled ROI does not match diffusion reference geometry")

    raw_roi = np.asanyarray(roi_image.dataobj).astype(np.int32)
    roi_data = dilate_label_image(raw_roi, args.dilation)
    dilated_roi_path = os.path.join(output_dir, f"motor_cortex_in_diffusion_dil{args.dilation}.nii.gz")
    nib.save(nib.Nifti1Image(roi_data, roi_image.affine, roi_image.header), dilated_roi_path)

    hemi_summaries = []
    for hemi in ("left", "right", "bilateral"):
        tck = os.path.join(args.tract_root, subject, "tractseg", "tracking_cst_200k", f"CST_{hemi}.tck")
        hemi_summaries.append(process_hemi(subject, hemi, tck, roi_image, roi_data, output_dir))

    label_names = np.asarray(["face", "hand", "leg", "trunk"], dtype="S")
    np.save(os.path.join(output_dir, "label_names.npy"), label_names)

    roi_counts = {
        str(value): int((raw_roi == value).sum())
        for value in sorted(LABEL_VALUES)
    }
    roi_counts_dilated = {
        str(value): int((roi_data == value).sum())
        for value in sorted(LABEL_VALUES)
    }
    summary = {
        "subject": subject,
        "dilation_voxels": args.dilation,
        "label_ids": LABEL_IDS,
        "label_values": {str(k): v for k, v in LABEL_VALUES.items()},
        "diffusion_reference": diffusion_ref,
        "source_roi": roi_mgz,
        "registration": reg,
        "resampled_roi": roi_diff,
        "dilated_roi": dilated_roi_path,
        "roi_shape": list(roi_image.shape[:3]),
        "roi_affine": roi_image.affine.tolist(),
        "diffusion_shape": list(diffusion_image.shape[:3]),
        "diffusion_affine": diffusion_image.affine.tolist(),
        "roi_counts": roi_counts,
        "roi_counts_dilated": roi_counts_dilated,
        "hemispheres": hemi_summaries,
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
