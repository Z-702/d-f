#!/usr/bin/env python3
import argparse
import io
import json
import os
import subprocess
import tempfile
import time

import h5py
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from fast_mni_warp import BatchFslWarp


LABEL_NAMES = np.asarray(["face", "hand", "leg", "trunk"], dtype="S")


def transform_points_fsl(points, img2stdcoord, source_image, standard_image, warp):
    buffer = io.StringIO()
    np.savetxt(buffer, points, fmt="%.7f")
    command = [
        img2stdcoord,
        "-img", source_image,
        "-std", standard_image,
        "-warp", warp,
        "-mm", "-",
    ]
    result = subprocess.run(
        command,
        input=buffer.getvalue(),
        text=True,
        capture_output=True,
        check=True,
    )
    transformed = np.fromstring(result.stdout, sep=" ", dtype=np.float64)
    if transformed.size != points.size:
        raise RuntimeError(
            f"FSL returned {transformed.size // 3} points for {len(points)} inputs. "
            f"stderr: {result.stderr[-1000:]}"
        )
    return transformed.reshape(-1, 3)


class FslForwardWarp:
    def __init__(self, tool, source, standard, warp):
        self.arguments = (tool, source, standard, warp)
    def transform(self, points):
        return transform_points_fsl(points, *self.arguments)


class VectorizedFslWarp:
    def __init__(self, inverse_warp):
        image = nib.load(inverse_warp)
        self.affine_inverse = np.linalg.inv(image.affine)
        self.field = np.asanyarray(image.dataobj).astype(np.float32)
        if self.field.ndim != 4 or self.field.shape[-1] != 3:
            raise RuntimeError(f"Expected a 3-vector warp field, got {self.field.shape}")

    def transform(self, points):
        voxels = nib.affines.apply_affine(self.affine_inverse, points)
        shape = np.asarray(self.field.shape[:3], dtype=np.float64)
        inside = np.all((voxels >= 0) & (voxels <= shape - 1), axis=1)
        if not inside.all():
            raise RuntimeError(
                f"{np.sum(~inside)} streamline points fall outside the inverse warp grid"
            )
        displacement = np.column_stack(
            [
                map_coordinates(
                    self.field[..., axis], voxels.T, order=1, mode="nearest"
                )
                for axis in range(3)
            ]
        )
        # FSL nonlinear fields use a neurological x-axis convention internally.
        displacement[:, 0] *= -1.0
        return np.asarray(points, dtype=np.float64) + displacement


def resample_streamline(points, number_of_points):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return np.repeat(points[:1], number_of_points, axis=0).astype(np.float32)

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.r_[0.0, np.cumsum(segment_lengths)]
    keep = np.r_[True, np.diff(distance) > 1e-8]
    points = points[keep]
    distance = distance[keep]
    if len(points) == 1 or distance[-1] <= 1e-8:
        return np.repeat(points[:1], number_of_points, axis=0).astype(np.float32)

    samples = np.linspace(0.0, distance[-1], number_of_points)
    output = np.column_stack(
        [np.interp(samples, distance, points[:, axis]) for axis in range(3)]
    )
    return output.astype(np.float32)


def transform_and_resample_batch(streamlines, transformer, number_of_points):
    lengths = np.fromiter((len(streamline) for streamline in streamlines), dtype=np.int64)
    all_points = np.concatenate(streamlines, axis=0)
    transformed = transformer.transform(all_points)
    offsets = np.r_[0, np.cumsum(lengths)]
    features = np.empty((len(streamlines), number_of_points, 3), dtype=np.float32)
    for index in range(len(streamlines)):
        features[index] = resample_streamline(
            transformed[offsets[index] : offsets[index + 1]], number_of_points
        )
    return features


def validate_batch_warp(tck_path, valid_indices, transformer, tool, source, standard, warp, tolerance):
    """Independent FSL direct-map roundtrip over both ends and track interiors.

    FSL img2stdcoord itself uses a regularised approximate inverse (inv_coord in
    the installed warpfns.h). Its output is reported, not treated as exact roots.
    std2imgcoord evaluates the original pull field without that inverse solve.
    """
    header = nib.streamlines.load(tck_path, lazy_load=True).header
    raw = np.memmap(tck_path, mode='r', dtype='<f4', offset=int(header['_offset_data'])).reshape(-1, 3)
    sep = np.flatnonzero(~np.isfinite(raw).all(1))
    start = np.r_[0, sep[:-1] + 1]
    length = sep - start
    good = length >= 2
    start, length = start[good], length[good]
    assert len(start) == int(header['count'])
    ids = valid_indices[np.linspace(0, len(valid_indices) - 1, min(512, len(valid_indices)), dtype=int)]
    points = np.concatenate([raw[start[ids]], raw[start[ids] + length[ids] - 1], raw[start[ids] + length[ids] // 2]])
    fast = transformer.transform(points)
    direct_tool = os.path.join(os.path.dirname(tool), 'std2imgcoord')
    back = transform_points_fsl(fast, direct_tool, source, standard, warp)
    error = np.linalg.norm(back - points, axis=1)
    if not np.isfinite(back).all() or error.max() > tolerance:
        raise RuntimeError('Independent FSL direct-map roundtrip failed: %.9f mm (limit %.9f)' % (error.max(), tolerance))
    sample = np.linspace(0, len(points) - 1, min(96, len(points)), dtype=int)
    slow = transform_points_fsl(points[sample], tool, source, standard, warp)
    inverse_error = np.linalg.norm(slow - fast[sample], axis=1)
    slow_back = transform_points_fsl(slow, direct_tool, source, standard, warp)
    slow_residual = np.linalg.norm(slow_back - points[sample], axis=1)
    return {'points': len(points), 'scope': 'Both hemisphere endpoints and internal original tracking points',
            'independent_tool': direct_tool, 'comparison': 'ACPC->batch solved MNI->FSL direct pull->ACPC',
            'mean_error_mm': float(error.mean()), 'max_error_mm': float(error.max()), 'limit_mm': tolerance,
            'FSL_approximate_inverse_diagnostic': {'points': len(sample), 'difference_mean_mm': float(inverse_error.mean()),
                    'difference_max_mm': float(inverse_error.max()), 'FSL_own_roundtrip_max_mm': float(slow_residual.max()),
                    'note': 'Diagnostic approximate inverse disagreement; independent original-field roundtrip is the acceptance test'},
            'registration_accuracy_is_not_established_by_this_test': True}


def write_vtk(path, features, labels, source_indices):
    number_of_streamlines, number_of_points, _ = features.shape
    points = features.reshape(-1, 3)
    with open(path, "w", encoding="ascii") as stream:
        stream.write("# vtk DataFile Version 3.0\n")
        stream.write("CHCP CST MNI 25-point QA sample\n")
        stream.write("ASCII\nDATASET POLYDATA\n")
        stream.write(f"POINTS {len(points)} float\n")
        np.savetxt(stream, points, fmt="%.6f")
        stream.write(
            f"LINES {number_of_streamlines} "
            f"{number_of_streamlines * (number_of_points + 1)}\n"
        )
        for index in range(number_of_streamlines):
            first = index * number_of_points
            ids = " ".join(str(value) for value in range(first, first + number_of_points))
            stream.write(f"{number_of_points} {ids}\n")
        stream.write(f"CELL_DATA {number_of_streamlines}\n")
        stream.write("SCALARS motor_label int 1\nLOOKUP_TABLE default\n")
        np.savetxt(stream, labels.astype(np.int32), fmt="%d")
        stream.write("SCALARS source_streamline_index int 1\nLOOKUP_TABLE default\n")
        np.savetxt(stream, source_indices.astype(np.int32), fmt="%d")


def main():
    parser = argparse.ArgumentParser(
        description="Transform labeled CHCP CST streamlines from ACPC to MNI and resample them."
    )
    parser.add_argument("--subject", required=True)
    parser.add_argument("--data-root", default="/data01/zixi/ISBI/dataset/chcp_unzip")
    parser.add_argument("--tract-root", default="/data01/zixi/ISBI/result/chcp_cst_tract")
    parser.add_argument("--label-root", default="/data01/zixi/ISBI/result/chcp_cst_map_label")
    parser.add_argument("--output-root", default="/data01/zixi/ISBI/result/mni_resample")
    parser.add_argument("--img2stdcoord", default="/data01/software/fsl/bin/img2stdcoord")
    parser.add_argument("--points", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--vtk-sample-size", type=int, default=10000)
    parser.add_argument("--max-validation-error-mm", type=float, default=0.25)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    subject = args.subject
    tck_path = os.path.join(
        args.tract_root,
        subject,
        "tractseg",
        "tracking_cst_200k",
        "CST_bilateral.tck",
    )
    label_dir = os.path.join(args.label_root, subject)
    valid_indices_path = os.path.join(label_dir, "CST_bilateral_valid_indices.npy")
    valid_labels_path = os.path.join(label_dir, "CST_bilateral_valid_labels.npy")
    endpoint_roi_path = os.path.join(label_dir, "CST_bilateral_endpoint_roi_values.npy")
    subject_root = os.path.join(args.data_root, subject)
    source_image = os.path.join(subject_root, "T1w", "T1w_acpc_dc_restore.nii.gz")
    standard_image = os.path.join(subject_root, "MNINonLinear", "T1w_restore.nii.gz")
    warp = os.path.join(subject_root, "MNINonLinear", "xfms", "acpc_dc2standard.nii.gz")
    inverse_warp = os.path.join(
        subject_root, "MNINonLinear", "xfms", "standard2acpc_dc.nii.gz"
    )
    fmri = os.path.join(
        subject_root,
        "MNINonLinear",
        "Results",
        "tfMRI_Motor_AP",
        "tfMRI_Motor_AP.nii.gz",
    )

    required = [
        tck_path,
        valid_indices_path,
        valid_labels_path,
        endpoint_roi_path,
        source_image,
        standard_image,
        warp,
        inverse_warp,
        args.img2stdcoord,
    ]
    missing = [path for path in required if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

    output_dir = os.path.join(args.output_root, subject)
    os.makedirs(output_dir, exist_ok=True)
    h5_path = os.path.join(output_dir, f"{subject}_cst_mni_25pts.h5")
    vtk_path = os.path.join(output_dir, f"{subject}_cst_mni_25pts_sample.vtk")
    summary_path = os.path.join(output_dir, "summary.json")
    for path in (h5_path, vtk_path, summary_path):
        if os.path.exists(path) and not args.force:
            raise FileExistsError(f"Output already exists: {path}; use --force to replace it")

    valid_indices = np.load(valid_indices_path).astype(np.int64)
    labels = np.load(valid_labels_path).astype(np.int64)
    endpoint_roi_all = np.load(endpoint_roi_path, mmap_mode="r")
    if len(valid_indices) != len(labels):
        raise RuntimeError("valid_indices and valid_labels have different lengths")
    if len(valid_indices) == 0 or np.any(np.diff(valid_indices) <= 0):
        raise RuntimeError("valid_indices must be non-empty, sorted, and unique")
    endpoint_roi_values = np.asarray(endpoint_roi_all[valid_indices], dtype=np.int32)
    started = time.perf_counter()
    transformer = BatchFslWarp(warp, inverse_warp)
    transform_validation = validate_batch_warp(tck_path, valid_indices, transformer, args.img2stdcoord,
                                              source_image, standard_image, warp, args.max_validation_error_mm)
    print('Independent FSL direct roundtrip passed: ' + json.dumps(transform_validation), flush=True)

    temporary_h5 = tempfile.NamedTemporaryFile(
        prefix=f".{subject}_", suffix=".h5.tmp", dir=output_dir, delete=False
    ).name
    written = 0
    batch = []
    next_valid_position = 0
    tractogram = nib.streamlines.load(tck_path, lazy_load=True)

    try:
        with h5py.File(temporary_h5, "w") as output:
            features_ds = output.create_dataset(
                "features",
                shape=(len(valid_indices), args.points, 3),
                dtype=np.float32,
                chunks=(min(2048, len(valid_indices)), args.points, 3),
                compression="lzf",
            )
            output.create_dataset("labels", data=labels)
            output.create_dataset("label_names", data=LABEL_NAMES)
            output.create_dataset("source_streamline_indices", data=valid_indices)
            output.create_dataset("endpoint_roi_values", data=endpoint_roi_values)
            output.attrs["subject"] = subject
            output.attrs["coordinate_space"] = "MNI"
            output.attrs["source_coordinate_space"] = "T1w/Diffusion ACPC"
            output.attrs["source_tck"] = tck_path
            output.attrs["warp"] = warp
            output.attrs["resampling"] = f"arc length, {args.points} points"

            for streamline_index, streamline in enumerate(tractogram.streamlines):
                if next_valid_position >= len(valid_indices):
                    break
                target_index = int(valid_indices[next_valid_position])
                if streamline_index != target_index:
                    continue
                batch.append(np.asarray(streamline, dtype=np.float64))
                next_valid_position += 1

                if len(batch) >= args.batch_size or next_valid_position == len(valid_indices):
                    batch_features = transform_and_resample_batch(
                        batch, transformer, args.points
                    )
                    features_ds[written : written + len(batch)] = batch_features
                    written += len(batch)
                    print(
                        f"{subject}: {written}/{len(valid_indices)} streamlines "
                        f"({100.0 * written / len(valid_indices):.1f}%)",
                        flush=True,
                    )
                    batch.clear()

            if written != len(valid_indices):
                raise RuntimeError(
                    f"Only found {written} of {len(valid_indices)} requested streamlines"
                )

        os.replace(temporary_h5, h5_path)
    except Exception:
        if os.path.exists(temporary_h5):
            os.remove(temporary_h5)
        raise

    with h5py.File(h5_path, "r") as output:
        features = output["features"]
        sample_count = min(args.vtk_sample_size, len(features))
        sample_positions = np.linspace(0, len(features) - 1, sample_count, dtype=np.int64)
        sample_features = features[sample_positions]
    write_vtk(
        vtk_path,
        sample_features,
        labels[sample_positions],
        valid_indices[sample_positions],
    )

    flat = sample_features.reshape(-1, 3)
    finite = np.isfinite(flat).all(axis=1)
    summary = {
        "subject": subject,
        "source_tck": tck_path,
        "source_space": "T1w/Diffusion ACPC",
        "target_space": "MNI",
        "source_image": source_image,
        "standard_image": standard_image,
        "warp": warp,
        "opposite_direction_warp_used_only_for_initialization": inverse_warp,
        "transform_method": "Batch Newton inversion of original FSL pull field, with per-point convergence and independent FSL direct roundtrip",
        "batch_solver": transformer.stats,
        "elapsed_seconds": time.perf_counter() - started,
        "transform_tool": args.img2stdcoord,
        "transform_validation_against_fsl": transform_validation,
        "valid_streamlines": int(len(valid_indices)),
        "resampled_points": int(args.points),
        "feature_shape": [int(len(valid_indices)), int(args.points), 3],
        "class_counts": {
            LABEL_NAMES[index].decode("ascii"): int(np.sum(labels == index))
            for index in range(len(LABEL_NAMES))
        },
        "qa_sample_streamlines": int(sample_count),
        "qa_all_finite": bool(finite.all()),
        "qa_mni_min_mm": np.min(flat[finite], axis=0).tolist(),
        "qa_mni_max_mm": np.max(flat[finite], axis=0).tolist(),
    }
    if os.path.isfile(fmri):
        fmri_image = nib.load(fmri)
        endpoint_points = sample_features[:, [0, -1], :].reshape(-1, 3)
        endpoint_voxels = nib.affines.apply_affine(
            np.linalg.inv(fmri_image.affine), endpoint_points
        )
        inside = np.all(
            (endpoint_voxels >= 0)
            & (endpoint_voxels < np.asarray(fmri_image.shape[:3])),
            axis=1,
        )
        summary["motor_fmri"] = fmri
        summary["motor_fmri_shape"] = list(fmri_image.shape)
        summary["qa_endpoint_inside_fmri_grid_fraction"] = float(inside.mean())

    with open(summary_path, "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
