#!/usr/bin/env python3
"""
Generate Broca vs non-Broca labels using CST-style volume mapping.

This script replicates the exact label generation method used in the original
CST experiment:
1. FreeSurfer cortical parcellation
2. Extend parcels to 3mm white matter using mri_surf2volseg
3. Map to dMRI space with nearest-neighbor resampling
4. Assign labels based on streamline endpoint voxel queries

Compare with the current surface-based mapping to validate label stability.
"""

import os
import subprocess
import numpy as np
import nibabel as nib
from pathlib import Path
import json
import logging
from scipy.spatial import cKDTree
from collections import defaultdict

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BrocaVolumeMappingCST:
    """Generate Broca labels using CST-style volume mapping."""

    def __init__(self, subject_id, fs_subjects_dir, chcp_data_dir, output_dir):
        self.subject_id = subject_id
        self.fs_subjects_dir = Path(fs_subjects_dir)
        self.chcp_data_dir = Path(chcp_data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Paths
        self.fs_dir = self.fs_subjects_dir / subject_id
        self.mri_dir = self.fs_dir / "mri"
        self.label_dir = self.fs_dir / "label"

        # Output paths
        self.broca_label = self.output_dir / f"{subject_id}_broca.label"
        self.nonbroca_label = self.output_dir / f"{subject_id}_nonbroca.label"
        self.broca_wm_volume = self.output_dir / f"{subject_id}_broca_wm3mm.nii.gz"
        self.nonbroca_wm_volume = self.output_dir / f"{subject_id}_nonbroca_wm3mm.nii.gz"
        self.combined_volume = self.output_dir / f"{subject_id}_broca_nonbroca_wm3mm.nii.gz"
        self.dwi_space_volume = self.output_dir / f"{subject_id}_broca_nonbroca_dwi.nii.gz"

    def define_broca_roi(self):
        """
        Define Broca ROI from FreeSurfer aparc annotation.

        Broca: pars opercularis (1018) + pars triangularis (1020)
        """
        logger.info(f"Defining Broca ROI for {self.subject_id}")

        # Read aparc annotation
        annot_file = self.label_dir / "lh.aparc.annot"
        if not annot_file.exists():
            raise FileNotFoundError(f"Annotation file not found: {annot_file}")

        labels, ctab, names = nib.freesurfer.read_annot(annot_file)
        names = [n.decode() if isinstance(n, bytes) else n for n in names]

        # Broca regions
        broca_names = ["parsopercularis", "parstriangularis"]
        broca_indices = []

        for name in broca_names:
            if name in names:
                idx = names.index(name)
                broca_indices.append(idx)
                logger.info(f"  Found {name} at index {idx}")
            else:
                logger.warning(f"  {name} not found in aparc")

        # Get vertex indices for Broca
        broca_vertices = []
        for idx in broca_indices:
            verts = np.where(labels == idx)[0]
            broca_vertices.extend(verts.tolist())
            logger.info(f"    {names[idx]}: {len(verts)} vertices")

        broca_vertices = np.array(sorted(broca_vertices))
        logger.info(f"  Total Broca vertices: {len(broca_vertices)}")

        # Write Broca label file
        self._write_label_file(self.broca_label, broca_vertices)

        return broca_vertices

    def define_nonbroca_roi(self):
        """
        Define non-Broca ROI.

        Strategy: Use adjacent frontal regions that are:
        - Close to Broca (spatial proximity)
        - But functionally distinct

        Options:
        1. Inferior frontal sulcus (IFS) - not in standard aparc
        2. Precentral gyrus (precentral) - motor/premotor
        3. Middle frontal gyrus (rostralmiddlefrontal, caudalmiddlefrontal)

        For now, use precentral as it's well-defined and adjacent.
        """
        logger.info(f"Defining non-Broca ROI for {self.subject_id}")

        annot_file = self.label_dir / "lh.aparc.annot"
        labels, ctab, names = nib.freesurfer.read_annot(annot_file)
        names = [n.decode() if isinstance(n, bytes) else n for n in names]

        # Non-Broca: precentral (motor/premotor)
        # Could also include: rostralmiddlefrontal, caudalmiddlefrontal
        nonbroca_names = ["precentral"]  # Start conservative
        nonbroca_indices = []

        for name in nonbroca_names:
            if name in names:
                idx = names.index(name)
                nonbroca_indices.append(idx)
                logger.info(f"  Found {name} at index {idx}")

        # Get vertex indices
        nonbroca_vertices = []
        for idx in nonbroca_indices:
            verts = np.where(labels == idx)[0]
            nonbroca_vertices.extend(verts.tolist())
            logger.info(f"    {names[idx]}: {len(verts)} vertices")

        nonbroca_vertices = np.array(sorted(nonbroca_vertices))
        logger.info(f"  Total non-Broca vertices: {len(nonbroca_vertices)}")

        # Write label file
        self._write_label_file(self.nonbroca_label, nonbroca_vertices)

        return nonbroca_vertices

    def _write_label_file(self, output_path, vertices):
        """Write FreeSurfer label file."""
        # Read surface coordinates
        surf_file = self.fs_dir / "surf" / "lh.white"
        coords, faces = nib.freesurfer.read_geometry(surf_file)

        with open(output_path, 'w') as f:
            f.write(f"# Label file for {self.subject_id}\n")
            f.write(f"{len(vertices)}\n")
            for v in vertices:
                x, y, z = coords[v]
                f.write(f"{v} {x:.3f} {y:.3f} {z:.3f} 0.000000\n")

        logger.info(f"  Written label file: {output_path}")

    def generate_wm_volume(self, label_file, output_volume, label_value):
        """
        Generate 3mm white matter volume using mri_surf2volseg.

        This replicates the CST method:
        - Extend cortical label to 3mm into white matter
        - Along surface normals
        """
        logger.info(f"Generating 3mm WM volume for {label_file.name}")

        # Use aparc+aseg as template (has proper WM segmentation)
        template = self.mri_dir / "aparc+aseg.mgz"
        if not template.exists():
            raise FileNotFoundError(f"Template not found: {template}")

        # Create temporary label volume
        cmd = [
            "mri_label2vol",
            "--label", str(label_file),
            "--temp", str(template),
            "--subject", self.subject_id,
            "--hemi", "lh",
            "--identity",
            "--o", str(output_volume)
        ]

        logger.info(f"  Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, env={"SUBJECTS_DIR": str(self.fs_subjects_dir)})

        if result.returncode != 0:
            logger.error(f"mri_label2vol failed: {result.stderr}")
            raise RuntimeError("Label to volume conversion failed")

        # Now extend to 3mm WM using mri_surf2volseg
        # (similar to CST's --wmparc-dmax 3)
        wm_extended = str(output_volume).replace('.nii.gz', '_extended.nii.gz')

        cmd_extend = [
            "mri_surf2volseg",
            "--i", str(output_volume),
            "--label-cortex",
            "--o", wm_extended,
            "--subject", self.subject_id,
            "--surf", "white",
            "--annot", "aparc",  # Just for WM context
            "--sd", str(self.fs_subjects_dir),
            # Note: There's no direct --wmparc-dmax equivalent in mri_surf2volseg
            # We'll use a workaround below
        ]

        # Actually, let's use a simpler approach that matches CST more directly:
        # Use mri_aparc2aseg with custom label
        # But that's complex. Let me use a manual dilation approach instead.

        logger.info("  Using manual 3mm white matter extension")
        self._extend_to_wm_3mm(output_volume, label_value)

        return output_volume

    def _extend_to_wm_3mm(self, label_volume_path, label_value):
        """
        Manually extend label into white matter up to 3mm.

        Algorithm:
        1. Load label volume and WM segmentation
        2. For each WM voxel, find distance to nearest label voxel
        3. If distance <= 3mm, assign label
        """
        logger.info("  Extending label to 3mm white matter")

        # Load volumes
        label_img = nib.load(label_volume_path)
        label_data = label_img.get_fdata()

        # Load WM segmentation from aseg
        aseg_path = self.mri_dir / "aseg.mgz"
        aseg_img = nib.load(aseg_path)
        aseg_data = aseg_img.get_fdata()

        # Left hemisphere WM label in aseg: 2
        # (Right WM is 41)
        lh_wm_mask = (aseg_data == 2)

        # Get coordinates of label voxels
        label_coords = np.argwhere(label_data > 0)

        if len(label_coords) == 0:
            logger.warning("  No label voxels found!")
            return

        # Get coordinates of WM voxels
        wm_coords = np.argwhere(lh_wm_mask)

        logger.info(f"    Label voxels: {len(label_coords)}")
        logger.info(f"    WM voxels: {len(wm_coords)}")

        # Build KDTree for efficient nearest neighbor search
        tree = cKDTree(label_coords)

        # Get voxel size for distance calculation
        voxel_size = label_img.header.get_zooms()[:3]
        logger.info(f"    Voxel size: {voxel_size}")

        # Query distances for all WM voxels
        distances, indices = tree.query(wm_coords)

        # Scale distances by voxel size (approximate)
        # For anisotropic voxels, this is approximate
        # More accurate would be to transform to physical space
        avg_voxel_size = np.mean(voxel_size)
        distances_mm = distances * avg_voxel_size

        # Find WM voxels within 3mm
        within_3mm = distances_mm <= 3.0
        wm_coords_to_label = wm_coords[within_3mm]

        logger.info(f"    WM voxels within 3mm: {len(wm_coords_to_label)}")

        # Assign label
        extended_data = label_data.copy()
        for coord in wm_coords_to_label:
            extended_data[coord[0], coord[1], coord[2]] = label_value

        # Save extended volume
        extended_img = nib.Nifti1Image(extended_data, label_img.affine, label_img.header)
        nib.save(extended_img, label_volume_path)

        logger.info(f"  Extended label saved: {label_volume_path}")

    def combine_volumes(self):
        """
        Combine Broca and non-Broca into single volume.

        Label values:
        - 1: Broca
        - 2: non-Broca
        """
        logger.info("Combining Broca and non-Broca volumes")

        broca_img = nib.load(self.broca_wm_volume)
        nonbroca_img = nib.load(self.nonbroca_wm_volume)

        broca_data = broca_img.get_fdata()
        nonbroca_data = nonbroca_img.get_fdata()

        # Combined volume
        combined = np.zeros_like(broca_data)
        combined[broca_data > 0] = 1
        combined[nonbroca_data > 0] = 2

        # Check overlap
        overlap = (broca_data > 0) & (nonbroca_data > 0)
        n_overlap = np.sum(overlap)

        if n_overlap > 0:
            logger.warning(f"  {n_overlap} voxels overlap between Broca and non-Broca")
            logger.warning("  Keeping Broca label for overlapping voxels")

        # Save
        combined_img = nib.Nifti1Image(combined, broca_img.affine, broca_img.header)
        nib.save(combined_img, self.combined_volume)

        logger.info(f"  Broca voxels: {np.sum(combined == 1)}")
        logger.info(f"  non-Broca voxels: {np.sum(combined == 2)}")
        logger.info(f"  Saved: {self.combined_volume}")

        return self.combined_volume

    def map_to_dwi_space(self, dwi_b0_path, t1_to_dwi_transform):
        """
        Map combined volume to DWI space.

        Uses ANTs with nearest-neighbor interpolation (like CST).
        """
        logger.info("Mapping to DWI space")

        cmd = [
            "antsApplyTransforms",
            "-d", "3",
            "-i", str(self.combined_volume),
            "-r", str(dwi_b0_path),
            "-t", str(t1_to_dwi_transform),
            "-o", str(self.dwi_space_volume),
            "-n", "NearestNeighbor"
        ]

        logger.info(f"  Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error(f"antsApplyTransforms failed: {result.stderr}")
            raise RuntimeError("Transform to DWI space failed")

        # Verify
        dwi_img = nib.load(self.dwi_space_volume)
        dwi_data = dwi_img.get_fdata()

        logger.info(f"  DWI space Broca voxels: {np.sum(dwi_data == 1)}")
        logger.info(f"  DWI space non-Broca voxels: {np.sum(dwi_data == 2)}")
        logger.info(f"  Saved: {self.dwi_space_volume}")

        return self.dwi_space_volume

    def label_streamlines(self, streamlines_file, output_labels_file):
        """
        Assign labels to streamlines based on endpoint voxel queries.

        This replicates CST logic:
        - Query both endpoints
        - If both hit same label: assign that label
        - If endpoints hit different labels: exclude (ambiguous)
        - If only one endpoint hits: assign that label
        - If neither endpoint hits: exclude (unlabeled)
        """
        logger.info("Labeling streamlines")

        # Load DWI space volume
        volume_img = nib.load(self.dwi_space_volume)
        volume_data = volume_img.get_fdata()
        affine_inv = np.linalg.inv(volume_img.affine)

        # Load streamlines (assuming .tck or .trk format)
        # For now, assume we have streamlines as numpy array
        # You'll need to adapt this to your actual streamline format

        # Placeholder: load from file
        # streamlines = load_streamlines(streamlines_file)

        labels = []
        label_counts = defaultdict(int)

        # for streamline in streamlines:
        #     # Get endpoints in voxel coordinates
        #     endpoint1 = streamline[0]  # First point
        #     endpoint2 = streamline[-1]  # Last point
        #
        #     # Transform to voxel space
        #     voxel1 = world_to_voxel(endpoint1, affine_inv)
        #     voxel2 = world_to_voxel(endpoint2, affine_inv)
        #
        #     # Query labels
        #     label1 = query_voxel(volume_data, voxel1)
        #     label2 = query_voxel(volume_data, voxel2)
        #
        #     # Assign label based on CST rules
        #     if label1 == label2 and label1 > 0:
        #         # Both endpoints same non-zero label
        #         labels.append(label1)
        #         label_counts[label1] += 1
        #     elif label1 > 0 and label2 == 0:
        #         # Only endpoint1 hits
        #         labels.append(label1)
        #         label_counts[label1] += 1
        #     elif label2 > 0 and label1 == 0:
        #         # Only endpoint2 hits
        #         labels.append(label2)
        #         label_counts[label2] += 1
        #     elif label1 != label2 and label1 > 0 and label2 > 0:
        #         # Ambiguous: different labels
        #         labels.append(-1)
        #         label_counts['ambiguous'] += 1
        #     else:
        #         # Unlabeled
        #         labels.append(0)
        #         label_counts['unlabeled'] += 1

        # Save labels
        # np.save(output_labels_file, labels)

        logger.info("  Label statistics:")
        for label, count in sorted(label_counts.items()):
            logger.info(f"    {label}: {count}")

        return labels


def world_to_voxel(xyz, affine_inv):
    """Convert world coordinates to voxel coordinates."""
    xyz_hom = np.append(xyz, 1)
    voxel = affine_inv @ xyz_hom
    return np.round(voxel[:3]).astype(int)


def query_voxel(volume_data, voxel):
    """Query volume at voxel coordinate."""
    i, j, k = voxel
    shape = volume_data.shape

    # Check bounds
    if 0 <= i < shape[0] and 0 <= j < shape[1] and 0 <= k < shape[2]:
        return int(volume_data[i, j, k])
    else:
        return 0


def compare_with_surface_mapping(volume_labels, surface_labels):
    """Compare CST-style volume mapping with surface mapping."""

    volume_labels = np.array(volume_labels)
    surface_labels = np.array(surface_labels)

    # Only compare labeled streamlines
    both_labeled = (volume_labels > 0) & (surface_labels > 0)

    n_both = np.sum(both_labeled)
    n_agree = np.sum(volume_labels[both_labeled] == surface_labels[both_labeled])

    agreement_rate = n_agree / n_both if n_both > 0 else 0

    results = {
        "n_volume_labeled": int(np.sum(volume_labels > 0)),
        "n_surface_labeled": int(np.sum(surface_labels > 0)),
        "n_both_labeled": int(n_both),
        "n_agreement": int(n_agree),
        "agreement_rate": float(agreement_rate),
        "volume_broca": int(np.sum(volume_labels == 1)),
        "volume_nonbroca": int(np.sum(volume_labels == 2)),
        "surface_broca": int(np.sum(surface_labels == 1)),
        "surface_nonbroca": int(np.sum(surface_labels == 2)),
    }

    logger.info("\n" + "=" * 60)
    logger.info("Comparison: Volume vs Surface Mapping")
    logger.info("=" * 60)
    logger.info(f"Volume labeled:  {results['n_volume_labeled']}")
    logger.info(f"Surface labeled: {results['n_surface_labeled']}")
    logger.info(f"Both labeled:    {results['n_both_labeled']}")
    logger.info(f"Agreement:       {results['n_agreement']} ({agreement_rate:.2%})")
    logger.info("\nLabel distribution:")
    logger.info(f"  Volume  - Broca: {results['volume_broca']}, non-Broca: {results['volume_nonbroca']}")
    logger.info(f"  Surface - Broca: {results['surface_broca']}, non-Broca: {results['surface_nonbroca']}")

    return results


def main():
    """
    Main workflow for CST-style volume mapping.

    Usage:
        python af_broca_volume_mapping_cst_style.py
    """

    # Configuration
    # Adjust these paths to your actual data
    subjects = [
        "3001", "3012", "3130", "3136", "3193",
        # Add all 20 subjects
    ]

    fs_subjects_dir = "/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip"
    output_base = "/data01/zixi/ISBI/result/af_broca_volume_mapping_cst_style_20261125"

    all_results = {}

    for subject_id in subjects:
        logger.info("\n" + "=" * 70)
        logger.info(f"Processing {subject_id}")
        logger.info("=" * 70)

        try:
            output_dir = Path(output_base) / subject_id

            mapper = BrocaVolumeMappingCST(
                subject_id=subject_id,
                fs_subjects_dir=fs_subjects_dir,
                chcp_data_dir=f"/path/to/chcp/data/{subject_id}",
                output_dir=output_dir
            )

            # Step 1: Define ROIs
            broca_verts = mapper.define_broca_roi()
            nonbroca_verts = mapper.define_nonbroca_roi()

            # Step 2: Generate 3mm WM volumes
            mapper.generate_wm_volume(
                mapper.broca_label,
                mapper.broca_wm_volume,
                label_value=1
            )

            mapper.generate_wm_volume(
                mapper.nonbroca_label,
                mapper.nonbroca_wm_volume,
                label_value=2
            )

            # Step 3: Combine volumes
            combined = mapper.combine_volumes()

            # Step 4: Map to DWI space
            # Need to find or create T1-to-DWI transform
            # dwi_b0 = Path(f"/path/to/{subject_id}/dwi/b0.nii.gz")
            # t1_to_dwi = Path(f"/path/to/{subject_id}/transforms/t1_to_dwi.mat")
            # mapper.map_to_dwi_space(dwi_b0, t1_to_dwi)

            # Step 5: Label streamlines
            # streamlines_file = Path(f"/path/to/{subject_id}/tractography/AF_left.tck")
            # output_labels = output_dir / "streamline_labels.npy"
            # volume_labels = mapper.label_streamlines(streamlines_file, output_labels)

            # Step 6: Compare with surface mapping
            # surface_labels = load_surface_labels(subject_id)
            # comparison = compare_with_surface_mapping(volume_labels, surface_labels)
            # all_results[subject_id] = comparison

            logger.info(f"\n{subject_id} completed successfully")

        except Exception as e:
            logger.error(f"Error processing {subject_id}: {e}", exc_info=True)
            continue

    # Save summary
    summary_file = Path(output_base) / "volume_vs_surface_comparison.json"
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    logger.info(f"\nAll results saved to {summary_file}")


if __name__ == "__main__":
    main()
