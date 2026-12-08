"""Batch inversion of the actual FSL pull displacement field, in scanner RAS mm.

The supplied opposite-direction field initializes Newton iterations; it is not
accepted as the final transform. Every point must satisfy the forward pull map.
Independent img2stdcoord comparisons remain mandatory for each subject.
"""
import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates


class BatchFslWarp:
    def __init__(self, pull_field, initial_inverse_field, tolerance_mm=1e-5, max_iterations=24):
        self.path = str(pull_field)
        self.image = nib.load(str(pull_field))
        self.inv_affine = np.linalg.inv(self.image.affine)
        self.field = np.asanyarray(self.image.dataobj).astype(np.float64)
        if self.field.ndim != 4 or self.field.shape[-1] != 3:
            raise ValueError('Expected a three-component displacement field')
        # These CHCP files have radiological voxel ordering and FSL x displacement.
        # Other handedness requires a separate convention derivation, not guessing.
        if np.linalg.det(self.image.affine[:3, :3]) >= 0:
            raise ValueError('Unvalidated FSL field handedness')
        self.field[..., 0] *= -1
        initial = nib.load(str(initial_inverse_field))
        self.initial_affine = np.linalg.inv(initial.affine)
        self.initial = np.asanyarray(initial.dataobj).astype(np.float64)
        if np.linalg.det(initial.affine[:3, :3]) >= 0 or self.initial.shape[-1] != 3:
            raise ValueError('Unvalidated initial field convention')
        self.initial[..., 0] *= -1
        if not np.isfinite(self.field).all() or not np.isfinite(self.initial).all():
            raise ValueError('Nonfinite warp')
        # Approximate Jacobian is only used to accelerate solving. Acceptance uses
        # the trilinear pull field itself, not interpolated derivative residuals.
        self.gradient = np.empty(self.field.shape[:3] + (3, 3), dtype=np.float64)
        for component in range(3):
            grad = np.stack(np.gradient(self.field[..., component]), axis=-1)
            self.gradient[..., component, :] = grad @ self.inv_affine[:3, :3]
        self.tolerance = tolerance_mm
        self.max_iterations = max_iterations
        self.stats = {'calls': 0, 'points': 0, 'max_pull_residual_mm': 0., 'max_iterations': 0}

    @staticmethod
    def sample(field, inverse_affine, points):
        ijk = nib.affines.apply_affine(inverse_affine, points)
        shape = np.array(field.shape[:3])
        if not np.all((ijk >= 0) & (ijk <= shape - 1)):
            raise ValueError('Points outside displacement field; extrapolation prohibited')
        return np.column_stack([map_coordinates(field[..., c], ijk.T, order=1,
                                                mode='nearest', prefilter=False)
                                for c in range(field.shape[-1])]), ijk

    def transform(self, points):
        points = np.asarray(points, dtype=np.float64)
        if not np.isfinite(points).all():
            raise ValueError('Nonfinite input points')
        displacement, _ = self.sample(self.initial, self.initial_affine, points)
        result = points + displacement
        active = np.arange(len(points))
        max_iteration = 0
        for iteration in range(self.max_iterations):
            if not len(active):
                break
            max_iteration = iteration + 1
            d, ijk = self.sample(self.field, self.inv_affine, result[active])
            residual = result[active] + d - points[active]
            keep = np.linalg.norm(residual, axis=1) > self.tolerance
            active = active[keep]
            if not len(active):
                break
            ijk, residual = ijk[keep], residual[keep]
            jac = np.empty((len(active), 3, 3), dtype=np.float64)
            for i in range(3):
                for j in range(3):
                    jac[:, i, j] = map_coordinates(self.gradient[..., i, j], ijk.T,
                                                  order=1, mode='nearest', prefilter=False)
            jac += np.eye(3)
            step = np.linalg.solve(jac, residual[..., None])[..., 0]
            norm = np.linalg.norm(step, axis=1)
            step *= np.minimum(1., 2. / np.maximum(norm, 1e-15))[:, None]
            result[active] -= step
        d, _ = self.sample(self.field, self.inv_affine, result)
        error = np.linalg.norm(result + d - points, axis=1)
        if not np.isfinite(result).all() or error.max(initial=0) > self.tolerance:
            raise ValueError('Pull-map inversion did not converge: max error %.9f mm' % error.max())
        self.stats['calls'] += 1
        self.stats['points'] += len(points)
        self.stats['max_pull_residual_mm'] = max(self.stats['max_pull_residual_mm'], float(error.max(initial=0)))
        self.stats['max_iterations'] = max(self.stats['max_iterations'], max_iteration)
        return result
