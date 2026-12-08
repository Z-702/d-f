"""
Explicit Contrast BOLD Encoder for AF Broca Classification

Key insight: Group-level Story-Math contrast is highly significant (p<1e-33),
but current CNN encoding may lose this discriminative information.

Solution: Explicitly encode the contrast as a normalized feature.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MinimalContrastEncoder(nn.Module):
    """
    Minimalist: Only Story-Math contrast from frontal endpoint.

    Use this for quick validation of whether explicit contrast helps.
    """

    def __init__(self, contrast_mean=-0.167, contrast_std=0.3):
        super().__init__()
        self.register_buffer('contrast_mean', torch.tensor(contrast_mean))
        self.register_buffer('contrast_std', torch.tensor(contrast_std))

    def forward(self, bold, frontal_idx):
        """
        Parameters
        ----------
        bold : (batch, 2, 288)
            [:, :, :144] = Story frames
            [:, :, 144:] = Math frames
        frontal_idx : (batch,)
            Which endpoint is frontal (0 or 1)

        Returns
        -------
        contrast : (batch, 1)
        """
        batch_size = bold.shape[0]

        # Extract frontal endpoint signals
        frontal_story = torch.stack([
            bold[i, frontal_idx[i], :144].mean()
            for i in range(batch_size)
        ])

        frontal_math = torch.stack([
            bold[i, frontal_idx[i], 144:].mean()
            for i in range(batch_size)
        ])

        # Compute contrast (the feature with p<1e-33 group difference)
        contrast = frontal_story - frontal_math

        # Normalize by population stats
        contrast_norm = (contrast - self.contrast_mean) / self.contrast_std

        return contrast_norm.unsqueeze(1)


class ExplicitContrastEncoder(nn.Module):
    """
    Full version: Explicit contrast + distance to class centroids + context.

    Features:
    1. Story-Math contrast (normalized)
    2. Distance to Broca vs non-Broca typical values
    3. Absolute Story and Math levels
    4. Non-frontal endpoint context
    """

    def __init__(
        self,
        broca_story_mean=-0.082,
        broca_math_mean=-0.003,
        nonbroca_story_mean=-0.210,
        nonbroca_math_mean=0.044,
        population_contrast_mean=-0.167,
        population_contrast_std=0.3,
    ):
        super().__init__()

        # Class centroids
        self.register_buffer('broca_contrast',
                           torch.tensor(broca_story_mean - broca_math_mean))
        self.register_buffer('nonbroca_contrast',
                           torch.tensor(nonbroca_story_mean - nonbroca_math_mean))

        # Population stats
        self.register_buffer('contrast_mean',
                           torch.tensor(population_contrast_mean))
        self.register_buffer('contrast_std',
                           torch.tensor(population_contrast_std))

    def forward(self, bold, frontal_idx):
        """
        Returns
        -------
        features : (batch, 6)
            [contrast_norm, relative_dist, story, math, other_story, other_math]
        """
        batch_size = bold.shape[0]
        story = bold[:, :, :144]
        math = bold[:, :, 144:]

        # Frontal endpoint
        frontal_story = torch.stack([
            story[i, frontal_idx[i], :].mean() for i in range(batch_size)
        ])
        frontal_math = torch.stack([
            math[i, frontal_idx[i], :].mean() for i in range(batch_size)
        ])

        # Feature 1: Normalized contrast
        contrast = frontal_story - frontal_math
        contrast_norm = (contrast - self.contrast_mean) / self.contrast_std

        # Feature 2: Relative distance to class centroids
        dist_to_broca = torch.abs(contrast - self.broca_contrast)
        dist_to_nonbroca = torch.abs(contrast - self.nonbroca_contrast)
        relative_dist = dist_to_nonbroca - dist_to_broca  # + = closer to Broca

        # Features 3-4: Absolute levels
        story_norm = frontal_story
        math_norm = frontal_math

        # Features 5-6: Non-frontal context
        nonfrontal_idx = 1 - frontal_idx
        nonfrontal_story = torch.stack([
            story[i, nonfrontal_idx[i], :].mean() for i in range(batch_size)
        ])
        nonfrontal_math = torch.stack([
            math[i, nonfrontal_idx[i], :].mean() for i in range(batch_size)
        ])

        return torch.stack([
            contrast_norm,
            relative_dist,
            story_norm,
            math_norm,
            nonfrontal_story,
            nonfrontal_math,
        ], dim=1)


def validate_contrast_feature(bold_data, labels, frontal_indices):
    """
    Quick diagnostic: Does explicit contrast correlate with labels?

    Parameters
    ----------
    bold_data : array (n, 2, 288)
    labels : array (n,) - 0=non-Broca, 1=Broca
    frontal_indices : array (n,) - which endpoint is frontal

    Returns
    -------
    accuracy : float
        Simple threshold classifier accuracy
    """
    encoder = MinimalContrastEncoder()

    bold_tensor = torch.from_numpy(bold_data).float()
    frontal_tensor = torch.from_numpy(frontal_indices).long()

    with torch.no_grad():
        contrast = encoder(bold_tensor, frontal_tensor).numpy().squeeze()

    # Class means
    broca_mean = contrast[labels == 1].mean()
    nonbroca_mean = contrast[labels == 0].mean()

    print(f"Contrast means:")
    print(f"  Broca: {broca_mean:.4f}")
    print(f"  non-Broca: {nonbroca_mean:.4f}")
    print(f"  Difference: {broca_mean - nonbroca_mean:.4f}")

    # Threshold classifier
    threshold = (broca_mean + nonbroca_mean) / 2
    pred = (contrast > threshold).astype(int)
    acc = (pred == labels).mean()

    print(f"\nThreshold classifier: {acc:.4f}")
    print(f"Baseline (majority): {max(labels.mean(), 1-labels.mean()):.4f}")

    return acc
