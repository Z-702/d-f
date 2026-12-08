"""
Adaptive Evidence Fusion with Dynamic Correction Bounds

Key improvement: Adjust correction magnitude based on dMRI uncertainty.

When dMRI is very confident (even if wrong), allow larger corrections.
When dMRI is uncertain, evidence already has room to help with the original bound.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveEvidenceFusion(nn.Module):
    """
    Evidence fusion with adaptive correction bounds.

    Changes from original:
    1. Compute dMRI prediction uncertainty (entropy)
    2. Scale max_correction based on uncertainty
    3. Allow larger corrections when dMRI is overconfident
    """

    def __init__(
        self,
        evidence_branch,
        backbone,
        max_correction_min=2.0,
        max_correction_max=6.0,
        uncertainty_mode="entropy",  # or "confidence", "margin"
    ):
        super().__init__()
        self.evidence_branch = evidence_branch
        self.backbone = backbone
        self.max_correction_min = max_correction_min
        self.max_correction_max = max_correction_max
        self.uncertainty_mode = uncertainty_mode

        # Learnable prior strength (from original)
        self.log_prior_strength = nn.Parameter(torch.tensor(0.0))

    def compute_uncertainty(self, logits):
        """
        Compute prediction uncertainty from dMRI logits.

        Returns uncertainty in [0, 1], where:
        - 0 = extremely confident (uniform or peaked)
        - 1 = maximally uncertain (uniform distribution)
        """
        probs = F.softmax(logits, dim=1)

        if self.uncertainty_mode == "entropy":
            # Entropy-based uncertainty
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1)
            max_entropy = torch.log(torch.tensor(probs.shape[1], dtype=logits.dtype))
            uncertainty = entropy / max_entropy  # Normalize to [0, 1]

        elif self.uncertainty_mode == "confidence":
            # 1 - max probability
            max_prob, _ = probs.max(dim=1)
            uncertainty = 1 - max_prob

        elif self.uncertainty_mode == "margin":
            # Margin between top-2 predictions
            sorted_probs, _ = torch.sort(probs, dim=1, descending=True)
            margin = sorted_probs[:, 0] - sorted_probs[:, 1]
            uncertainty = 1 - margin

        else:
            raise ValueError(f"Unknown uncertainty mode: {self.uncertainty_mode}")

        return uncertainty.unsqueeze(1)  # (batch, 1)

    def forward(self, base_logits, endpoint, bold):
        """
        Forward pass with adaptive correction.

        Parameters
        ----------
        base_logits : torch.Tensor (batch, n_classes)
            Frozen dMRI backbone logits
        endpoint : torch.Tensor (batch, 6)
            Endpoint coordinates
        bold : torch.Tensor (batch, 2, n_frames)
            BOLD timeseries at both endpoints

        Returns
        -------
        final_logits : torch.Tensor (batch, n_classes)
            Fused logits with adaptive correction
        """
        # Extract evidence from endpoint + BOLD
        features = torch.cat([
            self.evidence_branch.endpoint(endpoint),
            self.evidence_branch.fmri(bold)
        ], dim=1)

        # Predict evidence (non-negative)
        evidence = F.softplus(self.evidence_branch.evidence_head(features))

        # Dirichlet parameters
        alpha = evidence + 1.0

        # Class probabilities from evidence
        log_mean = torch.log(alpha) - torch.log(alpha.sum(1, keepdim=True))
        centered = log_mean - log_mean.mean(1, keepdim=True)

        # Total evidence strength
        total_evidence = evidence.sum(1, keepdim=True)

        # Reliability gate (from original)
        prior = torch.clamp(torch.exp(self.log_prior_strength), 0.1, 100.0)
        reliability = total_evidence / (total_evidence + alpha.shape[1] * prior)

        # === NEW: Adaptive correction bound ===
        # Compute dMRI uncertainty
        uncertainty = self.compute_uncertainty(base_logits)  # (batch, 1)

        # Adaptive max_correction
        # High uncertainty (dMRI not confident) → use small bound (original design)
        # Low uncertainty (dMRI overconfident) → allow larger bound
        # Note: This is counterintuitive but addresses the core issue:
        # When dMRI is wrong AND confident, we need larger corrections
        max_correction = self.max_correction_min + (
            self.max_correction_max - self.max_correction_min
        ) * (1 - uncertainty)

        # Bounded correction
        correction = (
            reliability *
            max_correction *
            torch.tanh(centered / max_correction)
        )

        # Store for analysis
        self.last_correction = correction.detach()
        self.last_uncertainty = uncertainty.detach()
        self.last_max_correction = max_correction.detach()

        return base_logits + correction


class UncertaintyWeightedEvidenceFusion(nn.Module):
    """
    Alternative: Weight evidence branch by dMRI uncertainty.

    When dMRI is confident, trust it.
    When dMRI is uncertain, listen more to evidence.
    """

    def __init__(self, evidence_branch, backbone, max_correction=2.0):
        super().__init__()
        self.evidence_branch = evidence_branch
        self.backbone = backbone
        self.max_correction = max_correction
        self.log_prior_strength = nn.Parameter(torch.tensor(0.0))

    def compute_uncertainty(self, logits):
        """Same as above."""
        probs = F.softmax(logits, dim=1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1)
        max_entropy = torch.log(torch.tensor(probs.shape[1], dtype=logits.dtype))
        return (entropy / max_entropy).unsqueeze(1)

    def forward(self, base_logits, endpoint, bold):
        # Evidence extraction (same as original)
        features = torch.cat([
            self.evidence_branch.endpoint(endpoint),
            self.evidence_branch.fmri(bold)
        ], dim=1)

        evidence = F.softplus(self.evidence_branch.evidence_head(features))
        alpha = evidence + 1.0
        log_mean = torch.log(alpha) - torch.log(alpha.sum(1, keepdim=True))
        centered = log_mean - log_mean.mean(1, keepdim=True)

        total_evidence = evidence.sum(1, keepdim=True)
        prior = torch.clamp(torch.exp(self.log_prior_strength), 0.1, 100.0)
        reliability = total_evidence / (total_evidence + alpha.shape[1] * prior)

        # === NEW: Scale by dMRI uncertainty ===
        uncertainty = self.compute_uncertainty(base_logits)

        # When dMRI is confident (uncertainty low), reduce correction
        # When dMRI is uncertain (uncertainty high), allow full correction
        uncertainty_weight = uncertainty  # or uncertainty^2 for stronger effect

        correction = (
            reliability *
            uncertainty_weight *  # NEW
            self.max_correction *
            torch.tanh(centered / self.max_correction)
        )

        self.last_correction = correction.detach()
        self.last_uncertainty = uncertainty.detach()
        self.last_uncertainty_weight = uncertainty_weight.detach()

        return base_logits + correction


class SeparatePathEvidenceFusion(nn.Module):
    """
    Most aggressive: Separate evidence paths for confident vs uncertain cases.

    Train two evidence branches:
    1. For high-confidence dMRI errors (needs large corrections)
    2. For low-confidence dMRI errors (original design)
    """

    def __init__(
        self,
        evidence_branch_weak,  # For uncertain dMRI
        evidence_branch_strong,  # For confident dMRI
        backbone,
        uncertainty_threshold=0.5,
        max_correction_weak=2.0,
        max_correction_strong=6.0,
    ):
        super().__init__()
        self.evidence_weak = evidence_branch_weak
        self.evidence_strong = evidence_branch_strong
        self.backbone = backbone
        self.uncertainty_threshold = uncertainty_threshold
        self.max_correction_weak = max_correction_weak
        self.max_correction_strong = max_correction_strong

        self.log_prior_strength = nn.Parameter(torch.tensor(0.0))

    def compute_uncertainty(self, logits):
        probs = F.softmax(logits, dim=1)
        max_prob, _ = probs.max(dim=1)
        return (1 - max_prob).unsqueeze(1)

    def forward(self, base_logits, endpoint, bold):
        uncertainty = self.compute_uncertainty(base_logits)

        # Route through appropriate branch
        # (In practice, might want soft gating instead of hard threshold)
        use_strong = (uncertainty < self.uncertainty_threshold).float()

        # Weak branch (for uncertain dMRI)
        correction_weak = self._compute_correction(
            self.evidence_weak, endpoint, bold, self.max_correction_weak
        )

        # Strong branch (for confident dMRI)
        correction_strong = self._compute_correction(
            self.evidence_strong, endpoint, bold, self.max_correction_strong
        )

        # Blend based on dMRI confidence
        correction = (
            (1 - use_strong) * correction_weak +
            use_strong * correction_strong
        )

        return base_logits + correction

    def _compute_correction(self, evidence_branch, endpoint, bold, max_correction):
        features = torch.cat([
            evidence_branch.endpoint(endpoint),
            evidence_branch.fmri(bold)
        ], dim=1)

        evidence = F.softplus(evidence_branch.evidence_head(features))
        alpha = evidence + 1.0
        log_mean = torch.log(alpha) - torch.log(alpha.sum(1, keepdim=True))
        centered = log_mean - log_mean.mean(1, keepdim=True)

        total_evidence = evidence.sum(1, keepdim=True)
        prior = torch.clamp(torch.exp(self.log_prior_strength), 0.1, 100.0)
        reliability = total_evidence / (total_evidence + alpha.shape[1] * prior)

        return reliability * max_correction * torch.tanh(centered / max_correction)


# ====================
# Integration with existing code
# ====================

def evidence_adaptive(trainer, backbone, max_correction_min=2.0, max_correction_max=6.0):
    """
    Drop-in replacement for the original evidence() function.

    Usage in your training script:
        # Original:
        # model = evidence(trainer, backbone)

        # New:
        model = evidence_adaptive(trainer, backbone,
                                  max_correction_min=2.0,
                                  max_correction_max=6.0)
    """
    original = trainer.original.FrozenNeiDirichletEvidence
    torch = trainer.torch

    class CachedAdaptiveEvidence(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.max_correction_min = max_correction_min
            self.max_correction_max = max_correction_max

        def compute_uncertainty(self, logits):
            probs = torch.nn.functional.softmax(logits, dim=1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1)
            max_entropy = torch.log(torch.tensor(probs.shape[1], dtype=logits.dtype, device=logits.device))
            return (entropy / max_entropy).unsqueeze(1)

        def forward_cached(self, base_logits, endpoint, bold):
            features = torch.cat((self.endpoint(endpoint), self.fmri(bold)), dim=1)
            amount = torch.nn.functional.softplus(self.evidence_head(features))
            self._alpha = amount + 1.
            log_mean = self._alpha.log() - self._alpha.sum(1, keepdim=True).log()
            centered = log_mean - log_mean.mean(1, keepdim=True)
            strength = amount.sum(1, keepdim=True)
            prior = self.log_prior_strength.exp().clamp(.1, 100.)
            reliability = strength / (strength + self._alpha.shape[1] * prior)

            # === ADAPTIVE CORRECTION ===
            uncertainty = self.compute_uncertainty(base_logits)
            # Inverse relationship: high confidence (low uncertainty) → larger bound
            max_correction = self.max_correction_min + (
                self.max_correction_max - self.max_correction_min
            ) * (1 - uncertainty)

            correction = reliability * max_correction * torch.tanh(centered / max_correction)

            self.last_correction = correction.detach()
            self.last_uncertainty = uncertainty.detach()
            self.last_max_correction = max_correction.detach()

            return base_logits + correction

    return CachedAdaptiveEvidence(2, backbone, max_correction=2.)  # max_correction ignored


if __name__ == "__main__":
    print("""
    Adaptive Evidence Fusion: Three Strategies
    ==========================================

    Strategy 1: Adaptive Correction Bounds (RECOMMENDED)
    - Scale max_correction based on dMRI confidence
    - High confidence → allow larger corrections (up to 6)
    - Low confidence → keep original bound (2)
    - Minimal code change, compatible with existing training

    Strategy 2: Uncertainty-Weighted Evidence
    - Modulate correction by dMRI uncertainty
    - Uncertain dMRI → listen more to evidence
    - Confident dMRI → reduce evidence influence
    - Different philosophy: trust confident dMRI even if wrong

    Strategy 3: Separate Evidence Paths
    - Train two evidence branches
    - One for uncertain cases (small corrections)
    - One for confident cases (large corrections)
    - Most complex, potentially highest ceiling

    Expected Impact on AF Broca Task
    --------------------------------
    Current: 2,939 / 18,768 corrected (15.7%)

    With adaptive bounds (max=6):
    - Can flip up to 99.9% confident errors
    - Should recover most of the 9,283 locked cases
    - Estimated: 8,000-10,000 / 18,768 (43-53%)

    But still limited by:
    - 28.5% with wrong correction direction
    - 12.9% with insufficient magnitude
    - Boundary ambiguity cases

    Realistic expectation:
    - Accuracy: 94.98% → 95.5-96.0%
    - Still won't reach theoretical max (97.4%)
    """)
