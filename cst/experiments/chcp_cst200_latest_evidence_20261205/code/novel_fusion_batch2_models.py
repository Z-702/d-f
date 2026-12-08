import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from novel_fusion_models import FrozenNeighborFusionBase
from utils.model import EndpointMLP, FMRISeriesEncoder, SelectiveFMRIEncoder


class FrozenNeiEndpointAgreement(FrozenNeighborFusionBase):
    """Use endpoint BOLD agreement to control a shared auxiliary correction."""

    def __init__(self, num_classes, pretrained, feature_dim=128, max_correction=2.0):
        super().__init__(pretrained)
        self.fmri_encoder = FMRISeriesEncoder(in_ch=1, feat_dim=feature_dim)
        self.endpoint_encoder = nn.Sequential(
            nn.Linear(3, 32), nn.LayerNorm(32), nn.GELU()
        )
        self.endpoint_head = nn.Sequential(
            nn.Linear(feature_dim + 32, 64), nn.GELU(),
            nn.Linear(64, num_classes),
        )
        nn.init.zeros_(self.endpoint_head[-1].weight)
        nn.init.zeros_(self.endpoint_head[-1].bias)
        self.quality_head = nn.Sequential(
            nn.Linear(feature_dim + 32 + 2, 32), nn.GELU(),
            nn.Linear(32, 1),
        )
        self.reliability_head = nn.Sequential(
            nn.Linear(2 * num_classes + 3, 32), nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.reliability_head[-1].weight)
        nn.init.constant_(self.reliability_head[-1].bias, -2.0)
        self.max_correction = max_correction
        self.last_correction = None
        self._endpoint_logits = None

    def forward(self, target, neighbors, endpoint, fmri):
        _, base_logits = self.geometry(target, neighbors)
        batch_size = fmri.shape[0]
        temporal = fmri.reshape(batch_size * 2, 1, -1)
        encoded = self.fmri_encoder(temporal)
        coordinates = endpoint.reshape(batch_size * 2, 3)
        position = self.endpoint_encoder(coordinates)
        endpoint_feature = torch.cat([encoded, position], dim=1)
        endpoint_logits = self.endpoint_head(endpoint_feature).reshape(
            batch_size, 2, -1
        )
        self._endpoint_logits = endpoint_logits

        signal_std = temporal.std(dim=-1).clamp_min(1e-6)
        signal_change = torch.diff(temporal, dim=-1).std(dim=-1)
        roughness = (signal_change / signal_std).clamp(max=10.0)
        quality_input = torch.cat(
            [endpoint_feature, signal_std.log(), roughness], dim=1
        )
        quality = self.quality_head(quality_input).reshape(batch_size, 2)
        weights = F.softmax(quality, dim=1)
        endpoint_probs = F.softmax(endpoint_logits, dim=-1)
        mixed_probs = endpoint_probs.mean(dim=1)
        kl = endpoint_probs * (
            endpoint_probs.clamp_min(1e-8).log()
            - mixed_probs[:, None, :].clamp_min(1e-8).log()
        )
        js_divergence = kl.sum(dim=-1).mean(dim=1, keepdim=True)
        agreement = (1.0 - js_divergence / math.log(2.0)).clamp(0.0, 1.0)
        confidence = endpoint_probs.max(dim=-1).values
        reliability_input = torch.cat(
            [endpoint_probs.flatten(1), agreement, confidence], dim=1
        )
        reliability = torch.sigmoid(self.reliability_head(reliability_input))
        fused_logits = (weights[:, :, None] * endpoint_logits).sum(dim=1)
        fused_logits = fused_logits - fused_logits.mean(dim=1, keepdim=True)
        correction = (
            reliability * (0.5 + 0.5 * agreement) * self.max_correction
            * torch.tanh(fused_logits / self.max_correction)
        )
        self.last_correction = correction.detach()
        return F.log_softmax(base_logits + correction, dim=1)

    def auxiliary_loss(self, labels):
        repeated = labels[:, None].expand(-1, 2).reshape(-1)
        return F.cross_entropy(self._endpoint_logits.reshape(-1, self._endpoint_logits.shape[-1]), repeated)


class FrozenNeiDirichletEvidence(FrozenNeighborFusionBase):
    """Fuse calibrated Dirichlet evidence from endpoint and fMRI features."""

    def __init__(self, num_classes, pretrained, max_correction=2.0):
        super().__init__(pretrained)
        self.endpoint = EndpointMLP(6, 128)
        self.fmri = SelectiveFMRIEncoder(256)
        self.evidence_head = nn.Sequential(
            nn.Linear(384, 256), nn.BatchNorm1d(256), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(256, 64), nn.GELU(),
            nn.Linear(64, num_classes),
        )
        nn.init.zeros_(self.evidence_head[-1].weight)
        nn.init.zeros_(self.evidence_head[-1].bias)
        self.log_prior_strength = nn.Parameter(torch.tensor(0.0))
        self.max_correction = max_correction
        self.last_correction = None
        self._alpha = None

    def forward(self, target, neighbors, endpoint, fmri):
        _, base_logits = self.geometry(target, neighbors)
        features = torch.cat([self.endpoint(endpoint), self.fmri(fmri)], dim=1)
        evidence = F.softplus(self.evidence_head(features))
        alpha = evidence + 1.0
        self._alpha = alpha
        log_mean_probability = alpha.log() - alpha.sum(dim=1, keepdim=True).log()
        centered = log_mean_probability - log_mean_probability.mean(dim=1, keepdim=True)
        strength = evidence.sum(dim=1, keepdim=True)
        prior = self.log_prior_strength.exp().clamp(0.1, 100.0)
        reliability = strength / (strength + alpha.shape[1] * prior)
        correction = reliability * self.max_correction * torch.tanh(
            centered / self.max_correction
        )
        self.last_correction = correction.detach()
        return F.log_softmax(base_logits + correction, dim=1)

    def auxiliary_loss(self, labels):
        alpha = self._alpha
        true_alpha = alpha.gather(1, labels[:, None]).squeeze(1)
        expected_nll = torch.digamma(alpha.sum(dim=1)) - torch.digamma(true_alpha)
        wrong_evidence = (alpha - 1.0).sum(dim=1) - (true_alpha - 1.0)
        return (expected_nll + 0.01 * wrong_evidence).mean()


def build_batch2_fusion(name, num_classes, pretrained):
    models = {
        "endpoint_agreement": FrozenNeiEndpointAgreement,
        "dirichlet_evidence": FrozenNeiDirichletEvidence,
    }
    if name not in models:
        raise ValueError(f"Unknown fusion model {name!r}; choose from {sorted(models)}")
    return models[name](num_classes, pretrained)
