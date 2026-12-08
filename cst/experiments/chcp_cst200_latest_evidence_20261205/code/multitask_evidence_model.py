"""
Multi-Task Evidence Model for CST and AF classification.

Supports three tasks:
1. CST 4-way classification (face/hand/leg/trunk)
2. AF Broca/non-Broca binary classification
3. AF Wernicke/non-Wernicke binary classification

Architecture:
- Shared frozen geometric backbone (TractCloud)
- Shared BOLD encoder (can process both endpoints)
- Task-specific Evidence heads
- Task-specific Gates
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class SharedBOLDEncoder(nn.Module):
    """Bidirectional symmetric BOLD encoder shared across tasks."""

    def __init__(self, feature_dim=256):
        super().__init__()
        # 1D-CNN for temporal encoding
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, feature_dim, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(1)
        )
        self.feature_dim = feature_dim

    def encode_single(self, x):
        """Encode single endpoint BOLD signal."""
        # x: [B, 288]
        x = x.unsqueeze(1)  # [B, 1, 288]
        feat = self.temporal_encoder(x).squeeze(-1)  # [B, 256]
        return feat

    def forward(self, bold):
        """
        Encode both endpoints with bidirectional symmetry.

        Args:
            bold: [B, 2, 288] - BOLD signals from two endpoints

        Returns:
            [B, 512] - concatenated features (order-invariant)
        """
        # Forward order: start→end
        feat_forward = torch.cat([
            self.encode_single(bold[:, 0]),
            self.encode_single(bold[:, 1])
        ], dim=1)

        # Backward order: end→start
        feat_backward = torch.cat([
            self.encode_single(bold[:, 1]),
            self.encode_single(bold[:, 0])
        ], dim=1)

        # Average to ensure order-invariance
        return (feat_forward + feat_backward) / 2


class TaskSpecificEvidenceHead(nn.Module):
    """Task-specific Dirichlet Evidence head with class-adaptive prior."""

    def __init__(self, input_dim, num_classes, task_name):
        super().__init__()
        self.num_classes = num_classes
        self.task_name = task_name

        # Evidence generation network
        self.evidence_net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, num_classes)
        )

        # Class-specific priors (learnable)
        self.log_class_prior = nn.Parameter(torch.zeros(num_classes))

        # Task-specific max correction
        self.max_correction = nn.Parameter(torch.tensor(2.0))

        # Initialize evidence head to small values
        nn.init.zeros_(self.evidence_net[-1].weight)
        nn.init.zeros_(self.evidence_net[-1].bias)

        # Store last outputs for analysis
        self.last_alpha = None
        self.last_correction = None

    def forward(self, features, base_logits):
        """
        Generate Evidence-based correction.

        Args:
            features: [B, D] - fused endpoint + BOLD features
            base_logits: [B, num_classes] - frozen geometry predictions

        Returns:
            corrected_logits: [B, num_classes]
            diagnostics: dict with intermediate values
        """
        # Generate evidence for each class
        evidence = F.softplus(self.evidence_net(features))  # [B, C]

        # Dirichlet concentration parameters
        alpha = evidence + 1.0
        self.last_alpha = alpha.detach()

        # Compute mean probability in log space (centered)
        log_alpha = alpha.log()
        centered_log_prob = log_alpha - log_alpha.mean(dim=1, keepdim=True)

        # Class-adaptive reliability
        prior = self.log_class_prior.exp().clamp(0.1, 100.)  # [C]
        per_class_reliability = alpha / (alpha + prior[None, :])  # [B, C]

        # Total evidence strength
        strength = evidence.sum(dim=1, keepdim=True)  # [B, 1]

        # Compute correction with adaptive scaling
        max_corr = self.max_correction.clamp(0.5, 5.0)
        correction = per_class_reliability * max_corr * torch.tanh(
            centered_log_prob / max_corr
        )
        self.last_correction = correction.detach()

        # Apply correction to base logits
        corrected_logits = base_logits + correction

        # Diagnostics
        diagnostics = {
            'alpha': alpha.detach(),
            'evidence': evidence.detach(),
            'strength': strength.detach(),
            'correction': correction.detach(),
            'prior': prior.detach(),
            'max_correction': max_corr.detach()
        }

        return corrected_logits, diagnostics

    def auxiliary_loss(self, labels):
        """
        Regularization loss for Evidence learning.

        Encourages:
        1. High evidence for correct class
        2. Low evidence for wrong classes
        3. Reasonable concentration (not over-confident)
        """
        alpha = self.last_alpha
        if alpha is None:
            return torch.tensor(0.0)

        # Expected negative log-likelihood
        true_alpha = alpha.gather(1, labels.unsqueeze(1)).squeeze(1)
        expected_nll = torch.digamma(alpha.sum(dim=1)) - torch.digamma(true_alpha)

        # Penalty on wrong-class evidence
        wrong_mask = torch.ones_like(alpha).scatter_(1, labels.unsqueeze(1), 0)
        wrong_evidence = ((alpha - 1.0) * wrong_mask).sum(dim=1)

        # Concentration penalty (prevent over-confidence)
        concentration = alpha.sum(dim=1) - self.num_classes
        concentration_penalty = F.relu(concentration - 20).mean()

        return expected_nll.mean() + 0.01 * wrong_evidence.mean() + 0.001 * concentration_penalty


class MultiTaskEvidenceModel(nn.Module):
    """
    Unified Evidence model for multiple tract classification tasks.

    Architecture:
        frozen_backbone (shared) → geometry logits
                ↓
        endpoint_encoder (shared) → 128D
        bold_encoder (shared) → 512D
                ↓
        task_heads (task-specific) → Evidence correction
                ↓
        final_logits = geometry_logits + correction
    """

    def __init__(self, frozen_backbone, task_configs: Dict[str, int]):
        """
        Args:
            frozen_backbone: Pre-trained TractCloud model (frozen)
            task_configs: {'cst_4way': 4, 'af_broca': 2, 'af_wernicke': 2}
        """
        super().__init__()

        # Frozen geometry backbone
        self.frozen_backbone = frozen_backbone
        for param in self.frozen_backbone.parameters():
            param.requires_grad = False
        self.frozen_backbone.eval()

        # Shared encoders
        self.endpoint_encoder = nn.Sequential(
            nn.Linear(6, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 128)
        )
        self.bold_encoder = SharedBOLDEncoder(feature_dim=256)

        # Task-specific Evidence heads
        self.task_heads = nn.ModuleDict({
            task: TaskSpecificEvidenceHead(
                input_dim=128 + 512,  # endpoint + BOLD
                num_classes=num_classes,
                task_name=task
            )
            for task, num_classes in task_configs.items()
        })

        self.task_configs = task_configs

    def forward_geometry(self, xyz, neighbors):
        """Extract frozen geometry features."""
        with torch.no_grad():
            _, logits = self.frozen_backbone(xyz, neighbors)
        return logits

    def forward(self, batch, task_id: str):
        """
        Forward pass for a specific task.

        Args:
            batch: dict with keys:
                - xyz: [B, 3, 25] target streamline coordinates
                - neighbors: [B, 20, 3, 25] neighbor streamlines
                - endpoint: [B, 6] concatenated start/end coordinates
                - bold: [B, 2, 288] BOLD signals from both endpoints
            task_id: one of ['cst_4way', 'af_broca', 'af_wernicke']

        Returns:
            output_logits: [B, num_classes] final classification logits
            diagnostics: dict with intermediate values
        """
        assert task_id in self.task_heads, f"Unknown task: {task_id}"

        # Get frozen geometry predictions
        # Pad logits to match task's num_classes if needed
        geometry_logits_full = self.forward_geometry(batch['xyz'], batch['neighbors'])
        num_classes = self.task_configs[task_id]
        geometry_logits = geometry_logits_full[:, :num_classes]  # Truncate or pad

        # Encode endpoint spatial features
        endpoint_feat = self.endpoint_encoder(batch['endpoint'])  # [B, 128]

        # Encode BOLD signals (order-invariant)
        bold_feat = self.bold_encoder(batch['bold'])  # [B, 512]

        # Fuse multimodal features
        fused_feat = torch.cat([endpoint_feat, bold_feat], dim=1)  # [B, 640]

        # Task-specific Evidence correction
        output_logits, diagnostics = self.task_heads[task_id](fused_feat, geometry_logits)

        diagnostics['task'] = task_id
        diagnostics['geometry_logits'] = geometry_logits.detach()

        return output_logits, diagnostics

    def forward_cached(self, z, ep, bold, task_id: str):
        """
        Forward with cached geometry logits (for inference efficiency).

        Args:
            z: [B, C] cached geometry logits (C >= num_classes for task)
            ep: [B, 6] endpoint coordinates
            bold: [B, 2, 288] BOLD signals
            task_id: task identifier

        Returns:
            output_logits: [B, num_classes]
            diagnostics: dict
        """
        num_classes = self.task_configs[task_id]
        geometry_logits = z[:, :num_classes]

        endpoint_feat = self.endpoint_encoder(ep)
        bold_feat = self.bold_encoder(bold)
        fused_feat = torch.cat([endpoint_feat, bold_feat], dim=1)

        output_logits, diagnostics = self.task_heads[task_id](fused_feat, geometry_logits)
        diagnostics['task'] = task_id

        return output_logits, diagnostics

    def get_auxiliary_loss(self, labels, task_id: str):
        """Get regularization loss for the current task."""
        return self.task_heads[task_id].auxiliary_loss(labels)


class MultiTaskGate(nn.Module):
    """Task-specific gates for accepting/rejecting Evidence corrections."""

    def __init__(self, task_configs: Dict[str, int]):
        super().__init__()
        self.task_configs = task_configs

        # Task-specific gate networks
        self.gate_nets = nn.ModuleDict({
            task: nn.Sequential(
                nn.Linear(self._get_feature_dim(num_classes), 32),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(32, 16),
                nn.GELU(),
                nn.Linear(16, 3)  # helpful / neutral / harmful
            )
            for task, num_classes in task_configs.items()
        })

    def _get_feature_dim(self, num_classes):
        """
        Gate feature dimensions:
        - 1: dMRI confidence (max softmax prob)
        - 1: dMRI margin (top1 - top2)
        - 1: correction norm
        - 1: proposal margin
        - num_classes: old class onehot
        - num_classes: new class onehot

        Total: 4 + 2*num_classes
        """
        return 4 + 2 * num_classes

    def extract_features(self, z, e, temp, task_id):
        """
        Extract gate decision features.

        Args:
            z: [B, C] geometry logits
            e: [B, C] corrected logits
            temp: float, temperature for calibration
            task_id: str

        Returns:
            features: [B, feature_dim]
            old_pred: [B] original predictions
            new_pred: [B] corrected predictions
        """
        num_classes = self.task_configs[task_id]
        z = z[:, :num_classes]
        e = e[:, :num_classes]

        # Predictions
        old_pred = z.argmax(dim=1)
        new_pred = e.argmax(dim=1)

        # Confidence and margins
        z_sorted = torch.sort(z, dim=1, descending=True).values
        confidence = F.softmax(z / temp, dim=1).max(dim=1).values
        margin = z_sorted[:, 0] - z_sorted[:, 1]

        # Correction characteristics
        delta = e - z
        correction_norm = torch.norm(delta, dim=1)

        rows = torch.arange(len(e), device=e.device)
        proposal_margin = e[rows, new_pred] - e[rows, old_pred]

        # One-hot encodings
        old_onehot = F.one_hot(old_pred, num_classes).float()
        new_onehot = F.one_hot(new_pred, num_classes).float()

        features = torch.cat([
            confidence.unsqueeze(1),
            margin.unsqueeze(1),
            correction_norm.unsqueeze(1),
            proposal_margin.unsqueeze(1),
            old_onehot,
            new_onehot
        ], dim=1)

        return features, old_pred, new_pred

    def forward(self, features, task_id):
        """
        Predict gate decision scores.

        Returns:
            scores: [B, 3] logits for helpful/neutral/harmful
        """
        return self.gate_nets[task_id](features)


def build_multitask_model(frozen_backbone_path: str, device='cuda'):
    """
    Build multi-task Evidence model.

    Args:
        frozen_backbone_path: path to pre-trained TractCloud weights
        device: torch device

    Returns:
        model: MultiTaskEvidenceModel
        gate: MultiTaskGate
    """
    # Load frozen backbone
    from utils.model import Neighbor3DLogits
    backbone = Neighbor3DLogits(num_classes=4, num_neighbors=20)
    backbone.load_state_dict(torch.load(frozen_backbone_path, map_location='cpu'))
    backbone = backbone.to(device)
    backbone.eval()

    # Define task configurations
    task_configs = {
        'cst_4way': 4,          # face, hand, leg, trunk
        'af_broca': 2,          # Broca, non-Broca
        'af_wernicke': 2        # Wernicke, non-Wernicke
    }

    # Build models
    model = MultiTaskEvidenceModel(backbone, task_configs).to(device)
    gate = MultiTaskGate(task_configs).to(device)

    return model, gate


# ===== Training utilities =====

class MultiTaskTrainer:
    """Trainer for multi-task Evidence learning."""

    def __init__(self, model, gate, task_weights=None):
        """
        Args:
            model: MultiTaskEvidenceModel
            gate: MultiTaskGate
            task_weights: dict of loss weights per task (default: uniform)
        """
        self.model = model
        self.gate = gate
        self.task_weights = task_weights or {
            'cst_4way': 1.0,
            'af_broca': 1.0,
            'af_wernicke': 1.0
        }

    def compute_loss(self, batch, task_id, labels):
        """
        Compute weighted multi-task loss.

        Returns:
            total_loss: scalar
            metrics: dict with per-task metrics
        """
        # Forward pass
        logits, diagnostics = self.model(batch, task_id)

        # Classification loss
        cls_loss = F.cross_entropy(logits, labels)

        # Evidence regularization
        aux_loss = self.model.get_auxiliary_loss(labels, task_id)

        # Weighted task loss
        task_weight = self.task_weights[task_id]
        total_loss = task_weight * (cls_loss + 0.1 * aux_loss)

        # Metrics
        pred = logits.argmax(dim=1)
        acc = (pred == labels).float().mean()

        metrics = {
            f'{task_id}_loss': total_loss.item(),
            f'{task_id}_cls_loss': cls_loss.item(),
            f'{task_id}_aux_loss': aux_loss.item(),
            f'{task_id}_acc': acc.item()
        }

        return total_loss, metrics

    def train_step(self, batches_dict, optimizer):
        """
        Single training step with mixed tasks.

        Args:
            batches_dict: {'cst_4way': (batch, labels), 'af_broca': ..., ...}
            optimizer: torch optimizer

        Returns:
            metrics: dict with aggregated metrics
        """
        self.model.train()
        optimizer.zero_grad()

        total_loss = 0
        all_metrics = {}

        for task_id, (batch, labels) in batches_dict.items():
            if batch is None:
                continue

            loss, metrics = self.compute_loss(batch, task_id, labels)
            total_loss += loss
            all_metrics.update(metrics)

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        optimizer.step()

        all_metrics['total_loss'] = total_loss.item()
        return all_metrics


if __name__ == '__main__':
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Build model
    model, gate = build_multitask_model(
        frozen_backbone_path='path/to/dmri_weights.pt',
        device=device
    )

    # Create dummy batch
    batch = {
        'xyz': torch.randn(16, 3, 25, device=device),
        'neighbors': torch.randn(16, 20, 3, 25, device=device),
        'endpoint': torch.randn(16, 6, device=device),
        'bold': torch.randn(16, 2, 288, device=device)
    }

    # Test forward for each task
    for task_id in ['cst_4way', 'af_broca', 'af_wernicke']:
        logits, diag = model(batch, task_id)
        print(f"{task_id}: logits shape = {logits.shape}, "
              f"correction mean = {diag['correction'].abs().mean():.3f}")

    print("\n✓ Multi-task model initialized successfully!")
