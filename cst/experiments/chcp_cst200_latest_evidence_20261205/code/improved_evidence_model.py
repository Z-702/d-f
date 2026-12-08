"""
Improved Evidence Model with architectural enhancements.

Can be applied to any tract classification task:
- CST 4-way classification
- AF Broca binary classification
- AF Wernicke binary classification
- Or any other streamline classification task

Key improvements over baseline:
1. Bidirectional symmetric BOLD encoding (fixes direction ambiguity)
2. Class-adaptive Dirichlet priors (learns per-class reliability)
3. Enhanced evidence regularization (prevents over-confidence)
4. Optional cross-modal attention between endpoint and BOLD features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class BidirectionalBOLDEncoder(nn.Module):
    """
    BOLD encoder with bidirectional symmetry.

    Addresses the streamline direction ambiguity issue:
    - Streamlines have arbitrary start/end order
    - Encodes both (start, end) and (end, start) orderings
    - Averages the two representations for order-invariance
    """

    def __init__(self, feature_dim=256, use_transformer=False):
        super().__init__()
        self.feature_dim = feature_dim
        self.use_transformer = use_transformer

        if use_transformer:
            # Transformer-based temporal encoder (captures long-range dependencies)
            self.projection = nn.Linear(1, 64)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=256,
                batch_first=True, dropout=0.1
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.pooling = nn.AdaptiveAvgPool1d(1)
            self.output_proj = nn.Linear(64, feature_dim)
        else:
            # 1D-CNN temporal encoder (default)
            self.cnn = nn.Sequential(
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

    def encode_single(self, x):
        """Encode single endpoint BOLD signal: [B, 288] -> [B, feature_dim]"""
        if self.use_transformer:
            # x: [B, 288] -> [B, 288, 1] -> [B, 288, 64]
            x = self.projection(x.unsqueeze(-1))
            x = self.transformer(x)
            x = self.pooling(x.transpose(1, 2)).squeeze(-1)
            x = self.output_proj(x)
        else:
            # x: [B, 288] -> [B, 1, 288] -> [B, feature_dim, 1] -> [B, feature_dim]
            x = x.unsqueeze(1)
            x = self.cnn(x).squeeze(-1)
        return x

    def forward(self, bold):
        """
        Args:
            bold: [B, 2, 288] - BOLD signals from two endpoints

        Returns:
            [B, 2*feature_dim] - bidirectional symmetric features
        """
        # Forward order: start -> end
        start_feat = self.encode_single(bold[:, 0])  # [B, feature_dim]
        end_feat = self.encode_single(bold[:, 1])    # [B, feature_dim]
        forward = torch.cat([start_feat, end_feat], dim=1)

        # Backward order: end -> start
        backward = torch.cat([end_feat, start_feat], dim=1)

        # Average to ensure order-invariance
        return (forward + backward) / 2


class CrossModalAttention(nn.Module):
    """
    Cross-attention between endpoint spatial features and BOLD temporal features.

    Allows the model to attend to relevant BOLD signals based on endpoint location.
    """

    def __init__(self, endpoint_dim=128, bold_dim=256, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            bold_dim, num_heads=num_heads, batch_first=True, dropout=0.1
        )
        self.endpoint_proj = nn.Linear(endpoint_dim, bold_dim)
        self.layer_norm = nn.LayerNorm(bold_dim)
        self.ffn = nn.Sequential(
            nn.Linear(bold_dim, bold_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(bold_dim * 2, bold_dim)
        )

    def forward(self, endpoint_feat, bold_feat):
        """
        Args:
            endpoint_feat: [B, endpoint_dim]
            bold_feat: [B, 2, bold_dim] - features from two endpoints

        Returns:
            attended_feat: [B, bold_dim] - attended BOLD features
            attn_weights: [B, 1, 2] - attention weights
        """
        # Project endpoint to query
        query = self.endpoint_proj(endpoint_feat).unsqueeze(1)  # [B, 1, bold_dim]

        # Cross-attention: query from endpoint, key/value from BOLD
        attended, attn_weights = self.attn(query, bold_feat, bold_feat)

        # Residual connection and FFN
        attended = self.layer_norm(attended + query)
        attended = attended + self.ffn(attended)

        return attended.squeeze(1), attn_weights


class ImprovedDirichletEvidenceHead(nn.Module):
    """
    Enhanced Evidence head with class-adaptive priors and improved regularization.

    Key improvements:
    1. Per-class learnable priors (instead of single global prior)
    2. Enhanced auxiliary loss with concentration penalty
    3. Learnable max_correction parameter
    """

    def __init__(self, input_dim, num_classes, max_correction=2.0):
        super().__init__()
        self.num_classes = num_classes

        # Evidence generation network
        self.evidence_net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

        # Initialize to small values (start conservative)
        nn.init.zeros_(self.evidence_net[-1].weight)
        nn.init.zeros_(self.evidence_net[-1].bias)

        # Class-specific priors (learnable)
        self.log_class_prior = nn.Parameter(torch.zeros(num_classes))

        # Learnable max correction
        self.log_max_correction = nn.Parameter(torch.log(torch.tensor(max_correction)))

        # Cache for auxiliary loss
        self._alpha = None

    def forward(self, features, base_logits):
        """
        Args:
            features: [B, input_dim] - fused multimodal features
            base_logits: [B, num_classes] - frozen geometry predictions

        Returns:
            corrected_logits: [B, num_classes]
            diagnostics: dict with intermediate values
        """
        # Generate evidence per class
        evidence = F.softplus(self.evidence_net(features))  # [B, C], all positive

        # Dirichlet concentration parameters
        alpha = evidence + 1.0
        self._alpha = alpha.detach()

        # Compute centered log probabilities
        log_alpha = alpha.log()
        centered_log_prob = log_alpha - log_alpha.mean(dim=1, keepdim=True)

        # Class-adaptive reliability
        prior = self.log_class_prior.exp().clamp(0.1, 100.0)  # [C]
        per_class_reliability = alpha / (alpha + prior[None, :])  # [B, C]

        # Total evidence strength
        strength = evidence.sum(dim=1, keepdim=True)  # [B, 1]

        # Adaptive max correction
        max_corr = self.log_max_correction.exp().clamp(0.5, 5.0)

        # Compute correction with per-class reliability gating
        correction = per_class_reliability * max_corr * torch.tanh(
            centered_log_prob / max_corr
        )

        # Apply to base logits
        corrected_logits = base_logits + correction

        # Diagnostics
        diagnostics = {
            'alpha': alpha.detach(),
            'evidence': evidence.detach(),
            'strength': strength.detach(),
            'correction': correction.detach(),
            'per_class_reliability': per_class_reliability.detach(),
            'class_prior': prior.detach(),
            'max_correction': max_corr.detach()
        }

        return corrected_logits, diagnostics

    def auxiliary_loss(self, labels):
        """
        Enhanced auxiliary loss for Evidence learning.

        Components:
        1. Expected NLL: encourages high evidence for correct class
        2. Wrong evidence penalty: discourages evidence for wrong classes
        3. Concentration penalty: prevents over-confidence

        Returns:
            scalar loss
        """
        alpha = self._alpha
        if alpha is None:
            return torch.tensor(0.0, device=labels.device)

        # 1. Expected negative log-likelihood
        true_alpha = alpha.gather(1, labels.unsqueeze(1)).squeeze(1)
        expected_nll = torch.digamma(alpha.sum(dim=1)) - torch.digamma(true_alpha)

        # 2. Wrong evidence penalty
        wrong_mask = torch.ones_like(alpha).scatter_(1, labels.unsqueeze(1), 0)
        wrong_evidence = ((alpha - 1.0) * wrong_mask).sum(dim=1)

        # 3. Concentration penalty (prevent total alpha from exploding)
        concentration = alpha.sum(dim=1) - self.num_classes  # Subtract baseline
        concentration_penalty = F.relu(concentration - 20).mean()

        return expected_nll.mean() + 0.01 * wrong_evidence.mean() + 0.001 * concentration_penalty


class ImprovedEvidenceModel(nn.Module):
    """
    Flexible Evidence model that can handle any number of classes.

    Architecture:
        frozen_backbone (geometry) → base_logits
        endpoint_encoder → endpoint_feat
        bold_encoder (bidirectional) → bold_feat
        [optional: cross_attention] → attended_feat
        evidence_head → correction
        final_logits = base_logits + correction

    Usage:
        # For CST 4-way
        model = ImprovedEvidenceModel(num_classes=4, frozen_backbone=backbone)

        # For AF binary
        model = ImprovedEvidenceModel(num_classes=2, frozen_backbone=backbone)
    """

    def __init__(self, num_classes, frozen_backbone,
                 use_cross_attention=False, use_transformer=False,
                 max_correction=2.0):
        super().__init__()

        self.num_classes = num_classes

        # Frozen geometry backbone
        self.frozen_backbone = frozen_backbone
        for param in self.frozen_backbone.parameters():
            param.requires_grad = False
        self.frozen_backbone.eval()

        # Endpoint spatial encoder
        self.endpoint_encoder = nn.Sequential(
            nn.Linear(6, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128)
        )

        # Bidirectional BOLD encoder
        self.bold_encoder = BidirectionalBOLDEncoder(
            feature_dim=256,
            use_transformer=use_transformer
        )

        # Optional cross-modal attention
        self.use_cross_attention = use_cross_attention
        if use_cross_attention:
            self.cross_attention = CrossModalAttention(
                endpoint_dim=128, bold_dim=256, num_heads=4
            )
            # Reshape BOLD features from [B, 512] to [B, 2, 256] for attention
            bold_output_dim = 256
        else:
            bold_output_dim = 512

        # Evidence head
        self.evidence_head = ImprovedDirichletEvidenceHead(
            input_dim=128 + bold_output_dim,
            num_classes=num_classes,
            max_correction=max_correction
        )

        # Cache for inference
        self.last_correction = None

    def forward_geometry(self, xyz, neighbors):
        """Extract frozen geometry features."""
        with torch.no_grad():
            _, logits = self.frozen_backbone(xyz, neighbors)
        # Truncate to num_classes if backbone has more
        return logits[:, :self.num_classes]

    def forward(self, batch):
        """
        Full forward pass with geometry computation.

        Args:
            batch: dict with keys:
                - xyz: [B, 3, 25] target streamline
                - neighbors: [B, 20, 3, 25] neighbor streamlines
                - endpoint: [B, 6] concatenated start/end coordinates
                - bold: [B, 2, 288] BOLD signals

        Returns:
            logits: [B, num_classes]
            diagnostics: dict
        """
        # Get frozen geometry predictions
        base_logits = self.forward_geometry(batch['xyz'], batch['neighbors'])

        return self._forward_with_base_logits(
            base_logits, batch['endpoint'], batch['bold']
        )

    def forward_cached(self, z, ep, bold):
        """
        Forward pass with cached geometry logits (faster inference).

        Args:
            z: [B, C] cached geometry logits (C >= num_classes)
            ep: [B, 6] endpoint coordinates
            bold: [B, 2, 288] BOLD signals

        Returns:
            logits: [B, num_classes]
            diagnostics: dict
        """
        base_logits = z[:, :self.num_classes]
        return self._forward_with_base_logits(base_logits, ep, bold)

    def _forward_with_base_logits(self, base_logits, endpoint, bold):
        """Core forward logic shared by forward() and forward_cached()."""
        # Encode endpoint spatial features
        endpoint_feat = self.endpoint_encoder(endpoint)  # [B, 128]

        # Encode BOLD signals (bidirectional symmetric)
        bold_feat = self.bold_encoder(bold)  # [B, 512]

        # Optional cross-modal attention
        if self.use_cross_attention:
            # Reshape for attention: [B, 512] -> [B, 2, 256]
            bold_feat_reshaped = bold_feat.view(-1, 2, 256)
            bold_feat_attended, attn_weights = self.cross_attention(
                endpoint_feat, bold_feat_reshaped
            )
            fused_feat = torch.cat([endpoint_feat, bold_feat_attended], dim=1)
            diagnostics_extra = {'attention_weights': attn_weights}
        else:
            fused_feat = torch.cat([endpoint_feat, bold_feat], dim=1)
            diagnostics_extra = {}

        # Evidence correction
        corrected_logits, diagnostics = self.evidence_head(fused_feat, base_logits)
        diagnostics.update(diagnostics_extra)

        self.last_correction = diagnostics['correction']

        return corrected_logits, diagnostics

    def get_auxiliary_loss(self, labels):
        """Get Evidence regularization loss."""
        return self.evidence_head.auxiliary_loss(labels)


def build_improved_model(num_classes, frozen_backbone_path,
                        use_cross_attention=False, use_transformer=False,
                        max_correction=2.0, device='cuda'):
    """
    Build improved Evidence model for any classification task.

    Args:
        num_classes: number of classes (4 for CST, 2 for AF binary)
        frozen_backbone_path: path to pretrained TractCloud weights
        use_cross_attention: whether to use cross-modal attention
        use_transformer: whether to use Transformer for BOLD encoding
        max_correction: initial max correction magnitude
        device: torch device

    Returns:
        model: ImprovedEvidenceModel

    Example:
        # CST 4-way
        model = build_improved_model(4, 'dmri_weights.pt')

        # AF Broca binary
        model = build_improved_model(2, 'dmri_weights_af.pt')
    """
    # Load frozen backbone
    from utils.model import Neighbor3DLogits
    backbone = Neighbor3DLogits(num_classes=max(4, num_classes), num_neighbors=20)
    backbone.load_state_dict(torch.load(frozen_backbone_path, map_location='cpu'))
    backbone = backbone.to(device)
    backbone.eval()

    # Build model
    model = ImprovedEvidenceModel(
        num_classes=num_classes,
        frozen_backbone=backbone,
        use_cross_attention=use_cross_attention,
        use_transformer=use_transformer,
        max_correction=max_correction
    )

    return model.to(device)


if __name__ == '__main__':
    # Test model instantiation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Testing different configurations...\n")

    # Dummy backbone for testing
    class DummyBackbone(nn.Module):
        def forward(self, xyz, neighbors):
            B = xyz.shape[0]
            return None, torch.randn(B, 4, device=xyz.device)

    backbone = DummyBackbone().to(device)

    # Test 1: CST 4-way (baseline)
    model_cst = ImprovedEvidenceModel(
        num_classes=4, frozen_backbone=backbone
    ).to(device)
    print(f"CST 4-way model: {sum(p.numel() for p in model_cst.parameters() if p.requires_grad):,} trainable params")

    # Test 2: AF binary with cross-attention
    model_af = ImprovedEvidenceModel(
        num_classes=2, frozen_backbone=backbone, use_cross_attention=True
    ).to(device)
    print(f"AF binary model (with attention): {sum(p.numel() for p in model_af.parameters() if p.requires_grad):,} trainable params")

    # Test 3: With Transformer encoder
    model_transformer = ImprovedEvidenceModel(
        num_classes=4, frozen_backbone=backbone, use_transformer=True
    ).to(device)
    print(f"CST with Transformer: {sum(p.numel() for p in model_transformer.parameters() if p.requires_grad):,} trainable params")

    # Test forward pass
    batch = {
        'xyz': torch.randn(16, 3, 25, device=device),
        'neighbors': torch.randn(16, 20, 3, 25, device=device),
        'endpoint': torch.randn(16, 6, device=device),
        'bold': torch.randn(16, 2, 288, device=device)
    }

    logits, diag = model_cst(batch)
    print(f"\nForward pass successful!")
    print(f"Output logits shape: {logits.shape}")
    print(f"Correction magnitude: {diag['correction'].abs().mean():.3f}")
    print(f"Class priors: {diag['class_prior']}")
    print(f"Max correction: {diag['max_correction']:.3f}")

    print("\n✓ All tests passed!")
