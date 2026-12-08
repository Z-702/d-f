import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.model import EndpointMLP, SelectiveFMRIEncoder


class FrozenNeighborFusionBase(nn.Module):
    """Expose frozen Neighbor3D geometry features without changing its weights."""

    def __init__(self, pretrained):
        super().__init__()
        self.frozen = pretrained
        for parameter in self.frozen.parameters():
            parameter.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        self.frozen.eval()
        return self

    def geometry(self, target, neighbors):
        with torch.no_grad():
            batch_size, _, points = target.shape
            repeated = target.unsqueeze(1).expand(-1, self.frozen.k, -1, -1)
            pairs = torch.cat([repeated, neighbors], dim=2).permute(0, 1, 3, 2)
            encoded = self.frozen.fc(pairs).permute(0, 3, 1, 2)
            aggregated = torch.max(encoded, dim=2).values
            feature = self.frozen.pn(aggregated)
            logits = self.frozen.cls(feature)
        return feature, logits


class AuxiliaryContext(nn.Module):
    def __init__(self, endpoint_dim=128, fmri_dim=256):
        super().__init__()
        self.endpoint = EndpointMLP(6, endpoint_dim)
        self.fmri = SelectiveFMRIEncoder(fmri_dim)
        self.output_dim = endpoint_dim + fmri_dim

    def forward(self, endpoint, fmri):
        return torch.cat([self.endpoint(endpoint), self.fmri(fmri)], dim=1)


class FrozenNeiFiLMAdapter(FrozenNeighborFusionBase):
    """Low-rank fMRI-conditioned FiLM correction over frozen dMRI features."""

    def __init__(self, num_classes, pretrained, rank=128, max_correction=2.0):
        super().__init__(pretrained)
        self.auxiliary = AuxiliaryContext()
        self.geometry_down = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, rank),
            nn.GELU(),
        )
        self.condition = nn.Sequential(
            nn.Linear(self.auxiliary.output_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 2 * rank),
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(rank),
            nn.GELU(),
            nn.Linear(rank, 64),
            nn.GELU(),
            nn.Linear(64, num_classes),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.max_correction = max_correction
        self.last_correction = None

    def forward(self, target, neighbors, endpoint, fmri):
        geometry_feature, geometry_logits = self.geometry(target, neighbors)
        auxiliary_feature = self.auxiliary(endpoint, fmri)
        gamma, beta = self.condition(auxiliary_feature).chunk(2, dim=1)
        geometry_low_rank = self.geometry_down(geometry_feature)
        modulation = geometry_low_rank * torch.tanh(gamma) + torch.tanh(beta)
        raw_correction = self.readout(modulation)
        correction = self.max_correction * torch.tanh(
            raw_correction / self.max_correction
        )
        self.last_correction = correction.detach()
        return F.log_softmax(geometry_logits + correction, dim=1)


class FrozenNeiBilinearFusion(FrozenNeighborFusionBase):
    """Factorized bilinear interaction between dMRI and endpoint-fMRI features."""

    def __init__(self, num_classes, pretrained, rank=128, max_correction=2.0):
        super().__init__(pretrained)
        self.auxiliary = AuxiliaryContext()
        self.geometry_projection = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, rank),
            nn.Tanh(),
        )
        self.auxiliary_projection = nn.Sequential(
            nn.LayerNorm(self.auxiliary.output_dim),
            nn.Linear(self.auxiliary.output_dim, rank),
            nn.Tanh(),
        )
        self.readout = nn.Sequential(
            nn.Linear(rank, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.max_correction = max_correction
        self.last_correction = None

    def forward(self, target, neighbors, endpoint, fmri):
        geometry_feature, geometry_logits = self.geometry(target, neighbors)
        auxiliary_feature = self.auxiliary(endpoint, fmri)
        interaction = self.geometry_projection(geometry_feature)
        interaction = interaction * self.auxiliary_projection(auxiliary_feature)
        interaction = torch.sign(interaction) * torch.sqrt(interaction.abs() + 1e-8)
        interaction = F.normalize(interaction, p=2, dim=1)
        raw_correction = self.readout(interaction)
        correction = self.max_correction * torch.tanh(
            raw_correction / self.max_correction
        )
        self.last_correction = correction.detach()
        return F.log_softmax(geometry_logits + correction, dim=1)


def build_novel_fusion(name, num_classes, pretrained):
    models = {
        "film": FrozenNeiFiLMAdapter,
        "bilinear": FrozenNeiBilinearFusion,
    }
    if name not in models:
        raise ValueError(f"Unknown fusion model {name!r}; choose from {sorted(models)}")
    return models[name](num_classes, pretrained)
