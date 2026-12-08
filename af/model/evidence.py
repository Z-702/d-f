"""AF geometry and Evidence from the matched HO/HCP experiment."""

import torch
from torch import nn
from torch.nn import functional as F


class PointNetEncoder(nn.Module):
    """Generic PointNet Encoder (B, C, N) -> (B, 1024)"""
    def __init__(self, in_ch=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024)
        )
    def forward(self, x):
        x = self.conv(x)
        x = torch.max(x, 2, keepdim=True)[0]
        return x.view(-1, 1024)


class FMRISeriesEncoder(nn.Module):
    """1D-CNN for fMRI (B, 2, T) -> (B, 256)"""
    def __init__(self, in_ch=2, feat_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 64, 7, 2, 3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 128, 5, 2, 2), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(128, feat_dim, 3, 2, 1), nn.BatchNorm1d(feat_dim), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)


class SimpleClassifier(nn.Module):
    """Generic MLP Classifier"""
    def __init__(self, num_classes, in_dim=1024, h_dims=[512, 256]):
        super().__init__()
        layers = []
        curr_dim = in_dim
        for h_dim in h_dims:
            layers.extend([nn.Linear(curr_dim, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU(), nn.Dropout(0.4)])
            curr_dim = h_dim
        layers.append(nn.Linear(curr_dim, num_classes))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)


class SelectiveFMRIEncoder(nn.Module):
    """Max-pools start/end fMRI features"""
    def __init__(self, feat_dim=256):
        super().__init__()
        self.enc = FMRISeriesEncoder(in_ch=1, feat_dim=feat_dim)
    def forward(self, x): # x: [B, 2, T]
        return torch.max(self.enc(x[:, 0:1]), self.enc(x[:, 1:2]))


class EndpointMLP(nn.Module):
    """Encodes start/end coordinates"""
    def __init__(self, in_dim=6, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.Linear(64, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU())
    def forward(self, x): return self.net(x)


class Neighbor3DLogits(nn.Module):
    """Baseline Neighbor Model"""
    def __init__(self, num_classes, k=20, h_dim=64):
        super().__init__()
        self.k = k
        self.fc = nn.Sequential(nn.Linear(6, h_dim), nn.ReLU())
        self.pn = PointNetEncoder(in_ch=h_dim)
        self.cls = SimpleClassifier(num_classes, in_dim=1024)
    def forward(self, tgt, nei): # tgt:[B,3,N], nei:[B,k,3,N]
        B, _, N = tgt.shape
        pair = torch.cat([tgt.unsqueeze(1).repeat(1,self.k,1,1), nei], 2).permute(0,1,3,2) # [B,k,N,6]
        agg = torch.max(self.fc(pair).permute(0,3,1,2), 2)[0] # [B,h,N]
        return self.cls(self.pn(agg))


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


def build_evidence(backbone):
    """Build the exact four-class, ordered-endpoint Evidence branch."""
    class OrderedBold(nn.Module):
        def __init__(self,encoder):
            super().__init__()
            self.encoder=encoder
        def forward(self,x):
            return torch.cat((self.encoder(x[:,0:1]),self.encoder(x[:,1:2])),dim=1)

    class Evidence(FrozenNeiDirichletEvidence):
        def __init__(self):
            super().__init__(4,backbone,max_correction=2.)
            self.fmri=OrderedBold(self.fmri.enc)
            self.evidence_head[0]=nn.Linear(128+2*256,256)

        def forward_cached(self,logits,xyz,bold):
            features=torch.cat((self.endpoint(xyz),self.fmri(bold)),dim=1)
            e=nn.functional.softplus(self.evidence_head(features))
            self._alpha=1.+e
            log_alpha=self._alpha.log()
            centered=log_alpha-log_alpha.mean(1,keepdim=True)
            strength=e.sum(1,keepdim=True)
            prior=self.log_prior_strength.exp().clamp(.1,100.)
            gate=strength/(strength+4*prior)
            residual=gate*self.max_correction*torch.tanh(centered/self.max_correction)
            self.last_correction=residual.detach()
            return logits+residual

    return Evidence()
