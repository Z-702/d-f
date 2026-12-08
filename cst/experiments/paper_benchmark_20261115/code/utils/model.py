import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Basic Blocks ---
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
    def forward(self, x): return self.net(x) # Logits

# --- Specific Encoders ---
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

# --- Integrated Models ---
class SelectiveFMRIPoolingNet(nn.Module):
    """For train_fmri_only.py"""
    def __init__(self, num_classes):
        super().__init__()
        self.enc = FMRISeriesEncoder(in_ch=1)
        self.cls = SimpleClassifier(num_classes, in_dim=256, h_dims=[128])
    def forward(self, x):
        feat = torch.max(self.enc(x[:, 0:1]), self.enc(x[:, 1:2]))
        return F.log_softmax(self.cls(feat), dim=1)

class EndpointFusionClassifier(nn.Module):
    """For train_endpoint_and_fmri.py"""
    def __init__(self, num_classes, ep_dim=128, fmri_dim=256):
        super().__init__()
        self.ep_enc = EndpointMLP(6, ep_dim)
        self.fmri_enc = SelectiveFMRIEncoder(fmri_dim)
        self.cls = SimpleClassifier(num_classes, in_dim=ep_dim+fmri_dim)
    def forward(self, ep_xyz, fmri):
        return F.log_softmax(self.cls(torch.cat([self.ep_enc(ep_xyz), self.fmri_enc(fmri)], 1)), dim=1)

class PointNetXYZLogits(nn.Module):
    """Baseline PointNet"""
    def __init__(self, num_classes):
        super().__init__()
        self.enc = PointNetEncoder(in_ch=3)
        self.cls = SimpleClassifier(num_classes, in_dim=1024)
    def forward(self, x): return self.cls(self.enc(x))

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

# --- Frozen Fusion Models (Bias Generators) ---
class BaseFrozenModel(nn.Module):
    def __init__(self, frozen_model):
        super().__init__()
        self.frozen = frozen_model
        for p in self.frozen.parameters(): p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        # Frozen BatchNorm statistics are part of the pretrained geometric prior.
        self.frozen.eval()
        return self
    
class FrozenPointNetFMRIMod(BaseFrozenModel):
    """For train_3d_fmri_5fold.py"""
    def __init__(self, num_classes, pretrained, fmri_dim=256):
        super().__init__(pretrained)
        self.fmri = SelectiveFMRIEncoder(fmri_dim)
        self.bias = nn.Sequential(nn.Linear(fmri_dim, (fmri_dim+num_classes)//2), nn.ReLU(),
                                  nn.Linear((fmri_dim+num_classes)//2, num_classes))
    def forward(self, xyz, fmri):
        with torch.no_grad(): base = self.frozen(xyz)
        return F.log_softmax(base + self.bias(self.fmri(fmri)), dim=1)

class FrozenPointNetFusedAuxMod(BaseFrozenModel):
    """For train_3d_endfmri_5fold.py"""
    def __init__(self, num_classes, pretrained, ep_dim=128, fmri_dim=256, fused_dim=256):
        super().__init__(pretrained)
        self.ep_enc = EndpointMLP(6, ep_dim)
        self.fmri_enc = SelectiveFMRIEncoder(fmri_dim)
        self.fusion = nn.Sequential(nn.Linear(ep_dim+fmri_dim, fused_dim), nn.BatchNorm1d(fused_dim), nn.ReLU(),
                                    nn.Linear(fused_dim, fused_dim), nn.BatchNorm1d(fused_dim), nn.ReLU())
        self.bias = nn.Sequential(nn.Linear(fused_dim, num_classes), nn.ReLU(), nn.Linear(num_classes, num_classes)) # Simplification
    def forward(self, xyz, ep, fmri):
        with torch.no_grad(): base = self.frozen(xyz)
        aux = self.fusion(torch.cat([self.ep_enc(ep), self.fmri_enc(fmri)], 1))
        return F.log_softmax(base + self.bias(aux), dim=1)

class FrozenNeiFusedAuxMod(BaseFrozenModel):
    """For train_nei_endfmri_5fold.py"""
    def __init__(self, num_classes, pretrained, ep_dim=128, fmri_dim=256, fused_dim=128):
        super().__init__(pretrained)
        self.ep_enc = EndpointMLP(6, ep_dim)
        self.fmri_enc = SelectiveFMRIEncoder(fmri_dim)
        self.fusion = nn.Sequential(nn.Linear(ep_dim+fmri_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4),
                                    nn.Linear(512, fused_dim), nn.BatchNorm1d(fused_dim), nn.ReLU())
        self.bias = nn.Sequential(nn.Linear(fused_dim, 64), nn.ReLU(), nn.Dropout(0.4), nn.Linear(64, num_classes))
    def forward(self, tgt, nei, ep, fmri):
        with torch.no_grad(): base = self.frozen(tgt, nei)
        aux = self.fusion(torch.cat([self.ep_enc(ep), self.fmri_enc(fmri)], 1))
        return F.log_softmax(base + self.bias(aux), dim=1)


class LogitInteractionGate(nn.Module):
    """Class-wise gate driven by confidence and disagreement between two logits."""
    def __init__(self, num_classes=4, hidden_dim=32, max_aux_correction=3.0):
        super().__init__()
        self.num_classes = num_classes
        self.max_aux_correction = max_aux_correction
        feature_dim = 4 * num_classes + 4
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.1)
        nn.init.constant_(self.net[-1].bias, -1.5)
        self.log_aux_temperature = nn.Parameter(torch.zeros(()))
        self.last_gate = None

    @staticmethod
    def _confidence_features(probabilities):
        entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(1, keepdim=True)
        top2 = probabilities.topk(2, dim=1).values
        margin = top2[:, :1] - top2[:, 1:2]
        return entropy, margin

    def forward(self, geometry_logits, auxiliary_logits):
        aux_temperature = self.log_aux_temperature.exp().clamp(0.25, 4.0)
        calibrated_aux = auxiliary_logits / aux_temperature
        geometry_prob = F.softmax(geometry_logits, dim=1)
        auxiliary_prob = F.softmax(calibrated_aux, dim=1)
        geometry_entropy, geometry_margin = self._confidence_features(geometry_prob)
        auxiliary_entropy, auxiliary_margin = self._confidence_features(auxiliary_prob)
        interaction = torch.cat(
            [
                geometry_prob,
                auxiliary_prob,
                torch.abs(geometry_prob - auxiliary_prob),
                geometry_prob * auxiliary_prob,
                geometry_entropy,
                auxiliary_entropy,
                geometry_margin,
                auxiliary_margin,
            ],
            dim=1,
        )
        gate = torch.sigmoid(self.net(interaction))
        bounded_aux = self.max_aux_correction * torch.tanh(
            calibrated_aux / self.max_aux_correction
        )
        self.last_gate = gate.detach()
        return geometry_logits + gate * bounded_aux


class FrozenNeiGatedAuxMod(BaseFrozenModel):
    """Frozen dMRI backbone with calibrated, class-wise auxiliary logit fusion."""
    def __init__(self, num_classes, pretrained, ep_dim=128, fmri_dim=256, fused_dim=128):
        super().__init__(pretrained)
        self.ep_enc = EndpointMLP(6, ep_dim)
        self.fmri_enc = SelectiveFMRIEncoder(fmri_dim)
        self.fusion = nn.Sequential(
            nn.Linear(ep_dim + fmri_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, fused_dim),
            nn.BatchNorm1d(fused_dim),
            nn.ReLU(),
        )
        self.aux_logits = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )
        self.logit_fusion = LogitInteractionGate(num_classes=num_classes)

    def forward(self, tgt, nei, ep, fmri):
        with torch.no_grad():
            geometry_logits = self.frozen(tgt, nei)
        auxiliary_feature = self.fusion(
            torch.cat([self.ep_enc(ep), self.fmri_enc(fmri)], dim=1)
        )
        auxiliary_logits = self.aux_logits(auxiliary_feature)
        final_logits = self.logit_fusion(geometry_logits, auxiliary_logits)
        return F.log_softmax(final_logits, dim=1)
    
# --- 追加到 utils/model.py 末尾 ---

# 1. 拼接融合模型 (Concatenation Fusion) - 用于对比 Logits Fusion
class PointNetConcat(nn.Module):
    """Ablation: PointNet + fMRI + Endpoint (Concatenation Fusion)"""
    def __init__(self, num_classes, base_model, ep_dim=128, fmri_dim=256):
        super().__init__()
        self.enc = base_model.enc # 复用预训练的 PointNet Encoder
        for p in self.enc.parameters(): p.requires_grad = False # 冻结
        
        self.ep_enc = EndpointMLP(6, ep_dim)
        self.fmri_enc = SelectiveFMRIEncoder(fmri_dim)
        
        # 输入维度: PointNet(1024) + Ep(128) + fMRI(256) = 1408
        in_dim = 1024 + ep_dim + fmri_dim
        self.cls = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, xyz, ep, fmri):
        with torch.no_grad(): geo = self.enc(xyz)
        feat = torch.cat([geo, self.ep_enc(ep), self.fmri_enc(fmri)], dim=1)
        return F.log_softmax(self.cls(feat), dim=1)

class NeighborConcat(nn.Module):
    """Ablation: Neighbor + fMRI + Endpoint (Concatenation Fusion)"""
    def __init__(self, num_classes, base_model, ep_dim=128, fmri_dim=256):
        super().__init__()
        # 复用 Neighbor3DLogits 的组件
        self.fc, self.pn, self.k = base_model.fc, base_model.pn, base_model.k
        for m in [self.fc, self.pn]: 
            for p in m.parameters(): p.requires_grad = False # 冻结
            
        self.ep_enc = EndpointMLP(6, ep_dim)
        self.fmri_enc = SelectiveFMRIEncoder(fmri_dim)
        
        in_dim = 1024 + ep_dim + fmri_dim
        self.cls = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, tgt, nei, ep, fmri):
        with torch.no_grad():
            B, _, N = tgt.shape
            pair = torch.cat([tgt.unsqueeze(1).repeat(1,self.k,1,1), nei], 2).permute(0,1,3,2)
            agg = torch.max(self.fc(pair).permute(0,3,1,2), 2)[0]
            geo = self.pn(agg)
        
        feat = torch.cat([geo, self.ep_enc(ep), self.fmri_enc(fmri)], dim=1)
        return F.log_softmax(self.cls(feat), dim=1)

# 2. 单模态 Logits 融合变体 (Single-Modality Logits Fusion)
class FrozenPointNetEpOnly(BaseFrozenModel):
    """Ablation: PointNet + Endpoint Only (Logits Fusion)"""
    def __init__(self, num_classes, pretrained, ep_dim=128):
        super().__init__(pretrained)
        self.ep_enc = EndpointMLP(6, ep_dim)
        self.bias = nn.Sequential(nn.Linear(ep_dim, 64), nn.ReLU(), nn.Linear(64, num_classes))
    def forward(self, xyz, ep):
        with torch.no_grad(): base = self.frozen(xyz)
        return F.log_softmax(base + self.bias(self.ep_enc(ep)), dim=1)

class FrozenNeiEpOnly(BaseFrozenModel):
    """Ablation: Neighbor + Endpoint Only (Logits Fusion)"""
    def __init__(self, num_classes, pretrained, ep_dim=128):
        super().__init__(pretrained)
        self.ep_enc = EndpointMLP(6, ep_dim)
        self.bias = nn.Sequential(nn.Linear(ep_dim, 64), nn.ReLU(), nn.Linear(64, num_classes))
    def forward(self, tgt, nei, ep):
        with torch.no_grad(): base = self.frozen(tgt, nei)
        return F.log_softmax(base + self.bias(self.ep_enc(ep)), dim=1)

class FrozenNeiFMRIOnly(BaseFrozenModel):
    """Ablation: Neighbor + fMRI Only (Logits Fusion)"""
    def __init__(self, num_classes, pretrained, fmri_dim=256):
        super().__init__(pretrained)
        self.fmri_enc = SelectiveFMRIEncoder(fmri_dim)
        self.bias = nn.Sequential(nn.Linear(fmri_dim, 128), nn.ReLU(), nn.Linear(128, num_classes))
    def forward(self, tgt, nei, fmri):
        with torch.no_grad(): base = self.frozen(tgt, nei)
        return F.log_softmax(base + self.bias(self.fmri_enc(fmri)), dim=1)
