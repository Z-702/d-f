"""Paper Table1 architectures using the pinned author model definitions.

Only train/eval handling of frozen BatchNorm is repaired to honor the paper's
frozen-backbone contract. Cached logits are a mathematically equivalent path.
"""
import torch
from torch import nn
import torch.nn.functional as F
import paper_models_reference as p
from auxiliary_training import EvidenceCached


class Backbone(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.net = p.PointNetXYZLogits(4) if name == 'pointnet' else p.Neighbor3DLogits(4, 20)

    def features(self, x, neighbors=None):
        if self.name == 'pointnet':
            return self.net.enc(x)
        pairs = torch.cat([x.unsqueeze(1).repeat(1, 20, 1, 1), neighbors], 2).permute(0, 1, 3, 2)
        agg = self.net.fc(pairs).permute(0, 3, 1, 2).max(2).values
        return self.net.pn(agg)

    def forward(self, batch):
        return self.net.cls(self.features(batch['xyz'], batch.get('neighbors')))


class Auxiliary(nn.Module):
    def __init__(self, backbone, mode):
        super().__init__()
        self.backbone, self.mode = backbone, mode
        net = backbone.net
        point = backbone.name == 'pointnet'
        if mode == 'ep_only':
            cls = p.FrozenPointNetEpOnly if point else p.FrozenNeiEpOnly
        elif mode == 'fmri_only':
            cls = p.FrozenPointNetFMRIMod if point else p.FrozenNeiFMRIOnly
        elif mode == 'concat':
            cls = p.PointNetConcat if point else p.NeighborConcat
        elif mode == 'logits':
            cls = p.FrozenPointNetFusedAuxMod if point else p.FrozenNeiFusedAuxMod
        elif mode == 'evidence':
            assert not point
            cls = EvidenceCached
        else:
            raise ValueError(mode)
        # PDF Section2.2 specifies128D integrated auxiliary features. The public
        # PointNet constructor defaults256D; override that explicit discrepancy.
        self.aux = cls(4, net, fused_dim=128) if mode == 'logits' and point else cls(4, net)
        for param in backbone.parameters():
            param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # Includes shared references inside the author model.
        return self

    def forward(self, batch):
        a, mode = self.aux, self.mode
        ep = batch['ep']
        if mode == 'ep_only':
            return batch['z'] + a.bias(a.ep_enc(ep))
        bold = batch['bold']
        if mode == 'evidence':
            return a.forward_cached(batch['z'], ep, bold)
        if mode == 'fmri_only':
            enc = a.fmri if self.backbone.name == 'pointnet' else a.fmri_enc
            return batch['z'] + a.bias(enc(bold))
        if mode == 'logits':
            return batch['z'] + a.bias(a.fusion(torch.cat([a.ep_enc(ep), a.fmri_enc(bold)], 1)))
        with torch.no_grad():
            geo = self.backbone.features(batch['xyz'], batch.get('neighbors'))
        return a.cls(torch.cat([geo, a.ep_enc(ep), a.fmri_enc(bold)], 1))

    def direct(self, batch):
        """Author forward path, used solely to validate cache equivalence."""
        if self.backbone.name == 'pointnet':
            args = [batch['xyz']]
        else:
            args = [batch['xyz'], batch['neighbors']]
        if self.mode != 'fmri_only':
            args.append(batch['ep'])
        if self.mode != 'ep_only':
            args.append(batch['bold'])
        return self.aux(*args).exp()


class Standalone(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == 'deepwma_local':
            from deepwma_local import DeepWMACNN
            self.net = DeepWMACNN(4)
        elif name == 'dcnn_local':
            from dcnn_local import resnet18
            self.net = resnet18(num_classes=4)
        else:
            raise ValueError(name)

    def forward(self, batch):
        if self.name == 'dcnn_local':
            return self.net(batch['xyz'])[0]
        x = batch['xyz'].transpose(1, 2)
        flip = x.flip(1)
        rows = torch.stack([torch.cat([x, flip], 1), torch.cat([flip, x], 1)], 1)
        fibermap = rows.repeat(1, 15, 1, 1).permute(0, 3, 1, 2).contiguous()
        return self.net(fibermap)
