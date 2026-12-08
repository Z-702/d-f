"""Residual fusion options for the AF Broca temperature-scaled backbone."""
from math import isfinite, log

import torch
from torch import nn
from torch.nn import functional as F

AUX_WEIGHT = .1
CAP = 2.
TANH_SCALE = 2.


def keep_correct_margin(base, fused, labels, margin_floor):
    """Penalize loss of a small positive margin on already-correct backbone rows."""
    true_index = labels[:, None]
    other_index = (1-labels)[:, None]
    base_margin = (base.gather(1, true_index)-base.gather(1, other_index)).squeeze(1)
    final_margin = (fused.gather(1, true_index)-fused.gather(1, other_index)).squeeze(1)
    correct = base.argmax(1) == labels
    floor = base_margin.detach().clamp(max=margin_floor)
    return (F.relu(floor-final_margin)*correct).sum()/correct.sum().clamp(min=1)


def build_evidence(trainer, backbone, *, temperature, mode, no_harm_weight=0.,
                   no_harm_margin=.25, confidence_envelope=False):
    """Accept calibrated logits in forward_cached, raw geometry in forward."""
    if mode not in ("scaled_residual", "confidence_gate"):
        raise ValueError(f"unknown AF fusion mode {mode!r}")
    if confidence_envelope and mode != "confidence_gate":
        raise ValueError("confidence_envelope requires a learned confidence gate")
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not isfinite(no_harm_weight) or not isfinite(no_harm_margin) or min(no_harm_weight,no_harm_margin) < 0:
        raise ValueError("no-harm parameters must be finite and nonnegative")
    base_type = trainer.original.FrozenNeiDirichletEvidence

    class AFEvidence(base_type):
        def __init__(self):
            super().__init__(2, backbone, max_correction=CAP)
            self.register_buffer("temperature", torch.tensor(float(temperature), dtype=torch.float64))
            self.no_harm_weight = no_harm_weight
            self.no_harm_margin = no_harm_margin
            self.mode = mode
            self._batch_prediction = None
            self.last_gate = None
            if self.mode == "confidence_gate":
                # The signed calibrated margin encodes predicted class and confidence.
                # Initialize at the scale-matched residual when T is comfortably above 1.
                initial = max(.02, min(.98, 1./temperature))
                channels = self.evidence_head[0].in_features
                self.gate = nn.Sequential(nn.Linear(channels+1,32),nn.GELU(),nn.Linear(32,1))
                nn.init.zeros_(self.gate[-1].weight)
                nn.init.constant_(self.gate[-1].bias, log(initial/(1.-initial)))

        def forward_cached(self, calibrated_logits, endpoint, bold):
            z = calibrated_logits.detach()
            endpoint_feature = self.endpoint(endpoint)
            bold_feature = self.fmri(bold)
            features = torch.cat((endpoint_feature,bold_feature),dim=1)
            evidence = F.softplus(self.evidence_head(features))
            self._alpha = 1.+evidence
            log_alpha = self._alpha.log()
            centered = log_alpha-log_alpha.mean(dim=1,keepdim=True)
            strength = evidence.sum(dim=1,keepdim=True)
            prior = self.log_prior_strength.exp().clamp(.1,100.)
            reliability = strength/(strength+2.*prior)
            residual = CAP*reliability*torch.tanh(centered/TANH_SCALE)
            if self.mode == "confidence_gate":
                margin = z[:,1:2]-z[:,0:1]
                gate_input = torch.cat((features,margin.clamp(-12.,12.)),dim=1)
                factor = torch.sigmoid(self.gate(gate_input))
                if confidence_envelope:
                    factor = factor * (2. * torch.sigmoid(-margin.abs()))
            else:
                factor = self.temperature.reciprocal().to(dtype=z.dtype)
            correction = factor*residual
            result = z+correction
            self._batch_prediction = (z,result)
            self.last_gate = factor.detach()
            self.last_correction = correction.detach()
            return result

        def forward(self, target, neighbors, endpoint, fmri):
            _, raw = self.geometry(target,neighbors)
            calibrated = raw/self.temperature.to(dtype=raw.dtype)
            return F.log_softmax(self.forward_cached(calibrated,endpoint,fmri),dim=1)

        def auxiliary_loss(self, labels):
            loss = super().auxiliary_loss(labels)
            if self.no_harm_weight:
                base, fused = self._batch_prediction
                # The shared trainer multiplies auxiliary_loss by AUX_WEIGHT.
                loss = loss+(self.no_harm_weight/AUX_WEIGHT)*keep_correct_margin(
                    base,fused,labels,self.no_harm_margin)
            return loss

    return AFEvidence()
