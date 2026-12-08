def evidence(trainer,backbone):
    nn=trainer.torch.nn
    torch=trainer.torch

    class OrderedBold(nn.Module):
        def __init__(self,encoder):
            super().__init__()
            self.encoder=encoder
        def forward(self,x):
            return torch.cat((self.encoder(x[:,0:1]),self.encoder(x[:,1:2])),dim=1)

    class Evidence(trainer.original.FrozenNeiDirichletEvidence):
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
