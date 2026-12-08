"""Temperature-calibrated AF correction gate used in the HCP benchmark."""

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def temperature(raw,y):
    a=raw.astype(np.float64)
    t=np.arange(len(y))
    def nll(log_t):
        z=a/np.exp(log_t)
        return float((logsumexp(z,axis=1)-z[t,y]).mean())
    res=minimize_scalar(nll,method="bounded",bounds=(np.log(.05),np.log(100.)))
    assert res.success and np.isfinite(res.fun)
    return float(np.exp(res.x)) if res.fun<nll(0.) else 1.


def confidence(raw,temp):
    return softmax(raw.astype(np.float64)/temp,axis=1).max(1)


def waveform_model(waves, pair_rows, truth, ends):
    # Keep the original empirical distribution with sample weights on duplicate rows.
    data=np.column_stack((pair_rows[:,ends],truth))
    rows,counts=np.unique(data,axis=0,return_counts=True)
    x=waves[rows[:,:-1]].reshape(len(rows),-1)
    y=rows[:,-1]
    scaler=StandardScaler().fit(x,sample_weight=counts)
    clf=LogisticRegression(C=1.,max_iter=250).fit(scaler.transform(x),y,sample_weight=counts)
    assert np.array_equal(clf.classes_,np.arange(int(y.max())+1))
    def predict(pairs):
        signals=waves[pairs[:,ends]].reshape(len(pairs),-1)
        return clf.predict_proba(scaler.transform(signals))
    return predict


def features(z,e,temp,support=None):
    d,new=z.argmax(1),e.argmax(1)
    n=np.arange(len(d))
    p=confidence(z,temp)
    top=np.sort(z,axis=1)[:,-2:]
    delta=e-z
    centered=delta-delta.mean(1,keepdims=True)
    move_f=(new&1)-(d&1)
    move_p=((new>>1)&1)-((d>>1)&1)
    if support is None:
        sb,sf,sp=np.zeros((3,len(d)),np.float32)
    else:
        joint,front,post=support
        sb=joint[n,new]-joint[n,d]
        sf=move_f*(2*front[:,1]-1.)
        sp=move_p*(2*post[:,1]-1.)
    eye=np.eye(4,dtype=np.float32)
    x=np.column_stack((p,top[:,1]-top[:,0],np.linalg.norm(centered,axis=1),
                       e[n,new]-e[n,d],sb,sf,sp,eye[d],eye[new],move_f,move_p))
    return x.astype(np.float32),d,new,sb


def apply_meta(torch,model,scale,x,d,new):
    flip=new!=d
    prob=np.zeros((len(x),3),np.float32)
    prob[:,0]=1
    if flip.any():
        xx=torch.from_numpy(scale.transform(x[flip]).astype(np.float32))
        with torch.inference_mode():
            prob[flip]=torch.cat([model(v).softmax(1) for v in xx.split(4096)]).numpy()
    accept=flip&(prob[:,1]>prob[:,2])
    return accept,prob


def pick_threshold(score, utility):
    """Search strict score cutoffs with tied scores accepted or rejected together."""
    positive = score > 0
    values, utility = score[positive], utility[positive]
    if not len(values):
        return dict(threshold=1., net=0, accepted=0)
    order = np.argsort(-values, kind="stable")
    values = values[order]
    boundary = np.r_[np.flatnonzero(values[:-1] != values[1:]) + 1, len(values)]
    net = np.r_[0, np.cumsum(utility[order])[boundary - 1]]
    best = int(net.argmax())
    if best == 0:
        return dict(threshold=1., net=0, accepted=0)
    n = int(boundary[best - 1])
    cutoff = float(values[n]) if n < len(values) else 0.
    assert int((values > cutoff).sum()) == n
    return dict(threshold=cutoff, net=int(net[best]), accepted=n)


def train_gate(torch, x, target, seed):
    assert len(x) == len(target) and len(target) > 0
    scaler = StandardScaler().fit(x)
    xx = torch.from_numpy(scaler.transform(x).astype(np.float32))
    y = torch.from_numpy(target.astype(np.int64))
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(xx.shape[1], 16), torch.nn.GELU(),
                                torch.nn.Linear(16, 3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    rng = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(20):
        total = 0.
        for batch in torch.randperm(len(y), generator=rng).split(512):
            loss = torch.nn.functional.cross_entropy(model(xx[batch]), y[batch])
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / len(y))
    return model.eval(), scaler, dict(loss=losses, outcomes=np.bincount(target, minlength=3).tolist())


def score_gate(torch, model, scaler, features, old, proposal):
    _, p = apply_meta(torch, model, scaler, features, old, proposal)
    return p[:, 1] - p[:, 2]


def fit_bold_support(waves, pairs, labels):
    """Fit the joint, frontal, and posterior support models on base-training subjects."""
    return (
        waveform_model(waves, pairs, labels, [0, 1]),
        waveform_model(waves, pairs, labels & 1, [0]),
        waveform_model(waves, pairs, (labels >> 1) & 1, [1]),
    )


def predict_bold_support(models, pairs):
    """Return joint four-class and two endpoint-specific binary probabilities."""
    return tuple(model(pairs) for model in models)


class AccuracyGate:
    """Learn when to accept the four-class AF Evidence candidate."""

    @classmethod
    def fit(cls, geometry_fit, evidence_fit, labels_fit, geometry_tune,
            evidence_tune, labels_tune, *, support_fit=None, support_tune=None, seed=43):
        """Fit temperature and Gate on one split, then tune acceptance on another."""
        if (support_fit is None) != (support_tune is None):
            raise ValueError("Provide BOLD support to both splits, or use neither")
        gate = cls()
        gate.temperature = temperature(geometry_fit, labels_fit)
        x, old, candidate, _ = features(geometry_fit, evidence_fit, gate.temperature, support_fit)
        changed = old != candidate
        outcomes = np.where(candidate == labels_fit, 1, np.where(old == labels_fit, 2, 0))
        gate.model, gate.scaler, gate.training = train_gate(torch, x[changed], outcomes[changed], seed)
        x, old, candidate, _ = features(geometry_tune, evidence_tune, gate.temperature, support_tune)
        scores = score_gate(torch, gate.model, gate.scaler, x, old, candidate)
        utility = (candidate == labels_tune).astype(int) - (old == labels_tune).astype(int)
        gate.policy = pick_threshold(scores, utility)
        gate.uses_bold = support_fit is not None
        return gate

    def predict(self, geometry, evidence, *, support=None):
        """Return final probabilities, an acceptance mask, and candidate utility scores."""
        if self.uses_bold != (support is not None):
            raise ValueError("Use the same BOLD support mode in fitting and inference")
        x, old, candidate, _ = features(geometry, evidence, self.temperature, support)
        scores = score_gate(torch, self.model, self.scaler, x, old, candidate)
        accepted = (old != candidate) & (scores > self.policy["threshold"])
        probabilities = np.where(accepted[:, None], softmax(evidence, axis=1), softmax(geometry, axis=1))
        return probabilities, accepted, scores
