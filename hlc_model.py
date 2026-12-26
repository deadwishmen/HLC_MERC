"""HLC-MERC with the original checkpoint keys, three GRUs and a virtual adapter step."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def batch(rows, device):
    def pad(values, dtype, fill=0):
        seq = [torch.as_tensor(v, dtype=dtype) for v in values]
        return pad_sequence(seq, batch_first=True, padding_value=fill).to(device)

    xs = [pad([np.asarray(r["x"][i]) for r in rows], torch.float32) for i in range(3)]
    y = pad([r["y"] for r in rows], torch.long, -100)
    return xs, y, y.ne(-100)


class OnDevice:
    """One upload per split. Slice the time axis to the current batch maximum."""

    def __init__(self, rows, device):
        self.lengths = [len(r["y"]) for r in rows]
        self.xs, self.y, _ = batch(rows, device)
        self.device = self.y.device

    def __len__(self):
        return len(self.lengths)

    def count(self, ids):
        return sum(self.lengths[i] for i in ids)

    def get(self, ids):
        width = max(self.lengths[i] for i in ids)
        ix = torch.tensor(ids, dtype=torch.long).to(self.device, non_blocking=True)
        xs = [x[:, :width].index_select(0, ix) for x in self.xs]
        y = self.y[:, :width].index_select(0, ix)
        return xs, y, y.ne(-100)


def corrupt(xs, severity=0.5, kind="soft", generator=None):
    def one(x):
        if kind == "soft":
            noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)
            rms = x.square().mean(-1, keepdim=True).sqrt().clamp_min(0.1)
            return x + severity * noise * rms
        if kind == "hard":
            mask = torch.rand((*x.shape[:-1], 1), device=x.device, generator=generator)
            return x * (mask >= severity)
        if kind == "all":
            return torch.zeros_like(x)
        if kind == "clean":
            return x
        raise ValueError(f"Unknown corruption {kind!r}")

    return [one(x) for x in xs]


def compact_grus(module):
    """Run after device moves and weight loads, never inside the hot forward loop."""
    for layer in module.modules():
        if isinstance(layer, nn.GRU):
            layer.flatten_parameters()


class Branch(nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        self.proj = nn.Linear(d, h)
        self.context = nn.GRU(h, h, batch_first=True)
        self.adapter = nn.Linear(h, h)
        self.head = nn.Linear(h, k)

    def encode(self, x):
        return self.context(self.proj(x))[0]

    def forward(self, x):
        raw = self.encode(x)
        z = raw + self.adapter(raw)
        return z, self.head(z)


class Model(nn.Module):
    def __init__(self, dims, h, k, prior):
        super().__init__()
        self.dims, self.hidden, self.classes = dims, h, k
        self.branches = nn.ModuleList([Branch(d, h, k) for d in dims])
        self.quality = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, 1)) for d in dims]
        )
        self.rel = nn.ModuleList([nn.Linear(h, 1) for _ in dims])
        self.fuse = nn.Linear(3 * h, k)
        self.register_buffer("prior", prior)
        self.register_buffer("gain", torch.zeros(3))
        self.use_quality = True
        self.fallback = True

    @torch.no_grad()
    def qualities(self, xs):
        if not self.use_quality:
            return xs[0].new_ones((*xs[0].shape[:-1], 3))
        return torch.cat([net(x).float().sigmoid() for net, x in zip(self.quality, xs)], -1)

    def combine(self, z, q):
        # Keep exp, normalization, prior mixing and probabilities in FP32.
        logits = torch.cat([2 * r(v).float().tanh() for r, v in zip(self.rel, z)], -1)
        e = q * logits.exp()
        c = 0.1 if self.fallback else 0.0
        den = (e.sum(-1, keepdim=True) + c).clamp_min(1e-12)
        w, w0 = e / den, c / den
        fused = torch.cat([v * w[..., i : i + 1] for i, v in enumerate(z)], -1)
        return w0 * self.prior + (1 - w0) * self.fuse(fused).float().softmax(-1)

    def forward(self, xs):
        z, u = zip(*(branch(x) for branch, x in zip(self.branches, xs)))
        q = self.qualities(xs)
        return self.combine(z, q), u, q


def ce_map(logits, y):
    # Padded rows have zero loss. No GPU nonzero()/boolean gather per training step.
    return F.cross_entropy(
        logits.float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none"
    ).view_as(y)


def nll_map(p, y):
    logp = p.float().clamp_min(1e-8).log()
    return F.nll_loss(logp.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none").view_as(y)


def objective(model, x, y, mask, c, adaptive=True, scale=None):
    # Stack clean and corrupted inputs for one GRU call per modality.
    p, u, q = model([torch.cat((a, b), 0) for a, b in zip(x, c)])
    yy = torch.cat((y, y), 0).masked_fill(~torch.cat((mask, mask), 0), -100)
    coeff = (
        0.2 + 0.5 * model.gain / (model.gain + 0.01) if adaptive else torch.full_like(model.gain, 0.2)
    )
    aux = torch.stack([ce_map(logits, yy) for logits in u], -1)
    clean, damaged = aux.chunk(2, 0)
    q_bad = q.chunk(2, 0)[1]
    total = 0.5 * nll_map(p, yy).sum() + (coeff * clean + 0.2 * q_bad * damaged).sum() / 3
    return total * (scale if scale is not None else mask.sum().clamp_min(1).reciprocal())


class TrainingObjective(nn.Module):
    """One forward/backward for DDP. The wrapper is never serialized."""

    def __init__(self, model, adaptive):
        super().__init__()
        self.model = model
        self.adaptive = adaptive

    def forward(self, x, y, mask, c, scale):
        return objective(self.model, x, y, mask, c, self.adaptive, scale)


def controller(model, a, b):
    """FP32 virtual step on adapters only. Reuse frozen GRU outputs for all 3 probes."""
    was_training = model.training
    model.eval()
    x, y, m = a
    xb, yb, mb = b
    try:
        with torch.no_grad():
            raw_b = [br.encode(v) for br, v in zip(model.branches, xb)]
            z_b = [r + br.adapter(r) for br, r in zip(model.branches, raw_b)]
            q_b = model.qualities(xb)

            # Use the same reduction for all four likelihoods (gains can be tiny).
            def score(z):
                return nll_map(model.combine(z, q_b), yb).sum() / mb.sum()

            base = score(z_b)
        gains = []
        for i, br in enumerate(model.branches):
            with torch.no_grad():
                raw_a = br.encode(x[i])
            with torch.enable_grad():
                logits = br.head(raw_a + br.adapter(raw_a))
                loss = ce_map(logits, y).sum() / m.sum()
                w, bias = br.adapter.weight, br.adapter.bias
                gw, gb = torch.autograd.grad(loss, (w, bias))
            with torch.no_grad():
                norm = (gw.square().sum() + gb.square().sum()).sqrt()
                new_w = w - 0.01 * gw / (norm + 1e-8)
                new_b = bias - 0.01 * gb / (norm + 1e-8)
                z = list(z_b)
                z[i] = raw_b[i] + F.linear(raw_b[i], new_w, new_b)
                gains.append((base - score(z)).clamp_min(0))
        with torch.no_grad():
            model.gain.mul_(0.9).add_(torch.stack(gains), alpha=0.1)
    finally:
        model.train(was_training)
