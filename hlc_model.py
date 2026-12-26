"""HLC-MERC with QS-PCFH post-backbone layers, three GRUs and counterfactual controller."""

import math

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
    if kind == "asymmetric":
        b_shape = (*xs[0].shape[:-1], 1)
        dev = xs[0].device
        n_mod = len(xs)
        drop = torch.rand((*xs[0].shape[:-1], n_mod), device=dev, generator=generator) < severity
        all_dropped = drop.all(dim=-1, keepdim=True)
        keep_idx = torch.randint(0, n_mod, b_shape, device=dev, generator=generator)
        rescue = F.one_hot(keep_idx.squeeze(-1), num_classes=n_mod).bool()
        drop = drop & ~(all_dropped & rescue)
        out = []
        for i, x in enumerate(xs):
            d_mask = drop[..., i : i + 1]
            noisy_flag = (
                torch.rand(b_shape, device=dev, generator=generator) < (0.5 * severity)
            ) & ~d_mask
            noise = torch.randn(x.shape, dtype=x.dtype, device=dev, generator=generator)
            rms = x.square().mean(-1, keepdim=True).sqrt().clamp_min(0.1)
            x_noisy = x + severity * noise * rms
            out.append(torch.where(d_mask, torch.zeros_like(x), torch.where(noisy_flag, x_noisy, x)))
        return out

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
        # Conversational backbone (proj + GRU) kept unchanged.
        self.proj = nn.Linear(d, h)
        self.context = nn.GRU(h, h, batch_first=True)

        # Post-backbone Pillar 1: Causal Multi-Timescale Predictive-Coding Adapter (PC-Adapter).
        self.timescales = math.gcd(h, 4)
        r = max(8, h // 2)
        self.ema_logit = nn.Parameter(torch.linspace(-0.8, 2.4, self.timescales))
        self.pc_norm = nn.LayerNorm(h)
        self.pred_proj = nn.Linear(h, h, bias=False)
        self.pc_down = nn.Linear(4 * h, 2 * r)
        self.pc_up = nn.Linear(r, h)
        nn.init.normal_(self.pc_up.weight, std=0.02)
        nn.init.zeros_(self.pc_up.bias)

        self.adapter_norm = nn.LayerNorm(h)
        self.adapter = nn.Linear(h, h)
        self.head = nn.Linear(h, k)

    def encode(self, x):
        return self.context(self.proj(x))[0]

    def _causal_mood(self, r):
        b, t, h = r.shape
        g = self.timescales
        rg = r.float().view(b, t, g, h // g)
        alpha = 0.05 + 0.93 * torch.sigmoid(self.ema_logit.float())
        idx = torch.arange(t, device=r.device, dtype=torch.float32)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        causal = diff >= 0
        powers = (alpha.log().view(g, 1, 1) * diff.clamp_min(0.0).unsqueeze(0)).exp()
        col_scale = torch.ones((g, 1, t), device=r.device, dtype=torch.float32)
        if t > 1:
            col_scale[:, :, 1:] = (1.0 - alpha).view(g, 1, 1)
        kernel = (powers * col_scale).masked_fill(~causal.unsqueeze(0), 0.0)
        mood = torch.einsum("gts,bsgd->btgd", kernel, rg).reshape(b, t, h)
        return mood.to(r.dtype)

    def post_encode(self, raw):
        r = self.pc_norm(raw)
        mood = self._causal_mood(r)
        mood_prev = torch.cat((r[:, :1], mood[:, :-1]), dim=1) if r.size(1) > 1 else r
        surprisal = r - self.pred_proj(mood_prev)
        turn_shift = (
            r - torch.cat((r[:, :1], r[:, :-1]), dim=1) if r.size(1) > 1 else torch.zeros_like(r)
        )
        val, gate = self.pc_down(torch.cat((r, mood, surprisal, turn_shift), dim=-1)).chunk(2, dim=-1)
        return raw + self.pc_up(F.silu(gate) * val)

    def adapt(self, h_pc):
        return h_pc + self.adapter(F.gelu(self.adapter_norm(h_pc)))

    def forward(self, x):
        h_pc = self.post_encode(self.encode(x))
        z = self.adapt(h_pc)
        return z, self.head(z)


class OrthogonalQualityBridge(nn.Module):
    """Post-backbone Pillar 2: Quality-Shielded Orthogonal Cross-Branch Bridge."""

    def __init__(self, n_branches, h):
        super().__init__()
        r = max(8, h // 2)
        rg = max(4, h // 4)
        self.norms = nn.ModuleList([nn.LayerNorm(h) for _ in range(n_branches)])
        self.msg = nn.ModuleDict()
        self.gate = nn.ModuleDict()
        for i in range(n_branches):
            for j in range(n_branches):
                if i == j:
                    continue
                key = f"{j}_to_{i}"
                msg_net = nn.Sequential(
                    nn.Linear(h, r, bias=False),
                    nn.GELU(),
                    nn.Linear(r, h, bias=False),
                )
                nn.init.normal_(msg_net[-1].weight, std=0.02)
                self.msg[key] = msg_net
                self.gate[key] = nn.Sequential(
                    nn.Linear(2 * h, rg),
                    nn.SiLU(),
                    nn.Linear(rg, h),
                )

    def project_orthogonal(self, m_ji, z_if):
        z_norm_sq = z_if.square().sum(dim=-1, keepdim=True) + 1e-6
        coeff = (m_ji * z_if).sum(dim=-1, keepdim=True) / z_norm_sq
        return m_ji - coeff * z_if

    def forward(self, z_list, q):
        v_list = [norm(z) for norm, z in zip(self.norms, z_list)]
        qf = q.float()
        out = []
        for i, z_i in enumerate(z_list):
            v_i = v_list[i]
            z_if = z_i.float()
            q_i = qf[..., i : i + 1]
            rescue_need = 1.0 - 0.5 * q_i
            delta = torch.zeros_like(z_if)
            for j, v_j in enumerate(v_list):
                if i == j:
                    continue
                key = f"{j}_to_{i}"
                m_ji = self.msg[key](v_j).float()
                m_ortho = self.project_orthogonal(m_ji, z_if)
                g_ji = torch.sigmoid(self.gate[key](torch.cat((v_i, v_j), dim=-1)).float())
                shield = qf[..., j : j + 1] * rescue_need
                delta = delta + shield * g_ji * m_ortho
            out.append((z_if + delta).to(z_i.dtype))
        return out


class Model(nn.Module):
    def __init__(self, dims, h, k, prior):
        super().__init__()
        self.dims, self.hidden, self.classes = dims, h, k
        n_mod = len(dims)
        r = max(8, h // 2)
        self.branches = nn.ModuleList([Branch(d, h, k) for d in dims])
        self.quality = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Linear(h, 1)) for d in dims]
        )
        self.bridge = OrthogonalQualityBridge(n_mod, h)
        self.fuse_norms = nn.ModuleList([nn.LayerNorm(h) for _ in dims])
        self.rel = nn.ModuleList([nn.Linear(h, 1) for _ in dims])
        self.fuse = nn.Linear(n_mod * h, k)
        self.synergy_proj = nn.ModuleList([nn.Linear(h, r, bias=False) for _ in dims])
        self.synergy_head = nn.Sequential(nn.LayerNorm(r), nn.GELU(), nn.Linear(r, k))
        nn.init.normal_(self.synergy_head[-1].weight, std=0.02)
        nn.init.zeros_(self.synergy_head[-1].bias)
        self.register_buffer("prior", prior)
        self.register_buffer("gain", torch.zeros(n_mod))
        self.use_quality = True
        self.fallback = True

    @torch.no_grad()
    def qualities(self, xs):
        pres = torch.cat(
            [1.0 - (-x.float().square().mean(-1, keepdim=True) * 1e4).exp() for x in xs], -1
        )
        if not self.use_quality:
            return pres if self.fallback else xs[0].new_ones((*xs[0].shape[:-1], len(xs)))
        raw_q = torch.cat([net(x).float().sigmoid() for net, x in zip(self.quality, xs)], -1)
        return raw_q * pres

    def combine(self, z, q):
        # Post-backbone Pillar 2: Orthogonal quality-shielded cross-branch rescue.
        zb = self.bridge(z, q)
        zn = [norm(v) for norm, v in zip(self.fuse_norms, zb)]

        # Post-backbone Pillar 3: Subspace-aligned expert consensus & Homeostatic STE fusion.
        u_b = [br.head(v).float() for br, v in zip(self.branches, zb)]
        log_k = math.log(max(2, self.classes))
        certs = []
        for logits_i in u_b:
            p_i = logits_i.softmax(-1)
            ent_i = -(p_i * p_i.clamp_min(1e-8).log()).sum(-1, keepdim=True) / log_k
            certs.append(1.0 - ent_i)

        qf = q.float()
        rel_logits = torch.cat(
            [2.0 * r_net(v).float().tanh() + 0.5 * c_i for r_net, v, c_i in zip(self.rel, zn, certs)],
            -1,
        )
        e = qf * rel_logits.exp()
        c = 0.1 if self.fallback else 0.0
        den = (e.sum(-1, keepdim=True) + c).clamp_min(1e-12)
        w0 = c / den

        n_mod = len(zb)
        e_sum = e.sum(-1, keepdim=True)
        w_cond = torch.where(e_sum > 1e-8, e / e_sum.clamp_min(1e-8), torch.full_like(e, 1.0 / n_mod))
        if self.training:
            q_sum = qf.sum(-1, keepdim=True)
            q_share = torch.where(
                q_sum > 1e-8, qf / q_sum.clamp_min(1e-8), torch.full_like(qf, 1.0 / n_mod)
            )
            w_floor = 0.7 * w_cond + 0.3 * q_share
            w_ste = w_cond + (w_floor - w_cond).detach()
        else:
            w_ste = w_cond

        consensus = sum(w_ste[..., i : i + 1] * u_b[i] for i in range(n_mod))
        fused_feat = torch.cat([v * w_ste[..., i : i + 1].to(v.dtype) for i, v in enumerate(zn)], -1)
        linear_logits = self.fuse(fused_feat).float()

        proj = [sp(v).float() for sp, v in zip(self.synergy_proj, zn)]
        syn = torch.zeros_like(proj[0])
        for i in range(n_mod):
            for j in range(i + 1, n_mod):
                qi, qj = qf[..., i : i + 1], qf[..., j : j + 1]
                q_harm = (2.0 * qi * qj) / (qi + qj + 1e-8)
                syn = syn + q_harm * (proj[i] * proj[j])
        syn_logits = self.synergy_head(syn.to(zn[0].dtype)).float()

        joint_probs = (consensus + linear_logits + syn_logits).softmax(-1)
        return w0 * self.prior + (1.0 - w0) * joint_probs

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
    if adaptive:
        mean_g = model.gain.mean().clamp_min(1e-6)
        coeff = 0.2 + 0.5 * model.gain / (model.gain + mean_g)
    else:
        coeff = torch.full_like(model.gain, 0.2)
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
    """Post-backbone Pillar 4: FP32 counterfactual virtual step on adapters."""
    was_training = model.training
    model.eval()
    x, y, m = a
    xb, yb, mb = b
    try:
        with torch.no_grad():
            pc_b = [br.post_encode(br.encode(v)) for br, v in zip(model.branches, xb)]
            act_b = [F.gelu(br.adapter_norm(h)) for br, h in zip(model.branches, pc_b)]
            z_b = [h + br.adapter(act) for br, h, act in zip(model.branches, pc_b, act_b)]
            q_b = model.qualities(xb)

            def score(z, q_override=None):
                q_use = q_b if q_override is None else q_override
                return nll_map(model.combine(z, q_use), yb).sum() / mb.sum()

            base = score(z_b)
        gains = []
        for i, br in enumerate(model.branches):
            with torch.no_grad():
                pc_a = br.post_encode(br.encode(x[i]))
                act_a = F.gelu(br.adapter_norm(pc_a))
            with torch.enable_grad():
                logits = br.head(pc_a + br.adapter(act_a))
                loss = ce_map(logits, y).sum() / m.sum()
                w, bias = br.adapter.weight, br.adapter.bias
                gw, gb = torch.autograd.grad(loss, (w, bias))
            with torch.no_grad():
                norm = (gw.square().sum() + gb.square().sum()).sqrt()
                new_w = w - 0.02 * gw / (norm + 1e-8)
                new_b = bias - 0.02 * gb / (norm + 1e-8)
                z = list(z_b)
                z[i] = pc_b[i] + F.linear(act_b[i], new_w, new_b)
                joint_gain = (base - score(z)).clamp_min(0)
                q_cf = q_b.clone()
                for j in range(len(model.branches)):
                    if j != i:
                        q_cf[..., j] = q_cf[..., j] * 0.25
                cf_gain = (score(z_b, q_cf) - score(z, q_cf)).clamp_min(0)
                gains.append(0.5 * joint_gain + 0.5 * cf_gain)
        with torch.no_grad():
            model.gain.mul_(0.9).add_(torch.stack(gains), alpha=0.1)
    finally:
        model.train(was_training)
