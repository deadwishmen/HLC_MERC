"""HLC-MERC with Speaker-Relational BiGRU-MulGAT, Cross-Modal Imputation, L_rct and Homeostatic Fusion."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence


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
        self.has_speaker = bool(rows) and all("speaker" in r for r in rows)
        if self.has_speaker:
            spk = [torch.as_tensor(r["speaker"], dtype=torch.long) for r in rows]
            self.speakers = pad_sequence(spk, batch_first=True, padding_value=0).to(self.device)
        else:
            self.speakers = None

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

    def get_full(self, ids):
        width = max(self.lengths[i] for i in ids)
        ix = torch.tensor(ids, dtype=torch.long).to(self.device, non_blocking=True)
        xs = [x[:, :width].index_select(0, ix) for x in self.xs]
        y = self.y[:, :width].index_select(0, ix)
        spk = self.speakers[:, :width].index_select(0, ix) if self.speakers is not None else None
        return xs, y, y.ne(-100), spk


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


class SpeakerMulGAT(nn.Module):
    """Bidirectional windowed Multi-Head Relational Graph Attention with Intra/Inter-Speaker edges."""

    def __init__(self, h, window=12):
        super().__init__()
        self.heads = math.gcd(h, 4)
        self.head_dim = h // self.heads
        self.window = window
        self.norm = nn.LayerNorm(h)
        self.qkv = nn.Linear(h, 4 * h, bias=False)
        self.out_proj = nn.Linear(h, h)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

        self.self_bias = nn.Parameter(torch.full((self.heads,), 0.2))
        self.dir_bias = nn.Parameter(torch.zeros(self.heads, 2))
        self.dist_decay = nn.Parameter(torch.linspace(-1.5, 0.0, self.heads))
        self.spk_bias = nn.Parameter(torch.tensor([[0.15, -0.05]]).repeat(self.heads, 1))
        self.drop_rate = 0.0

    def forward(self, raw, mask=None, speaker=None):
        b, t, h = raw.shape
        hd, d = self.heads, self.head_dim
        mask_f = mask.unsqueeze(-1).to(raw.dtype) if mask is not None else None
        x = self.norm(raw)
        if mask_f is not None:
            x = x * mask_f

        q, k, v_same, v_other = (
            tensor.view(b, t, hd, d).transpose(1, 2) for tensor in self.qkv(x).chunk(4, dim=-1)
        )
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (d**-0.5)

        idx = torch.arange(t, device=raw.device)
        rel_pos = idx.unsqueeze(0) - idx.unsqueeze(1)  # s - t (<0 past, >0 future)
        abs_dist = rel_pos.abs().float()
        in_window = abs_dist <= self.window

        self_m = (rel_pos == 0).float()
        past_m = (rel_pos < 0).float()
        fut_m = (rel_pos > 0).float()
        decay = F.softplus(self.dist_decay).view(1, hd, 1, 1)
        temp_bias = (
            self.self_bias.view(1, hd, 1, 1) * self_m
            + self.dir_bias[:, 0].view(1, hd, 1, 1) * past_m
            + self.dir_bias[:, 1].view(1, hd, 1, 1) * fut_m
            - decay * abs_dist.view(1, 1, t, t)
        )

        if speaker is not None:
            same_spk = (speaker.unsqueeze(2) == speaker.unsqueeze(1)).float().unsqueeze(1)
            spk_b = same_spk * self.spk_bias[:, 0].view(1, hd, 1, 1) + (
                1.0 - same_spk
            ) * self.spk_bias[:, 1].view(1, hd, 1, 1)
        else:
            same_spk = None
            spk_b = 0.5 * (self.spk_bias[:, 0] + self.spk_bias[:, 1]).view(1, hd, 1, 1)

        scores = scores + temp_bias + spk_b
        if mask is not None:
            valid_pair = in_window.unsqueeze(0) & mask.unsqueeze(2) & mask.unsqueeze(1)
            eye = torch.eye(t, dtype=torch.bool, device=raw.device).unsqueeze(0)
            allow = valid_pair | (~mask.unsqueeze(2) & eye)
        else:
            allow = in_window.unsqueeze(0)

        scores = scores.masked_fill(~allow.unsqueeze(1), -1e9)
        attn = scores.softmax(dim=-1)
        if self.drop_rate > 0.0 and self.training:
            attn = F.dropout(attn, p=self.drop_rate, training=True)

        if same_spk is not None:
            ctx = torch.matmul(attn * same_spk, v_same.float()) + torch.matmul(
                attn * (1.0 - same_spk), v_other.float()
            )
        else:
            ctx = torch.matmul(attn, 0.5 * (v_same.float() + v_other.float()))

        ctx = ctx.transpose(1, 2).reshape(b, t, h).to(raw.dtype)
        out = raw + self.out_proj(ctx)
        return out * mask_f if mask_f is not None else out


class Branch(nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        if h % 2 != 0:
            raise ValueError(f"Hidden dimension h must be even for BiGRU, got {h}")
        r = max(8, h // 2)
        self.proj = nn.Linear(d, h)
        self.in_norm = nn.LayerNorm(h)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, h))
        self.context = nn.GRU(h, h // 2, batch_first=True, bidirectional=True)
        self.seq_norm = nn.LayerNorm(h)
        self.gat = SpeakerMulGAT(h, window=12)
        self.ffn_norm = nn.LayerNorm(h)
        self.ffn_down = nn.Linear(h, 2 * r)
        self.ffn_up = nn.Linear(r, h)
        nn.init.normal_(self.ffn_up.weight, std=0.02)
        nn.init.zeros_(self.ffn_up.bias)

        self.adapter_norm = nn.LayerNorm(h)
        self.adapter = nn.Linear(h, h)
        self.head = nn.Linear(h, k)
        self.drop_rate = 0.0

    def set_dropout(self, p):
        self.drop_rate = float(p)
        self.gat.drop_rate = float(p) * 0.8

    def project_input(self, x, mask=None):
        pres = 1.0 - (-x.float().square().mean(-1, keepdim=True) * 1e4).exp()
        x_in = F.dropout(x, p=self.drop_rate, training=True) if (self.drop_rate > 0.0 and self.training) else x
        u_obs = self.in_norm(F.gelu(self.proj(x_in)))
        p_cast = pres.to(u_obs.dtype)
        u = p_cast * u_obs + (1.0 - p_cast) * self.mask_token.to(u_obs.dtype)
        if mask is not None:
            u = u * mask.unsqueeze(-1).to(u.dtype)
        return u

    def encode_projected(self, u, mask=None, speaker=None):
        t = u.size(1)
        if mask is not None:
            mask_f = mask.unsqueeze(-1).to(u.dtype)
            u = u * mask_f
            lengths = mask.long().sum(dim=1).clamp_min(1).cpu()
            packed = pack_padded_sequence(u, lengths, batch_first=True, enforce_sorted=False)
            gru_out, _ = self.context(packed)
            seq, _ = pad_packed_sequence(gru_out, batch_first=True, total_length=t)
            seq = seq * mask.unsqueeze(-1).to(seq.dtype)
        else:
            mask_f = None
            seq = self.context(u)[0]

        if self.drop_rate > 0.0 and self.training:
            seq = F.dropout(seq, p=self.drop_rate, training=True)
        h_seq = self.seq_norm(u + seq)
        if mask_f is not None:
            h_seq = h_seq * mask_f

        h_gat = self.gat(h_seq, mask=mask, speaker=speaker)
        r = self.ffn_norm(h_gat)
        val, gate = self.ffn_down(r).chunk(2, dim=-1)
        ffn_out = self.ffn_up(F.silu(gate) * val)
        if self.drop_rate > 0.0 and self.training:
            ffn_out = F.dropout(ffn_out, p=self.drop_rate, training=True)
        out = h_gat + ffn_out
        return out * mask_f if mask_f is not None else out

    def encode(self, x, mask=None, speaker=None):
        return self.encode_projected(self.project_input(x, mask=mask), mask=mask, speaker=speaker)

    def apply_adapter(self, raw, act, mask=None):
        z = raw + self.adapter(act)
        return z * mask.unsqueeze(-1).to(z.dtype) if mask is not None else z

    def forward(self, x, mask=None, speaker=None):
        raw = self.encode(x, mask=mask, speaker=speaker)
        act = F.gelu(self.adapter_norm(raw))
        z = self.apply_adapter(raw, act, mask=mask)
        return z, self.head(z)


class OrthogonalQualityBridge(nn.Module):
    """Quality-Shielded Orthogonal Cross-Branch Bridge."""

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

    def forward(self, z_list, q, mask=None):
        mask_f = mask.unsqueeze(-1).float() if mask is not None else None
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
            res = z_if + delta
            if mask_f is not None:
                res = res * mask_f
            out.append(res.to(z_i.dtype))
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
        # Pre-context cross-modal feature estimators (analogous to Mi-CGA Feature Estimation).
        self.imputers = nn.ModuleDict()
        for i in range(n_mod):
            for j in range(n_mod):
                if i == j:
                    continue
                net = nn.Sequential(nn.Linear(h, r, bias=False), nn.GELU(), nn.Linear(r, h, bias=False))
                nn.init.normal_(net[-1].weight, std=0.02)
                self.imputers[f"{j}_to_{i}"] = net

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
        self.drop_rate = 0.0

    def set_dropout(self, p):
        self.drop_rate = float(p)
        for br in self.branches:
            br.set_dropout(p)

    @torch.no_grad()
    def qualities(self, xs, mask=None, return_direct=False):
        mask_f = mask.unsqueeze(-1).float() if mask is not None else None
        pres = torch.cat(
            [1.0 - (-x.float().square().mean(-1, keepdim=True) * 1e4).exp() for x in xs], -1
        )
        if mask_f is not None:
            pres = pres * mask_f

        if not self.use_quality:
            base_q = pres if self.fallback else xs[0].new_ones((*xs[0].shape[:-1], len(xs)))
            if mask_f is not None and self.fallback:
                base_q = base_q * mask_f
            return (base_q, pres) if return_direct else base_q

        raw_q = torch.cat([net(x).float().sigmoid() for net, x in zip(self.quality, xs)], -1)
        if mask_f is not None:
            raw_q = raw_q * mask_f
        q_direct = raw_q * pres

        # Rescue isolated empty turns (e.g. 12.5% of 'hard' turns) using neighbor-graph context,
        # while keeping exact zero quality when the entire conversation is blank ('all').
        turn_has_any = pres.sum(dim=-1, keepdim=True) > 1e-3
        conv_obs = pres.sum(dim=1, keepdim=True)
        conv_has_any = conv_obs.sum(dim=-1, keepdim=True) > 1e-3
        conv_mean_q = (raw_q * pres).sum(dim=1, keepdim=True) / conv_obs.clamp_min(1.0)
        valid_turn = mask.unsqueeze(-1) if mask is not None else torch.ones_like(turn_has_any)
        rescue_turn = (~turn_has_any) & conv_has_any & valid_turn
        q_eff = torch.where(rescue_turn, 0.4 * conv_mean_q, q_direct)
        if mask_f is not None:
            q_eff = q_eff * mask_f
        return (q_eff, q_direct) if return_direct else q_eff

    def impute_inputs(self, u_init, q_direct, mask=None):
        mask_f = mask.unsqueeze(-1).float() if mask is not None else None
        qf = q_direct.float()
        out = []
        for i, u_i in enumerate(u_init):
            u_if = u_i.float()
            q_i = qf[..., i : i + 1]
            num = torch.zeros_like(u_if)
            den = torch.full_like(q_i, 0.1)
            for j, u_j in enumerate(u_init):
                if i == j:
                    continue
                q_j = qf[..., j : j + 1]
                num = num + q_j * self.imputers[f"{j}_to_{i}"](u_j).float()
                den = den + q_j
            imputed = u_if + (1.0 - q_i) * (num / den)
            if mask_f is not None:
                imputed = imputed * mask_f
            out.append(imputed.to(u_i.dtype))
        return out

    def combine_with_features(self, z, q, mask=None):
        zb = self.bridge(z, q, mask=mask)
        zn = [norm(v) for norm, v in zip(self.fuse_norms, zb)]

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
        p = w0 * self.prior + (1.0 - w0) * joint_probs
        return p, zb

    def combine(self, z, q, mask=None):
        return self.combine_with_features(z, q, mask=mask)[0]

    def forward_features(self, xs, mask=None, speaker=None):
        q, q_direct = self.qualities(xs, mask=mask, return_direct=True)
        u_init = [br.project_input(x, mask=mask) for br, x in zip(self.branches, xs)]
        u_imp = self.impute_inputs(u_init, q_direct, mask=mask)
        z_list, u_list = [], []
        for br, u_i in zip(self.branches, u_imp):
            raw = br.encode_projected(u_i, mask=mask, speaker=speaker)
            act = F.gelu(br.adapter_norm(raw))
            z_i = br.apply_adapter(raw, act, mask=mask)
            z_list.append(z_i)
            u_list.append(br.head(z_i))
        p, zb = self.combine_with_features(tuple(z_list), q, mask=mask)
        return p, tuple(u_list), q, zb

    def forward(self, xs, mask=None, speaker=None):
        p, u, q, _ = self.forward_features(xs, mask=mask, speaker=speaker)
        return p, u, q


def ce_map(logits, y):
    # Padded rows have zero loss. No GPU nonzero()/boolean gather per training step.
    return F.cross_entropy(
        logits.float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none"
    ).view_as(y)


def nll_map(p, y):
    logp = p.float().clamp_min(1e-8).log()
    return F.nll_loss(logp.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none").view_as(y)


def objective(model, x, y, mask, c, adaptive=True, scale=None, speaker=None):
    # Stack clean and corrupted inputs for one batched BiGRU + SpeakerMulGAT pass.
    x_cat = [torch.cat((a, b), 0) for a, b in zip(x, c)]
    m_cat = torch.cat((mask, mask), 0)
    s_cat = torch.cat((speaker, speaker), 0) if speaker is not None else None
    p, u, q, zb = model.forward_features(x_cat, mask=m_cat, speaker=s_cat)

    yy = torch.cat((y, y), 0).masked_fill(~m_cat, -100)
    if adaptive:
        mean_g = model.gain.mean().clamp_min(1e-6)
        coeff = 0.2 + 0.5 * model.gain / (model.gain + mean_g)
    else:
        coeff = torch.full_like(model.gain, 0.2)

    nll_clean, nll_bad = nll_map(p, yy).chunk(2, 0)
    joint_loss = 0.65 * nll_clean.sum() + 0.35 * nll_bad.sum()

    aux = torch.stack([ce_map(logits, yy) for logits in u], -1)
    clean_aux, damaged_aux = aux.chunk(2, 0)
    q_bad = q.chunk(2, 0)[1]
    aux_loss = (coeff * clean_aux + 0.2 * q_bad * damaged_aux).sum() / len(u)

    # Latent reconstruction loss (L_rct) supervising incomplete-modality feature recovery.
    bad_has_signal = ((q_bad.sum(dim=-1) > 1e-4) & mask).float()
    rct_terms = []
    for zb_i in zb:
        zc_i, zd_i = zb_i.float().chunk(2, 0)
        cos_loss = 1.0 - F.cosine_similarity(zd_i, zc_i.detach(), dim=-1, eps=1e-6)
        l1_loss = F.smooth_l1_loss(zd_i, zc_i.detach(), reduction="none").mean(dim=-1)
        rct_terms.append((cos_loss + 0.5 * l1_loss) * bad_has_signal)
    rct_loss = torch.stack(rct_terms, dim=-1).mean(dim=-1).sum()

    total = joint_loss + aux_loss + 0.35 * rct_loss
    return total * (scale if scale is not None else mask.sum().clamp_min(1).reciprocal())


class TrainingObjective(nn.Module):
    """One forward/backward for DDP. The wrapper is never serialized."""

    def __init__(self, model, adaptive):
        super().__init__()
        self.model = model
        self.adaptive = adaptive

    def forward(self, x, y, mask, c, scale, speaker=None):
        return objective(self.model, x, y, mask, c, self.adaptive, scale, speaker=speaker)


def controller(model, a, b, spk_a=None, spk_b=None):
    """FP32 counterfactual virtual step on adapters reusing frozen BiGRU + SpeakerMulGAT encodings."""
    was_training = model.training
    model.eval()
    x, y, m = a
    xb, yb, mb = b
    try:
        with torch.no_grad():
            q_b, qd_b = model.qualities(xb, mask=mb, return_direct=True)
            u_imp_b = model.impute_inputs(
                [br.project_input(v, mask=mb) for br, v in zip(model.branches, xb)], qd_b, mask=mb
            )
            raw_b = [
                br.encode_projected(u, mask=mb, speaker=spk_b)
                for br, u in zip(model.branches, u_imp_b)
            ]
            act_b = [F.gelu(br.adapter_norm(r)) for br, r in zip(model.branches, raw_b)]
            z_b = [
                br.apply_adapter(r, act, mask=mb)
                for br, r, act in zip(model.branches, raw_b, act_b)
            ]

            _, qd_a = model.qualities(x, mask=m, return_direct=True)
            u_imp_a = model.impute_inputs(
                [br.project_input(v, mask=m) for br, v in zip(model.branches, x)], qd_a, mask=m
            )

            def score(z, q_override=None):
                q_use = q_b if q_override is None else q_override
                return nll_map(model.combine(z, q_use, mask=mb), yb).sum() / mb.sum()

            base = score(z_b)
        gains = []
        for i, br in enumerate(model.branches):
            with torch.no_grad():
                raw_a = br.encode_projected(u_imp_a[i], mask=m, speaker=spk_a)
                act_a = F.gelu(br.adapter_norm(raw_a))
            with torch.enable_grad():
                logits = br.head(br.apply_adapter(raw_a, act_a, mask=m))
                loss = ce_map(logits, y).sum() / m.sum()
                w, bias = br.adapter.weight, br.adapter.bias
                gw, gb = torch.autograd.grad(loss, (w, bias))
            with torch.no_grad():
                norm = (gw.square().sum() + gb.square().sum()).sqrt()
                new_w = w - 0.02 * gw / (norm + 1e-8)
                new_b = bias - 0.02 * gb / (norm + 1e-8)
                z = list(z_b)
                zi = raw_b[i] + F.linear(act_b[i], new_w, new_b)
                z[i] = zi * mb.unsqueeze(-1).to(zi.dtype)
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
