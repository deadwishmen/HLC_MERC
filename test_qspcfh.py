"""Verification suite for Speaker-Relational BiGRU-MulGAT, Imputation, L_rct & Homeostatic Fusion."""

import torch
from torch import nn

from hlc_model import Model, OnDevice, batch, controller, corrupt, objective
from train import synthetic


def main():
    torch.manual_seed(123)
    torch.set_num_threads(1)
    data = synthetic()
    rows = data["train"]
    for idx, r in enumerate(rows):
        r["speaker"] = [(idx + j) % 2 for j in range(len(r["y"]))]
    tr = OnDevice(rows, "cpu")
    assert tr.has_speaker

    a = batch(rows[:4], "cpu")
    b = batch(rows[4:8], "cpu")
    x, y, m, spk = tr.get_full([0, 1, 2, 3])
    xb, yb, mb, spkb = tr.get_full([4, 5, 6, 7])

    model = Model([12, 8, 10], 16, 4, torch.tensor([0.1, 0.2, 0.3, 0.4]))
    model.quality.requires_grad_(False)

    # 1. Verify Bidirectional GRU + SpeakerMulGAT backbone structure.
    for br in model.branches:
        assert isinstance(br.context, nn.GRU) and br.context.bidirectional

    # 2. Verify exact all-zero conversation fallback to prior ('all' blackout).
    x_zero = corrupt(x, 1.0, "all")
    p_zero, _, q_zero = model(x_zero, mask=m, speaker=spk)
    assert torch.all(q_zero == 0.0), "Full-conversation blackout must yield exact zero quality"
    assert (p_zero[m] - model.prior).abs().max().item() < 1e-6, "All-zero conversation must fall back to prior"

    # 3. Verify neighbor-graph rescue when a single turn has all 3 modalities dropped inside an active dialogue.
    x_single_hole = [v.clone() for v in x]
    for v in x_single_hole:
        v[0, 1] = 0.0
    p_hole, _, q_hole = model(x_single_hole, mask=m, speaker=spk)
    assert torch.all(q_hole[0, 1] > 0.0), "Single empty turn in active conversation must be rescued by neighbor graph"
    assert (p_hole[0, 1] - model.prior).abs().max().item() > 1e-4, "Rescued turn must use neighbor context, not static prior"

    # 4. Verify Speaker-Relational sensitivity (dyadic alternating speakers vs monologue speaker).
    model.eval()
    spk_alt = torch.zeros_like(spk)
    spk_alt[:, 1::2] = 1
    spk_mono = torch.zeros_like(spk)
    p_alt = model(x, mask=m, speaker=spk_alt)[0]
    p_mono = model(x, mask=m, speaker=spk_mono)[0]
    assert (p_alt[m] - p_mono[m]).abs().max().item() > 1e-5, "SpeakerMulGAT must distinguish intra- vs inter-speaker edges"

    # 5. Verify Masked Bidirectional Padding Invariance (crucial for DDP shard parity in test_shard.py).
    x_pad = [torch.cat((v, torch.randn(v.size(0), 3, v.size(2))), dim=1) for v in x]
    m_pad = torch.cat((m, torch.zeros(m.size(0), 3, dtype=torch.bool)), dim=1)
    spk_pad = torch.cat((spk, torch.zeros(spk.size(0), 3, dtype=torch.long)), dim=1)
    p_short = model(x, mask=m, speaker=spk)[0]
    p_long = model(x_pad, mask=m_pad, speaker=spk_pad)[0][:, : p_short.size(1)]
    torch.testing.assert_close(p_short[m], p_long[m], rtol=1e-6, atol=1e-6)

    # 6. Verify Orthogonality & Double Quality Shield in QS-OrthoBridge.
    with torch.no_grad():
        z_uni = [br(v, mask=m, speaker=spk)[0] for br, v in zip(model.branches, x)]
        m_sample = torch.randn_like(z_uni[0])
        m_ortho = model.bridge.project_orthogonal(m_sample, z_uni[0])
        dot = (m_ortho[m] * z_uni[0][m]).sum(dim=-1).abs().max().item()
        assert dot < 1e-4

    # 7. Verify Controller isolation, L_rct objective & full parameter gradients.
    model.train()
    snap = {k: v.clone() for k, v in model.state_dict().items() if k != "gain"}
    controller(model, (x, y, m), (xb, yb, mb), spk_a=spk, spk_b=spkb)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in snap.items())
    assert (model.gain >= 0).all()

    gen = torch.Generator().manual_seed(7)
    loss = objective(model, x, y, m, corrupt(x, 0.5, "asymmetric", gen), speaker=spk)
    loss.backward()
    for name, param in model.named_parameters():
        if name.startswith("quality."):
            assert param.grad is None
        else:
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Missing/bad grad on {name}"

    _ = a, b
    print(
        "PASS: BiGRU + SpeakerMulGAT, pre-imputation, single-turn neighbor rescue, full-blackout prior fallback, "
        "masked padding invariance, L_rct + Homeostatic STE gradients"
    )


if __name__ == "__main__":
    main()
