"""Verification suite for QS-PCFH post-backbone architecture across all 3 branches."""

import torch
from torch import nn

from hlc_model import Model, OnDevice, batch, controller, corrupt, objective
from train import synthetic


def main():
    torch.manual_seed(123)
    torch.set_num_threads(1)
    data = synthetic()
    rows = data["train"]
    tr = OnDevice(rows, "cpu")
    a = batch(rows[:4], "cpu")
    b = batch(rows[4:8], "cpu")
    x, y, m = a

    model = Model([12, 8, 10], 16, 4, torch.tensor([0.1, 0.2, 0.3, 0.4]))
    model.quality.requires_grad_(False)

    # 1. Verify Option 1 constraint: Branch.encode stays pure proj + 1-layer GRU.
    for br in model.branches:
        assert isinstance(br.proj, nn.Linear)
        assert isinstance(br.context, nn.GRU) and br.context.num_layers == 1 and not br.context.bidirectional

    # 2. Verify exact all-zero fallback to prior (solves 'all' blackout collapse).
    x_zero = corrupt(x, 1.0, "all")
    p_zero, _, q_zero = model(x_zero)
    assert torch.all(q_zero == 0.0), "Zero input must yield exact zero effective quality"
    assert (p_zero - model.prior).abs().max().item() < 1e-6, "All-zero input must fall back to prior"

    # 3. Verify orthogonality of cross-branch messages & zero noise contagion when peer q_j == 0.
    with torch.no_grad():
        z_uni = [br(v)[0] for br, v in zip(model.branches, x)]
        m_sample = torch.randn_like(z_uni[0])
        m_ortho = model.bridge.project_orthogonal(m_sample, z_uni[0])
        dot = (m_ortho * z_uni[0]).sum(dim=-1).abs().max().item()
        assert dot < 1e-4, f"Expected orthogonal message, max inner product={dot}"

        # Corrupt branch 1 & 2 to zero, corrupt them with giant noise when q=0 -> branch 0 bridge output unchanged
        q_only0 = torch.zeros((*x[0].shape[:-1], 3))
        q_only0[..., 0] = 0.9
        zb_clean = model.bridge(z_uni, q_only0)[0]
        z_poisoned = [z_uni[0], z_uni[1] + 1000.0, z_uni[2] - 1000.0]
        zb_poisoned = model.bridge(z_poisoned, q_only0)[0]
        torch.testing.assert_close(zb_clean, zb_poisoned, rtol=1e-6, atol=1e-6)

    # 4. Verify Homeostatic STE: forward matches eval probabilities, backward protects weak branches.
    with torch.no_grad():
        for i, r_net in enumerate(model.rel):
            r_net.weight.zero_()
            r_net.bias.fill_(3.0 if i == 0 else -3.0)  # Force strong dominance of branch 0
    model.train()
    p_train = model(x)[0]
    model.eval()
    p_eval = model(x)[0]
    torch.testing.assert_close(p_train, p_eval, rtol=1e-6, atol=1e-6)

    model.train()
    z_leaf = [br(v)[0].detach().requires_grad_(True) for br, v in zip(model.branches, x)]
    q_clean = torch.full((*x[0].shape[:-1], 3), 0.9)
    p_hom = model.combine(z_leaf, q_clean)
    loss_hom = -p_hom[..., 0].log().mean()
    grads_hom = torch.autograd.grad(loss_hom, z_leaf)
    assert all(g.norm().item() > 1e-4 for g in grads_hom), "Weak branches starved of fusion gradient"

    # 5. Verify asymmetric corruption keeps at least 1 modality alive per utterance.
    gen = torch.Generator().manual_seed(7)
    x_asym = corrupt([torch.ones(4, 6, 8) for _ in range(3)], severity=0.9, kind="asymmetric", generator=gen)
    alive = sum((v.abs().sum(-1) > 0).long() for v in x_asym)
    assert torch.all(alive >= 1), "Asymmetric corruption must keep >=1 modality alive"

    # 6. Verify causal invariance under variable right-padding lengths.
    x_pad = [torch.cat((v, torch.randn(v.size(0), 3, v.size(2))), dim=1) for v in x]
    model.eval()
    p_short = model(x)[0]
    p_long = model(x_pad)[0][:, : p_short.size(1)]
    torch.testing.assert_close(p_short, p_long, rtol=1e-6, atol=1e-6)

    # 7. Verify controller isolation & finite gradients across all trainable parameters.
    model.train()
    snap = {k: v.clone() for k, v in model.state_dict().items() if k != "gain"}
    controller(model, a, b)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in snap.items())
    assert (model.gain >= 0).all()

    loss = objective(model, x, y, m, corrupt(x, 0.5, "asymmetric", gen))
    loss.backward()
    for name, param in model.named_parameters():
        if name.startswith("quality."):
            assert param.grad is None
        else:
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name}"

    _ = tr.get([0, 1])
    print(
        "PASS: Option-1 backbone preservation, zero-signal prior fallback, orthogonal quality-shielded bridge, "
        "homeostatic STE gradient floor, asymmetric corruption, causal slice invariance, full parameter gradients"
    )


if __name__ == "__main__":
    main()
