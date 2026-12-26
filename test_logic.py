import torch

from train import Model, batch, controller, corrupt, objective, synthetic

torch.manual_seed(42)
torch.set_num_threads(2)
d = synthetic()
a = batch(d["train"][:3], "cpu")
b = batch(d["train"][3:6], "cpu")
x, y, m = a
model = Model([12, 8, 10], 16, 4, torch.ones(4) / 4)
model.quality.requires_grad_(False)
p = model(x)[0]
assert torch.allclose(p.sum(-1), torch.ones_like(p[..., 0]), atol=1e-6)
old = {k: v.clone() for k, v in model.state_dict().items() if k != "gain"}
controller(model, a, b)
assert all(torch.equal(v, model.state_dict()[k]) for k, v in old.items())
assert (model.gain >= 0).all()
loss = objective(model, x, y, m, corrupt(x, 1, "all"))
loss.backward()
assert all(p.grad is None for p in model.quality.parameters())
assert all(
    b.adapter.weight.grad is not None and torch.isfinite(b.adapter.weight.grad).all()
    for b in model.branches
)
with torch.no_grad():
    for q in model.quality:
        q[-1].weight.zero_()
        q[-1].bias.fill_(-30)
    p = model(x)[0]
    assert (p - model.prior).abs().max() < 1e-6
print(
    "PASS: probability normalization, virtual update isolation, nonnegative gains, detached quality, adapter gradients, prior limit"
)
