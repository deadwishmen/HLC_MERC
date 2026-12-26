"""Compare one global objective with the average of two DDP rank contributions."""

import copy

import torch

from hlc_model import Model, OnDevice, corrupt, objective
from train import shard, synthetic

torch.manual_seed(22)
torch.set_num_threads(1)
rows = synthetic()["train"]
tr = OnDevice(rows, "cpu")
model = Model([12, 8, 10], 16, 4, torch.ones(4) / 4)
model.quality.requires_grad_(False)
model.gain.copy_(torch.tensor([0.002, 0.003, 0.005]))

for n in (8, 7, 2, 1):
    ids = list(range(n))
    x, y, m = tr.get(ids)
    damaged = corrupt(x)
    reference = copy.deepcopy(model)
    loss = objective(reference, x, y, m, damaged)
    loss.backward()
    distributed = copy.deepcopy(model)
    local_losses = []
    for rank in (0, 1):
        sub, scale = shard(ids, tr.lengths, rank, 2)
        xs, ys, mask = tr.get(sub)
        cs = [v[sub, : ys.size(1)] for v in damaged]
        local_losses.append(objective(distributed, xs, ys, mask, cs, scale=scale))
    mean = sum(local_losses) / 2
    mean.backward()
    torch.testing.assert_close(loss, mean, rtol=1e-6, atol=1e-6)
    for p, q in zip(reference.parameters(), distributed.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-6, atol=1e-6)

print("PASS: global loss and gradients for two ranks, uneven lengths and singleton tail")
