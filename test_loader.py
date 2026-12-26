import pickle
import tempfile
from pathlib import Path

import numpy as np
import torch

from micga_data import load
from train import Model, batch, corrupt, objective

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    ids = {f"c{i}": [f"u{i}_{j}" for j in range(2 + i % 3)] for i in range(12)}
    labels = {k: [j % 4 for j in range(len(v))] for k, v in ids.items()}
    speakers = {k: ["M" if j % 2 else "F" for j in range(len(v))] for k, v in ids.items()}
    with (root / "IEMOCAP_features_raw_4way.pkl").open("wb") as f:
        pickle.dump((ids, labels, speakers, {}, list(ids)[:10], list(ids)[10:]), f)
    for folder, dim in [("deberta-large-4-UTT", 12), ("wav2vec-large-c-UTT", 8), ("manet_UTT", 10)]:
        p = root / "features" / folder
        p.mkdir(parents=True)
        for us in ids.values():
            for u in us:
                np.save(p / (u + ".npy"), np.ones((2, dim), dtype=np.float32))
    d = load(root, 4)
    sets = [{r["id"] for r in d[k]} for k in ("train", "val", "test")]
    assert not any(sets[i] & sets[j] for i in range(3) for j in range(i))
    assert len(set.union(*sets)) == 12
    x, y, m = batch(d["train"], "cpu")
    assert m.sum() == sum(len(r["y"]) for r in d["train"])
    model = Model([12, 8, 10], 16, 4, torch.ones(4) / 4)
    loss = objective(model, x, y, m, corrupt(x))
    loss.backward()
    assert torch.isfinite(loss)
    print("PASS: Mi-CGA pickle, feature directories, split isolation, padding, forward/backward")
