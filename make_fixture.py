"""Generate tiny synthetic Mi-CGA files for testing only. No real IEMOCAP data."""

import argparse
import pickle
from pathlib import Path

import numpy as np


def make_fixture(dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f"Please choose an empty test directory: {dest}")
    rng = np.random.default_rng(53)
    ids, labels, speakers, sentences = {}, {}, {}, {}
    for i in range(25):
        key = f"demo_{i:02d}"
        n = 6 + (3 * i) % 7
        ids[key] = [f"{key}_{j:03d}" for j in range(n)]
        labels[key] = [(i + j) % 6 for j in range(n)]
        speakers[key] = ["A" if j % 2 else "B" for j in range(n)]
        sentences[key] = ["synthetic"] * n

    for folder, dim in [("deberta-large-4-UTT", 24), ("wav2vec-large-c-UTT", 16), ("manet_UTT", 8)]:
        root = dest / "features" / "features" / folder
        root.mkdir(parents=True)
        centers = rng.normal(size=(6, dim))
        for key, utterances in ids.items():
            for j, uid in enumerate(utterances):
                frames = centers[labels[key][j]] + 0.4 * rng.normal(size=(3 + j % 3, dim))
                frames = frames.astype(np.float32)
                if uid == "demo_00_000" and folder == "manet_UTT":
                    # Uneven lengths exercise the mean of file means in the source loader.
                    (root / uid).mkdir()
                    np.save(root / uid / "part0.npy", frames[:1])
                    np.save(root / uid / "part1.npy", frames[1:])
                else:
                    np.save(root / f"{uid}.npy", frames)

    train, test = list(ids)[:20], list(ids)[20:]
    with (dest / "IEMOCAP_features_raw_6way.pkl").open("wb") as f:
        pickle.dump((ids, labels, speakers, sentences, train, test), f, protocol=4)
    print(f"Synthetic test fixture only: {dest.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path, help="Empty or new output directory")
    make_fixture(parser.parse_args().dest)
