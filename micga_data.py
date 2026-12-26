"""IEMOCAP Mi-CGA loader. Only open pickle files from a trusted source."""

import hashlib
import itertools
import os
import pickle
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

MODALITIES = ("deberta-large-4-UTT", "wav2vec-large-c-UTT", "manet_UTT")


def _find(root, filename=None):
    """Search metadata directories only, pruning the large feature trees."""
    matches = []
    for folder, children, files in os.walk(root):
        matched = filename in files if filename else all(d in children for d in MODALITIES)
        if matched:
            matches.append(Path(folder))
        children[:] = [d for d in children if not d.startswith(".") and d not in MODALITIES]
    if len(matches) > 1:
        paths = "\n".join(str(p) for p in sorted(matches))
        name = "root" if filename else "feature_root"
        raise ValueError(f"Multiple matches. Set {name} to one of these paths:\n{paths}")
    return matches[0] if matches else None


def resolve_root(root="auto", k=6):
    """Return the directory containing the requested 4-way or 6-way pickle."""
    name = f"IEMOCAP_features_raw_{k}way.pkl"
    base = Path("/kaggle/input" if root is None or str(root) == "auto" else root)
    if base.is_file() and base.name == name:
        return base.parent
    if (base / name).is_file():
        return base
    found = _find(base, name)
    if found is None:
        raise FileNotFoundError(
            f"Cannot find {name} under {base}. Check the dataset path and class count."
        )
    return found


def resolve_features(root, feature_root=None):
    """Locate a complete trio of modality directories without mixing datasets."""
    base = Path(root if feature_root is None or str(feature_root) in ("", "auto") else feature_root)
    for candidate in (base / "features", base / "features" / "features", base):
        if all((candidate / d).is_dir() for d in MODALITIES):
            return candidate
    found = _find(base)
    if found is None:
        raise FileNotFoundError(
            f"Missing feature folders under {base}. Set feature_root to the directory "
            f"containing {', '.join(MODALITIES)}."
        )
    return found


def _pool_file(path):
    try:
        a = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    except (ValueError, EOFError, TypeError) as exc:
        raise ValueError(f"Invalid feature file {path}: {exc}") from exc
    if not a.size or not a.ndim:
        raise ValueError(f"Empty or scalar feature: {path}")
    return a.reshape(-1, a.shape[-1]).mean(axis=0)


def _feature(folder, uid):
    # Direct open avoids a separate stat for every utterance on Kaggle mounts.
    uid = str(uid)
    file = folder / (uid if uid.endswith(".npy") else uid + ".npy")
    try:
        v = _pool_file(file)
    except FileNotFoundError:
        files = sorted((folder / uid).glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"Missing {file} or {folder / uid}/*.npy") from None
        vectors = [_pool_file(p) for p in files]
        if len({a.size for a in vectors}) != 1:
            raise ValueError(f"Inconsistent feature dimensions under {folder / uid}")
        # As in HLC-MERC, files get equal weight regardless of frame count.
        v = np.mean(vectors, axis=0)
    if not np.isfinite(v).all():
        raise ValueError(f"Nonfinite feature: {folder / uid}")
    return v


def load(root="auto", k=6, split_seed=42, workers=4, feature_root=None):
    """Load each conversation once. Threading preserves the original split and order."""
    root = resolve_root(root, k)
    with (root / f"IEMOCAP_features_raw_{k}way.pkl").open("rb") as f:
        ids, labels, speakers, _, train, test = pickle.load(f, encoding="latin1")
    train, test = sorted(train), sorted(test)
    if set(train) & set(test):
        raise ValueError("Overlapping official splits")
    if len(set(train)) != len(train) or len(set(test)) != len(test):
        raise ValueError("Duplicate conversation in an official split")
    if len(train) < 8 or not test:
        raise ValueError("Need at least 8 training conversations and a nonempty test set")
    random.Random(split_seed).shuffle(train)
    n = max(2, round(0.15 * len(train)))
    val, train = train[:n], train[n:]
    features = resolve_features(root, feature_root)
    folders = [features / name for name in MODALITIES]

    def read_conversation(key):
        y = np.asarray(labels[key], dtype=np.int64)
        if y.ndim != 1 or len(y) != len(ids[key]) or not y.size or y.min() < 0 or y.max() >= k:
            raise ValueError(f"Invalid labels: {key}")
        mapping = {}
        local = [mapping.setdefault(str(s), len(mapping)) for s in speakers[key]]
        if len(local) != len(y):
            raise ValueError(f"Speaker length mismatch: {key}")
        xs = []
        for folder in folders:
            vectors = [_feature(folder, uid) for uid in ids[key]]
            if len({v.size for v in vectors}) != 1:
                raise ValueError(f"Inconsistent feature dimensions in {folder}, conversation {key}")
            xs.append(np.stack(vectors))
        return {"id": str(key), "y": y.tolist(), "speaker": local, "x": xs}

    keys = train + val + test
    if workers > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(keys))) as pool:
            rows = list(pool.map(read_conversation, keys))
    else:
        rows = list(map(read_conversation, keys))
    dims = [x.shape[-1] for x in rows[0]["x"]]
    for row in rows[1:]:
        actual = [x.shape[-1] for x in row["x"]]
        if actual != dims:
            raise ValueError(f"Feature dimensions for {row['id']}: expected {dims}, got {actual}")
    a, b = len(train), len(train) + len(val)
    return {"train": rows[:a], "val": rows[a:b], "test": rows[b:], "num_classes": k}


def prepare_cache(
    root="auto", k=6, workers=4, feature_root=None, cache_dir="/kaggle/temp/hlc", refresh=False
):
    """Pack pooled features once before torchrun. Use refresh=True after editing
    .npy files in place, which may leave directory timestamps unchanged.
    """
    root = resolve_root(root, k).resolve()
    meta = root / f"IEMOCAP_features_raw_{k}way.pkl"
    features = resolve_features(root, feature_root).resolve()
    stamps = [(d, (features / d).stat().st_mtime_ns) for d in MODALITIES]
    digest = hashlib.sha256(meta.read_bytes())
    digest.update(repr(("v1", 42, str(meta.resolve()), str(features), stamps)).encode())
    cache = Path(cache_dir) / f"iemocap_{k}way_{digest.hexdigest()[:24]}.npz"
    if cache.is_file() and not refresh:
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    data = load(root, k, split_seed=42, workers=workers, feature_root=feature_root)
    rows = data["train"] + data["val"] + data["test"]
    a = len(data["train"])
    # Flat numeric arrays and Unicode IDs avoid pickled objects and per-row ZIP entries.
    arrays = {
        "k": k,
        "cuts": [a, a + len(data["val"])],
        "ids": [r["id"] for r in rows],
        "offsets": np.cumsum([0] + [len(r["y"]) for r in rows]),
        "y": np.concatenate([r["y"] for r in rows]),
        "speaker": np.concatenate([r["speaker"] for r in rows]),
    }
    for i in range(len(MODALITIES)):
        arrays[f"x{i}"] = np.concatenate([r["x"][i] for r in rows])
    temp_path = None
    try:
        with NamedTemporaryFile(dir=cache.parent, suffix=".tmp", delete=False) as tmp:
            temp_path = Path(tmp.name)
            np.savez(tmp, allow_pickle=False, **arrays)
        os.replace(temp_path, cache)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return cache


def load_cache(path):
    """Read the local preflight cache, preserving conversation order and split."""
    with np.load(path, allow_pickle=False) as z:
        k, (a, b) = int(z["k"].item()), z["cuts"].tolist()
        ids, offsets = z["ids"].tolist(), z["offsets"].tolist()
        y, sp = z["y"], z["speaker"]
        xs = [z[f"x{i}"] for i in range(len(MODALITIES))]
    if (
        not 0 < a < b < len(ids)
        or len(offsets) != len(ids) + 1
        or offsets[0] != 0
        or any(j <= i for i, j in itertools.pairwise(offsets))
        or any(len(v) != offsets[-1] for v in [y, sp, *xs])
    ):
        raise ValueError(f"Invalid cache {path}. Rebuild with refresh=True.")
    rows = [
        {"id": key, "y": y[i:j].tolist(), "speaker": sp[i:j].tolist(), "x": [v[i:j] for v in xs]}
        for key, i, j in zip(ids, offsets, offsets[1:])
    ]
    return {"train": rows[:a], "val": rows[a:b], "test": rows[b:], "num_classes": k}
