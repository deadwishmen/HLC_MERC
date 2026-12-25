"""Read the six-field Mi-CGA pickle and its original feature directories."""
import pickle
from pathlib import Path
import numpy as np
import random

def load(root, k=6, split_seed=42):
    root = Path(root)
    with (root / f'IEMOCAP_features_raw_{k}way.pkl').open('rb') as f:
        ids, labels, speakers, sentences, train, test = pickle.load(f, encoding='latin1')
    train, test = sorted(train), sorted(test)
    if set(train) & set(test):
        raise ValueError('Overlapping official splits')
    if len(train) < 8:
        raise ValueError('Need at least 8 training conversations')
    rng = random.Random(split_seed)
    rng.shuffle(train)
    n = max(2, round(0.15 * len(train)))
    val, train = train[:n], train[n:]

    dirs = ['deberta-large-4-UTT', 'wav2vec-large-c-UTT', 'manet_UTT']

    # Tự động tìm thư mục gốc thực sự chứa các thư mục feature (xử lý lỗi lồng features/features/)
    feat_root = None
    for candidate in [root / 'features', root / 'features' / 'features', root]:
        if (candidate / dirs[0]).is_dir():
            feat_root = candidate
            break
    if feat_root is None:
        found = list(root.rglob(dirs[0]))
        if found:
            feat_root = found[0].parent
        else:
            raise FileNotFoundError(f"Không tìm thấy thư mục '{dirs[0]}' bên trong {root}")

    def feature(folder, uid):
        p = feat_root / folder / str(uid)
        files = [p.with_suffix('.npy')] if p.with_suffix('.npy').is_file() else sorted(p.glob('*.npy'))
        if not files:
            raise FileNotFoundError(str(p))
        vectors = []
        for f in files:
            a = np.load(f, allow_pickle=False).astype(np.float32)
            if not a.size or a.ndim == 0:
                raise ValueError(f'Empty feature: {f}')
            vectors.append(a.reshape(-1, a.shape[-1]).mean(0))
        v = np.mean(vectors, axis=0)
        if not np.isfinite(v).all():
            raise ValueError(f'Nonfinite feature: {p}')
        return v

    def rows(keys):
        out = []
        for key in keys:
            y = np.asarray(labels[key], dtype=np.int64)
            if len(y) != len(ids[key]) or not len(y) or y.min() < 0 or y.max() >= k:
                raise ValueError(f'Invalid labels: {key}')
            sp = list(speakers[key])
            mapping = {}
            local = []
            for s in sp:
                s = str(s)
                mapping.setdefault(s, len(mapping))
                local.append(mapping[s])
            if len(local) != len(y):
                raise ValueError('Speaker length mismatch')
            out.append(dict(
                id=str(key),
                y=y.tolist(),
                speaker=local,
                x=[np.stack([feature(d, u) for u in ids[key]]) for d in dirs]
            ))
        return out

    return dict(train=rows(train), val=rows(val), test=rows(test), num_classes=k)
