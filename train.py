"""HLC-MERC. Single process or torchrun --standalone --nproc_per_node=2."""

import argparse
import copy
import csv
import inspect
import json
import math
import os
import random
import tempfile
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from hlc_model import (
    Branch,
    Model,
    OnDevice,
    TrainingObjective,
    batch,
    ce_map,
    compact_grus,
    controller,
    corrupt,
    nll_map,
    objective,
)
from micga_data import load, load_cache, prepare_cache

__all__ = [
    "Model",
    "batch",
    "controller",
    "corrupt",
    "evaluate",
    "objective",
    "shard",
    "synthetic",
    "torch",
    "train",
]

VARIANTS = ("full", "baseline", "quality", "learnability", "no-fallback")
TEST_KINDS = ("clean", "soft", "hard", "all")


def groups(ids, size, rng):
    ids = list(ids)
    rng.shuffle(ids)
    return [ids[i : i + size] for i in range(0, len(ids), size)]


def optimizer(params, device, main=False):
    cls = torch.optim.AdamW if main else torch.optim.Adam
    kwargs = {"fused": True} if device.type == "cuda" else {}
    return cls(params, lr=0.003, **kwargs)


def scaler_for(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled, init_scale=1024.0)
    return torch.cuda.amp.GradScaler(enabled=enabled, init_scale=1024.0)


def fit_reference(model, tr, schedule, amp):
    # Fresh storage for each GRU. Copy weights in place instead of copying
    # cuDNN's private flattened weight pointers with deepcopy.
    with torch.random.fork_rng(devices=[]):
        ref = nn.ModuleList([Branch(d, model.hidden, model.classes) for d in model.dims])
    ref.to(tr.device)
    ref.load_state_dict(model.branches.state_dict())
    compact_grus(ref)
    opt = optimizer(ref.parameters(), tr.device)
    scaler = scaler_for(amp)
    for ids in schedule:
        x, y, _ = tr.get(ids)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=tr.device.type, dtype=torch.float16, enabled=amp):
            loss = sum(ce_map(br(v)[1], y).sum() for br, v in zip(ref, x)) / tr.count(ids)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    return ref.eval()


@torch.no_grad()
def quality_targets(ref, tr, held_batches):
    # Targets are entirely within train and computed in FP32, once per fold.
    result = []
    for ids in held_batches:
        x, y, valid = tr.get(ids)
        versions = [x, corrupt(x, 0.3), corrupt(x, 1.0), corrupt(x, 0.5, "hard"), corrupt(x, 1.0, "all")]
        packed = [torch.cat(v, 0) for v in zip(*versions)]
        yy = y.repeat(len(versions), 1)
        errs = torch.stack([ce_map(br(t)[1], yy) for br, t in zip(ref, packed)], -1)
        errs = errs.view(len(versions), *y.shape, 3)
        targets = (-(errs - errs[:1]).clamp_min(0)).exp()
        # Gather only valid utterances here, outside the repeated quality loop.
        ix = valid.flatten().nonzero().flatten()
        for vs, target in zip(versions, targets):
            v_valid = [v.flatten(0, 1).index_select(0, ix) for v in vs]
            result.append((v_valid, target.flatten(0, 1).index_select(0, ix)))
    return result


def fit_quality(model, tr, seed, epochs, amp, rank, world):
    """Train independent OOF references concurrently, then fit a single quality head."""
    rng = random.Random(seed + 100)
    ids = list(range(len(tr)))
    rng.shuffle(ids)
    plans = []
    for f in range(3):
        held = set(ids[f::3])
        training = [i for i in range(len(tr)) if i not in held]
        schedule = [g for _ in range(epochs) for g in groups(training, 8, rng)]
        plans.append((schedule, groups(sorted(held), 8, rng)))

    # Each fold is trained exactly once. Only the small reference parameters
    # of nonzero ranks are exchanged. No optimizer state or feature transfer.
    refs = {}
    for f in range(rank, 3, world):
        refs[f] = fit_reference(model, tr, plans[f][0], amp)
        print(f"[rank {rank}] reference fold {f + 1}/3 trained", flush=True)
    if world > 1:
        for f in range(3):
            owner = f % world
            if owner == 0:
                continue
            if f not in refs:
                refs[f] = fit_reference(model, tr, [], False)
            with torch.no_grad():
                for p in refs[f].parameters():
                    dist.broadcast(p, src=owner)
            compact_grus(refs[f])

    if rank == 0:
        targets = []
        for f, (_, held) in enumerate(plans):
            targets.extend(quality_targets(refs.pop(f), tr, held))
        opt = optimizer(model.quality.parameters(), tr.device)
        for _ in range(epochs):
            rng.shuffle(targets)
            for xs, target in targets:
                opt.zero_grad(set_to_none=True)
                q = torch.cat([net(v).sigmoid() for net, v in zip(model.quality, xs)], -1)
                loss = F.mse_loss(q, target)
                loss.backward()
                opt.step()
        if not all(torch.isfinite(p).all().item() for p in model.quality.parameters()):
            raise FloatingPointError("Non-finite quality weights. Retry without --amp.")
    if world > 1:
        with torch.no_grad():
            for p in model.quality.parameters():
                dist.broadcast(p, src=0)
    model.quality.requires_grad_(False)


@torch.no_grad()
def evaluate(model, split, kind="clean", severity=0.5):
    """One unsharded evaluation. Confusion counts use true rows and predicted columns."""
    model.eval()
    k = len(model.prior)
    pairs, losses = [], []
    for ids in groups(range(len(split)), 8, random.Random(0)):
        x, y, _ = split.get(ids)
        p = model(corrupt(x, severity, kind))[0]
        pairs.append(torch.stack((y.flatten(), p.argmax(-1).flatten()), 1))
        losses.append(nll_map(p, y).sum())
    pairs = torch.cat(pairs).cpu().numpy()
    y, pred = pairs[pairs[:, 0] != -100].T
    cm = np.bincount(k * y + pred, minlength=k * k).reshape(k, k)
    support = cm.sum(1)
    f1 = 2.0 * cm.diagonal() / np.maximum(support + cm.sum(0), 1)
    nll = float(torch.stack(losses).sum().item() / len(y))
    if not math.isfinite(nll):
        raise FloatingPointError(f"Non-finite NLL during {kind} evaluation.")
    return {
        "acc": float(cm.trace() / len(y)),
        "wf1": float(np.average(f1, weights=support)),
        "macro_f1": float(f1.mean()),
        "nll": nll,
    }


def synthetic():
    rng = np.random.default_rng(5)
    centers = [rng.normal(size=(4, d)) for d in (12, 8, 10)]

    def make(n):
        rows = []
        for _ in range(n):
            y = rng.integers(0, 4, size=int(rng.integers(3, 8)))
            x = [(c[y] + rng.normal(size=(len(y), c.shape[1])) * 0.4).tolist() for c in centers]
            rows.append({"y": y.tolist(), "x": x})
        return rows

    return {"train": make(30), "val": make(8), "test": make(8), "num_classes": 4}


def get_data(args, rank, world):
    if args.smoke:
        return synthetic()
    if args.data:
        return json.loads(Path(args.data).read_text(encoding="utf-8"))
    if args.packed:
        data = load_cache(args.packed)
        if args.num_classes != data["num_classes"]:
            raise ValueError("Class count mismatch between --packed and --num-classes.")
        return data
    if world == 1:
        return load(
            args.micga_root, args.num_classes, workers=args.workers, feature_root=args.feature_root
        )
    # Single-node launcher. Only rank 0 reads the many original feature files.
    cache = Path(tempfile.gettempdir()) / "hlc_merc_cache"
    if rank != 0:
        dist.barrier()
    path = prepare_cache(
        args.micga_root,
        args.num_classes,
        args.workers,
        args.feature_root,
        cache,
        refresh=args.refresh and rank == 0,
    )
    if rank == 0:
        dist.barrier()
    return load_cache(path)


def shard(ids, lengths, rank, world):
    # DDP averages rank gradients. Weight the local *sum* by world / global
    # valid utterances, including when a final microbatch contains just one item.
    local = ids[rank::world]
    return (local or ids[:1]), (world / sum(lengths[i] for i in ids) if local else 0.0)


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def train(args, rank, world, device):
    t0 = perf_counter()
    out = Path(args.out)
    if rank == 0:
        out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1 if world > 1 else 2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    amp = bool(args.amp and device.type == "cuda")
    data = get_data(args, rank, world)
    k = data["num_classes"]
    rows = data["train"]
    if len(rows) < 6 or not data["val"] or not data["test"]:
        raise ValueError("Need 6+ train conversations and nonempty val/test splits.")
    dims = [len(v[0]) for v in rows[0]["x"]]
    prior = torch.bincount(torch.tensor([y for r in rows for y in r["y"]]), minlength=k).float() + 1
    tr = OnDevice(rows, device)
    split_info = {s: [len(data[s]), sum(len(r["y"]) for r in data[s])] for s in ("train", "val", "test")}
    if rank == 0:
        va = OnDevice(data["val"], device)
        te = OnDevice(data["test"], device)
    del rows, data
    model = Model(dims, 32 if args.smoke else 128, k, prior / prior.sum()).to(device)
    compact_grus(model)
    adaptive = args.variant in ("full", "learnability", "no-fallback")
    model.use_quality = args.variant not in ("baseline", "learnability")
    model.fallback = args.variant not in ("baseline", "learnability", "no-fallback")
    if rank == 0:
        print(
            f"world={world}  amp={amp}  variant={args.variant}  seed={args.seed}  "
            f"global_batch={args.batch_size}  dims={dims}  classes={k}",
            flush=True,
        )
        print("Conversations / utterances:", split_info, flush=True)
    sync_device(device)
    t_quality = perf_counter()
    if model.use_quality:
        fit_quality(model, tr, args.seed, args.quality_epochs, amp, rank, world)
    model.quality.requires_grad_(False)
    sync_device(device)
    quality_sec = perf_counter() - t_quality
    worker = TrainingObjective(model, adaptive)
    if world > 1:
        # The prior is constant and gain is explicitly synced after a controller step.
        key = (
            "forward_sync_buffers"
            if "forward_sync_buffers" in inspect.signature(DDP).parameters
            else "broadcast_buffers"
        )
        worker = DDP(
            worker,
            device_ids=[device.index] if device.type == "cuda" else None,
            gradient_as_bucket_view=True,
            **{key: False},
        )
    compact_grus(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = optimizer(params, device, main=True)
    scaler = scaler_for(amp)
    # Every rank uses the same Python batch plan and controller samples. Only the
    # per-utterance augmentation noise gets a distinct rank seed.
    noise = torch.Generator(device=device).manual_seed(args.seed + 200 + rank)
    step, best, best_epoch = 0, -1.0, -1
    history, updates = [], []
    warmup, interval = (0, 2) if args.smoke else (5, 100)
    if rank == 0:
        print(f"Quality stage: {quality_sec:.2f}s. Starting main training.", flush=True)
        if adaptive:
            steps = math.ceil(len(tr) / args.batch_size)
            first = math.ceil(warmup * steps / interval) * interval
            if first >= args.epochs * steps:
                print("Note: no gain update in this short run with the original schedule.", flush=True)
    for ep in range(args.epochs):
        worker.train()
        sync_device(device)
        start = perf_counter()
        loss_sum = torch.zeros((), device=device)
        for ids in groups(range(len(tr)), args.batch_size, rng):
            opt.zero_grad(set_to_none=True)
            if adaptive and ep >= warmup and step % interval == 0:
                sample = rng.sample(range(len(tr)), 6)
                if rank == 0:
                    controller(model, tr.get(sample[:3]), tr.get(sample[3:]))
                    updates.append({"epoch": ep, "step": step, "gain": model.gain.tolist()})
                if world > 1:
                    dist.broadcast(model.gain, src=0)
            local, scale = shard(ids, tr.lengths, rank, world)
            x, y, m = tr.get(local)
            c = corrupt(
                x,
                rng.choice([0.3, 0.5, 1.0]),
                rng.choice(["soft", "hard", "asymmetric", "asymmetric", "all"]),
                noise,
            )
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = worker(x, y, m, c, scale)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach() * (tr.count(ids) / world)
            step += 1

        if world > 1:
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        total_loss = float(loss_sum.item())
        if not math.isfinite(total_loss):
            raise FloatingPointError(f"Non-finite loss at epoch {ep}. Retry without --amp.")
        training_sec = perf_counter() - start
        if rank == 0:
            val = evaluate(model, va)
            if val["wf1"] > best:
                best, best_epoch = val["wf1"], ep
                state = copy.deepcopy(model.state_dict())
            sync_device(device)
            sec = perf_counter() - start
            g = model.gain.tolist()
            n = split_info["train"][1]
            row = dict(
                epoch=ep,
                step=step,
                train_loss=total_loss / n,
                **{"val_" + key: value for key, value in val.items()},
                gain_text=g[0],
                gain_audio=g[1],
                gain_video=g[2],
                train_sec=training_sec,
                epoch_sec=sec,
                utterances_per_sec=n / training_sec,
            )
            history.append(row)
            with open(str(out) + ".history.csv", "w", newline="", encoding="utf-8") as h:
                writer = csv.DictWriter(h, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            print(
                f"epoch {ep:02d} | loss={total_loss / n:.5f} | val_wF1={val['wf1']:.5f} | "
                f"gain={[f'{v:.3g}' for v in g]} | {sec:.2f}s | {n / training_sec:.0f} utt/s",
                flush=True,
            )
        # No other ranks read or evaluate validation/test. Keep epoch clocks aligned.
        if world > 1:
            dist.barrier()

    peaks = []
    if device.type == "cuda":
        peak = torch.tensor([torch.cuda.max_memory_allocated(device) / 2**20], device=device)
        peaks_by_rank = [torch.empty_like(peak) for _ in range(world)]
        if world > 1:
            dist.all_gather(peaks_by_rank, peak)
        else:
            peaks_by_rank = [peak]
        peaks = torch.cat(peaks_by_rank).tolist()
        if rank == 0:
            print("Peak training memory, MiB per GPU:", [round(v) for v in peaks], flush=True)
    if rank == 0:
        model.load_state_dict(state)
        compact_grus(model)
        results = {}
        for kind in TEST_KINDS:
            torch.manual_seed(2027)
            results[kind] = evaluate(model, te, kind)
        torch.save({k: v.cpu() for k, v in state.items()}, str(out) + ".pt")
        meta = {
            "args": vars(args),
            "device": (torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
            "world_size": world,
            "amp": amp,
            "torch_version": str(torch.__version__),
            "dims": dims,
            "num_classes": k,
            "hidden": model.hidden,
            "split_counts": split_info,
            "split_seed": 42 if not (args.smoke or args.data) else None,
            "test_noise_seed": 2027,
            "best_epoch": best_epoch,
            "best_val_wf1": best,
            "controller_updates": updates,
            "quality_sec": quality_sec,
            "train_sec": sum(r["train_sec"] for r in history),
            "epoch_sec_sum": sum(r["epoch_sec"] for r in history),
            "total_sec": perf_counter() - t0,
            "peak_train_mib_per_gpu": peaks,
        }
        save_json(str(out) + ".run.json", meta)
        save_json(out, results)
        print(
            f"Best epoch={best_epoch} | val_wF1={best:.6f} | total={meta['total_sec']:.2f}s", flush=True
        )
        print(json.dumps(results, indent=2), flush=True)
    if world > 1:
        dist.barrier()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--micga-root", help="Path to IEMOCAP or auto for /kaggle/input")
    group.add_argument("--packed", help="NPZ made by micga_data.prepare_cache")
    group.add_argument("--smoke", action="store_true", help="Synthetic test only")
    group.add_argument("--data", help="Original JSON input format")
    parser.add_argument("--feature-root")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--num-classes", type=int, choices=[4, 6], default=6)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--quality-epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--batch-size", type=int, default=8, help="Global conversations per step")
    parser.add_argument("--amp", action="store_true", help="FP16 autocast and gradient scaling on CUDA")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch-size must be positive, workers nonnegative")
    if args.quality_epochs < 1 and args.variant not in ("baseline", "learnability"):
        parser.error("This variant needs at least 1 quality epoch")
    return args


@record
def main():
    args = arguments()
    world, rank, local = [
        int(os.environ.get(name, default))
        for name, default in [("WORLD_SIZE", 1), ("RANK", 0), ("LOCAL_RANK", 0)]
    ]
    if world not in (1, 2) or world > args.batch_size:
        raise ValueError("Use 1 or 2 processes and a global batch >= the process count.")
    cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if cuda:
        if torch.cuda.device_count() < world:
            raise RuntimeError(f"Need {world} visible CUDA devices. Select GPU T4 x2 in Kaggle.")
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        print(f"[rank {rank}/{world}] {device} {torch.cuda.get_device_name(local)}", flush=True)
    else:
        device = torch.device("cpu")
        print(f"[rank {rank}/{world}] CPU", flush=True)
    if world > 1:
        kwargs = {}
        if cuda and "device_id" in inspect.signature(dist.init_process_group).parameters:
            kwargs["device_id"] = device
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=30), **kwargs)
    try:
        train(args, rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
