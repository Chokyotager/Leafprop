"""CIFAR-10 wall-clock and test-accuracy benchmark: Exact AdamW vs. Leafprop (torch.compile).

Trains a 33.7M-param CIFAR-10 MLP-Mixer (or ViT) in FP32 master weights + AMP BF16
with torch.compile, logging (step, time_s, test_acc, test_loss) traces (eval time
excluded) to runs/cifar10_trace.json.

Zero torchvision dependency: loads cached cifar10.pt or downloads official CIFAR-10.

Usage:
    python benchmarks/cifar10_bench.py --arch mixer --epochs 8 --bs 256 --cut 12
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leafprop import Leafprop


CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


def load_cifar10(data_dir: Path | None = None):
    data_dir = data_dir or (Path(__file__).resolve().parent.parent / "data")
    data_dir.mkdir(parents=True, exist_ok=True)
    pt_path = data_dir / "cifar10.pt"
    if pt_path.exists():
        d = torch.load(pt_path, map_location="cpu", weights_only=False)
        return d["train"], d["test"]

    tgz = data_dir / "cifar-10-python.tar.gz"
    if not tgz.exists():
        print(f"Downloading CIFAR-10 to {tgz} ...")
        urllib.request.urlretrieve(CIFAR_URL, tgz)

    xs, ys = [], []
    with tarfile.open(tgz, "r:gz") as tf:
        for i in range(1, 6):
            batch = pickle.load(tf.extractfile(f"cifar-10-batches-py/data_batch_{i}"), encoding="bytes")
            xs.append(batch[b"data"].reshape(-1, 3, 32, 32))
            ys.append(np.array(batch[b"labels"], dtype=np.int64))
        tbatch = pickle.load(tf.extractfile("cifar-10-batches-py/test_batch"), encoding="bytes")
        tx = torch.from_numpy(tbatch[b"data"].reshape(-1, 3, 32, 32))
        ty = torch.from_numpy(np.array(tbatch[b"labels"], dtype=np.int64))

    tr_x = torch.from_numpy(np.concatenate(xs, axis=0))
    tr_y = torch.from_numpy(np.concatenate(ys, axis=0))
    torch.save({"train": (tr_x, tr_y), "test": (tx, ty)}, pt_path)
    return (tr_x, tr_y), (tx, ty)


class MixerBlock(nn.Module):
    def __init__(self, tokens: int = 64, dim: int = 1024, ch_dim: int = 4096):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.tok1 = nn.Linear(tokens, tokens * 2, bias=False)
        self.tok2 = nn.Linear(tokens * 2, tokens, bias=False)
        self.n2 = nn.LayerNorm(dim)
        self.ch1 = nn.Linear(dim, ch_dim, bias=False)
        self.ch2 = nn.Linear(ch_dim, dim, bias=False)

    def forward(self, x):
        h = self.n1(x).transpose(1, 2)
        x = x + self.tok2(F.gelu(self.tok1(h))).transpose(1, 2)
        return x + self.ch2(F.gelu(self.ch1(self.n2(x))))


class CifarMixer(nn.Module):
    def __init__(self, dim: int = 1024, ch_dim: int = 4096, depth: int = 4):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.blocks = nn.Sequential(*[MixerBlock(64, dim, ch_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        h = self.patch(x).flatten(2).transpose(1, 2)
        return self.head(self.norm(self.blocks(h)).mean(dim=1))


class ViTBlock(nn.Module):
    def __init__(self, dim: int = 1024, heads: int = 8, mlp_dim: int = 4096):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.n2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_dim, bias=False)
        self.fc2 = nn.Linear(mlp_dim, dim, bias=False)
        self.heads = heads

    def forward(self, x):
        B, L, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(h)
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class CifarViT(nn.Module):
    def __init__(self, dim: int = 1024, mlp_dim: int = 4096, depth: int = 4):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.pos = nn.Parameter(torch.randn(1, 64, dim) * 0.02)
        self.blocks = nn.Sequential(*[ViTBlock(dim, 8, mlp_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        h = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.norm(self.blocks(h)).mean(dim=1))


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    oy = int(torch.randint(0, 9, (1,)).item())
    ox = int(torch.randint(0, 9, (1,)).item())
    return xp[:, :, oy : oy + 32, ox : ox + 32]


@torch.no_grad()
def evaluate(model: nn.Module, te_x: torch.Tensor, te_y: torch.Tensor, bs: int = 256) -> tuple[float, float]:
    model.eval()
    correct, total_loss, n = 0, 0.0, te_x.shape[0]
    for i in range(0, n, bs):
        xb = te_x[i : i + bs]
        yb = te_y[i : i + bs]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb).float()
        total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(-1) == yb).sum().item()
    model.train()
    return total_loss / n, 100.0 * correct / n


def run_one(
    label: str,
    init_model: nn.Module,
    tr_x: torch.Tensor,
    tr_y: torch.Tensor,
    te_x: torch.Tensor,
    te_y: torch.Tensor,
    *,
    cut: float,
    deflate_rank: int,
    use_compile: bool,
    epochs: int,
    bs: int,
    lr: float,
    seed: int,
):
    steps_per_epoch = tr_x.shape[0] // bs
    total_steps = epochs * steps_per_epoch

    torch._dynamo.reset()
    torch.manual_seed(seed)
    model = copy.deepcopy(init_model).cuda()
    base = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, fused=True)
    opt = Leafprop(model, base, cut=cut, deflate_rank=deflate_rank, defer=False, min_dim=256) if cut > 1.0 else base
    run_model = torch.compile(model) if use_compile else model

    # Compile & warmup on augmented inputs (7 steps so warmup and steady-state graphs pre-compile)
    init_qs = {m: m.q_buf.clone() for m in model.modules() if hasattr(m, "q_buf") and m.q_buf is not None}
    model.train()
    for _ in range(7):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(run_model(augment_batch(tr_x[:bs])).float(), tr_y[:bs])
        loss.backward()
        opt.step()

    # Reset cleanly (weights + cold Q) while reusing compiled graphs
    torch.manual_seed(seed)
    model.load_state_dict(init_model.state_dict())
    for m, q0 in init_qs.items():
        m.q_buf.copy_(q0)
    base = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, fused=True)
    opt = Leafprop(model, base, cut=cut, deflate_rank=deflate_rank, defer=False, min_dim=256) if cut > 1.0 else base
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.1)

    l0, a0 = evaluate(model, te_x, te_y)
    trace = [{"step": 0, "time_s": 0.0, "test_acc": round(a0, 2), "test_loss": round(l0, 4)}]
    train_time = 0.0
    steps_done = 0
    eval_every = max(1, steps_per_epoch // 2)
    model.train()

    for _ in range(epochs):
        perm = torch.randperm(tr_x.shape[0], device=tr_x.device)
        for s in range(steps_per_epoch):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            idx = perm[s * bs : (s + 1) * bs]
            xb = augment_batch(tr_x[idx])
            yb = tr_y[idx]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(run_model(xb).float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            torch.cuda.synchronize()
            train_time += time.perf_counter() - t0
            steps_done += 1

            if steps_done % eval_every == 0 or steps_done == total_steps:
                tl, ta = evaluate(model, te_x, te_y)
                trace.append({"step": steps_done, "time_s": round(train_time, 3), "test_acc": round(ta, 2), "test_loss": round(tl, 4)})

    ms_per_step = (train_time / steps_done) * 1000.0
    fin = trace[-1]
    ex_info = f" | auto_excluded={opt.auto_excluded}" if getattr(opt, "auto_excluded", None) else ""
    print(
        f"  {label:24s} | steps={steps_done:4d} | time={train_time:5.2f}s ({ms_per_step:5.2f} ms/step) "
        f"| test_acc={fin['test_acc']:5.2f}% | test_loss={fin['test_loss']:.4f}{ex_info}"
    )
    del model, run_model, opt, base
    torch.cuda.empty_cache()
    return {"label": label, "cut": cut, "time_s": train_time, "ms_per_step": ms_per_step, "trace": trace}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["mixer", "vit"], default="mixer")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--cut", type=float, default=24.0)
    p.add_argument("--deflate-rank", type=int, default=64)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--out", type=str, default="runs/cifar10_trace.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = p.parse_args()

    use_compile = not args.no_compile
    (tr_x, tr_y), (te_x, te_y) = load_cifar10()
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
    tr_x = ((tr_x.float() / 255.0 - mean) / std).cuda()
    te_x = ((te_x.float() / 255.0 - mean) / std).cuda()
    tr_y = tr_y.cuda()
    te_y = te_y.cuda()

    def _avg_runs(runs: list[dict]) -> dict:
        n = len(runs)
        n_pts = len(runs[0]["trace"])
        avg_trace = []
        for i in range(n_pts):
            accs = [r["trace"][i]["test_acc"] for r in runs]
            losses = [r["trace"][i]["test_loss"] for r in runs]
            pt = {
                "step": runs[0]["trace"][i]["step"],
                "time_s": round(sum(r["trace"][i]["time_s"] for r in runs) / n, 3),
                "test_acc": round(sum(accs) / n, 2),
                "test_loss": round(sum(losses) / n, 4),
            }
            if n > 1:
                pt["test_acc_min"] = round(min(accs), 2)
                pt["test_acc_max"] = round(max(accs), 2)
                pt["test_loss_min"] = round(min(losses), 4)
                pt["test_loss_max"] = round(max(losses), 4)
            avg_trace.append(pt)
        return {
            "label": runs[0]["label"],
            "cut": runs[0]["cut"],
            "time_s": sum(r["time_s"] for r in runs) / n,
            "ms_per_step": sum(r["ms_per_step"] for r in runs) / n,
            "trace": avg_trace,
        }

    ex_runs, lp_runs = [], []
    n_params = 0.0
    tag = "torch.compile" if use_compile else "eager"
    for seed in args.seeds:
        torch.manual_seed(seed)
        init_model = CifarMixer() if args.arch == "mixer" else CifarViT()
        n_params = sum(p.numel() for p in init_model.parameters()) / 1e6
        if seed == args.seeds[0]:
            print(f"\n=== CIFAR-10 ({args.arch.upper()}, {n_params:.1f}M params, AMP BF16, bs={args.bs}, {tag}, seeds={args.seeds}) ===")
        ex_runs.append(run_one(
            "Exact AdamW", init_model, tr_x, tr_y, te_x, te_y,
            cut=1.0, deflate_rank=0, use_compile=use_compile, epochs=args.epochs, bs=args.bs, lr=args.lr, seed=seed,
        ))
        lp_runs.append(run_one(
            f"Leafprop (r={args.deflate_rank}, cut={args.cut:g})", init_model, tr_x, tr_y, te_x, te_y,
            cut=args.cut, deflate_rank=args.deflate_rank, use_compile=use_compile, epochs=args.epochs, bs=args.bs, lr=args.lr, seed=seed,
        ))

    res_ex = _avg_runs(ex_runs)
    res_lp = _avg_runs(lp_runs)
    speedup = res_ex["time_s"] / res_lp["time_s"]
    print(f"  --> E2E wall-clock speedup ({len(args.seeds)}-seed): {speedup:.2f}x  (test_acc delta: {res_lp['trace'][-1]['test_acc'] - res_ex['trace'][-1]['test_acc']:+.2f}%)")

    root = Path(__file__).resolve().parent.parent
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "arch": args.arch,
            "params_m": round(n_params, 1),
            "bs": args.bs,
            "epochs": args.epochs,
            "compile": use_compile,
            "seeds": len(args.seeds),
            "speedup": round(speedup, 3),
        },
        "exact": res_ex,
        "leafprop": res_lp,
    }, indent=2))
    print(f"Saved trace to {out_path}")


if __name__ == "__main__":
    main()
