"""NanoGPT (GPT-2 124M) wall-clock and validation-loss benchmark: Exact AdamW vs. Leafprop.

Trains Karpathy's NanoGPT architecture (L=12, H=12, D=768, d_ff=3072, V=50304,
weight-tied embeddings, Flash SDPA, FP32 master weights + AMP BF16 + torch.compile).
Uses cached allenai/c4 tokens if available, or auto-downloads TinyShakespeare (~1.1 MB).
Saves (step, time_s, val_loss) traces to runs/nanogpt_trace.json (eval time excluded).

Usage:
    python benchmarks/nanogpt_bench.py --steps 600 --cut 8
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leafprop import Leafprop


SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_tokens(data_dir: Path, train_bin: str | None, val_bin: str | None, vocab: int = 50304):
    if train_bin and val_bin and Path(train_bin).exists() and Path(val_bin).exists():
        tr = np.memmap(train_bin, dtype=np.uint32, mode="r")[:16_000_000]
        va = np.memmap(val_bin, dtype=np.uint32, mode="r")[:500_000]
        tr_t = torch.from_numpy(np.minimum(tr, vocab - 1).astype(np.int64))
        va_t = torch.from_numpy(np.minimum(va, vocab - 1).astype(np.int64))
        return tr_t, va_t, vocab, "Custom BPE"

    data_dir.mkdir(parents=True, exist_ok=True)
    txt_path = data_dir / "tinyshakespeare.txt"
    if not txt_path.exists():
        print(f"Downloading TinyShakespeare to {txt_path} ...")
        urllib.request.urlretrieve(SHAKESPEARE_URL, txt_path)
    data = torch.tensor(list(txt_path.read_bytes()), dtype=torch.long)
    split = int(0.9 * len(data))
    return data[:split], data[split:], 256, "TinyShakespeare (byte)"


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int = 768, n_head: int = 12):
        super().__init__()
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.n_head = n_head

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = [t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, n_embd: int = 768):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, n_embd: int = 768, n_head: int = 12):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class NanoGPT(nn.Module):
    def __init__(self, vocab: int = 50304, block_size: int = 512, n_layer: int = 12, n_head: int = 12, n_embd: int = 768):
        super().__init__()
        self.wte = nn.Embedding(vocab, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.h = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab, bias=False)
        self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for blk in self.h:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def get_batch(tokens: torch.Tensor, step: int, bs: int, block_size: int):
    max_start = tokens.numel() - block_size - 1
    g = torch.Generator().manual_seed(1337 + step)
    starts = torch.randint(0, max_start, (bs,), generator=g)
    idx = starts[:, None] + torch.arange(block_size + 1)[None, :]
    chunk = tokens[idx].cuda(non_blocking=True)
    return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def eval_loss(model: nn.Module, val_tokens: torch.Tensor, bs: int, block_size: int, n_batches: int = 16) -> float:
    model.eval()
    losses = []
    for i in range(n_batches):
        x, y = get_batch(val_tokens, 900_000 + i, bs, block_size)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def run_one(
    label: str,
    init_model: nn.Module,
    tr_tok: torch.Tensor,
    va_tok: torch.Tensor,
    *,
    cut: float,
    deflate_rank: int,
    use_compile: bool,
    steps: int,
    eval_every: int,
    bs: int,
    accum: int,
    block_size: int,
    lr: float,
    seed: int,
):
    torch._dynamo.reset()
    torch.manual_seed(seed)
    model = copy.deepcopy(init_model).cuda()
    base = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    opt = Leafprop(model, base, cut=cut, deflate_rank=deflate_rank, defer=False, min_dim=256) if cut > 1.0 else base
    run_model = torch.compile(model) if use_compile else model

    # Warmup / compile (7 steps with identical accum & schedule so warmup, post-exclusion,
    # and steady-state mb0/mb1+ graphs match the timed run 100% and pre-compile outside the timer)
    init_qs = {m: m.q_buf.clone() for m in model.modules() if hasattr(m, "q_buf") and m.q_buf is not None}
    w_sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    model.train()
    w_mb = 0
    for _ in range(7):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            w_mb += 1
            x, y = get_batch(tr_tok, seed * 10000 + w_mb, bs, block_size)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(run_model(x).reshape(-1, model.lm_head.out_features), y.reshape(-1)) / float(accum)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        w_sched.step()

    # Reset cleanly (weights + cold Q) while reusing all compiled graphs
    torch.manual_seed(seed)
    model.load_state_dict(init_model.state_dict())
    for m, q0 in init_qs.items():
        m.q_buf.copy_(q0)
    base = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    opt = Leafprop(model, base, cut=cut, deflate_rank=deflate_rank, defer=False, min_dim=256) if cut > 1.0 else base
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)

    v0 = eval_loss(model, va_tok, bs, block_size)
    trace = [{"step": 0, "time_s": 0.0, "val_loss": v0}]
    train_time = 0.0
    mb_id = 0
    model.train()

    for step in range(1, steps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            mb_id += 1
            x, y = get_batch(tr_tok, seed * 10000 + mb_id, bs, block_size)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(run_model(x).reshape(-1, model.lm_head.out_features), y.reshape(-1)) / float(accum)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        train_time += time.perf_counter() - t0

        if step % eval_every == 0 or step == steps:
            vl = eval_loss(model, va_tok, bs, block_size)
            trace.append({"step": step, "time_s": round(train_time, 3), "val_loss": round(vl, 5)})

    ms_per_step = (train_time / steps) * 1000.0
    final_vl = trace[-1]["val_loss"]
    ex_info = f" | auto_excluded={opt.auto_excluded}" if getattr(opt, "auto_excluded", None) else ""
    print(
        f"  {label:24s} | steps={steps:4d} | time={train_time:5.2f}s ({ms_per_step:5.2f} ms/step) "
        f"| val_loss={final_vl:.4f} (ppl={math.exp(min(final_vl, 20)):.2f}){ex_info}"
    )
    del model, run_model, opt, base
    torch.cuda.empty_cache()
    return {"label": label, "cut": cut, "time_s": train_time, "ms_per_step": ms_per_step, "trace": trace}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--cut", type=float, default=24.0)
    p.add_argument("--deflate-rank", type=int, default=64)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--train-bin", type=str, default=None)
    p.add_argument("--val-bin", type=str, default=None)
    p.add_argument("--dataset-name", type=str, default=None)
    p.add_argument("--out", type=str, default="runs/nanogpt_trace.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = p.parse_args()

    use_compile = not args.no_compile
    root = Path(__file__).resolve().parent.parent
    tr_tok, va_tok, vocab, dname = load_tokens(root / "data", args.train_bin, args.val_bin)
    if args.dataset_name:
        dname = args.dataset_name

    def _avg_runs(runs: list[dict]) -> dict:
        n = len(runs)
        n_pts = len(runs[0]["trace"])
        avg_trace = []
        for i in range(n_pts):
            vals = [r["trace"][i]["val_loss"] for r in runs]
            pt = {
                "step": runs[0]["trace"][i]["step"],
                "time_s": round(sum(r["trace"][i]["time_s"] for r in runs) / n, 3),
                "val_loss": round(sum(vals) / n, 5),
            }
            if n > 1:
                pt["val_loss_min"] = round(min(vals), 5)
                pt["val_loss_max"] = round(max(vals), 5)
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
    tok_step = args.bs * args.accum * args.block_size
    for seed in args.seeds:
        torch.manual_seed(seed)
        init_model = NanoGPT(vocab=vocab, block_size=args.block_size)
        n_params = sum(p.numel() for p in init_model.parameters()) / 1e6
        if seed == args.seeds[0]:
            print(f"\n=== NanoGPT ({n_params:.1f}M params, {dname}, AMP BF16, T={tok_step}/step, {tag}, seeds={args.seeds}) ===")
        ex_runs.append(run_one(
            "Exact AdamW", init_model, tr_tok, va_tok,
            cut=1.0, deflate_rank=0, use_compile=use_compile, steps=args.steps, eval_every=args.eval_every,
            bs=args.bs, accum=args.accum, block_size=args.block_size, lr=args.lr, seed=seed,
        ))
        lp_runs.append(run_one(
            f"Leafprop (r={args.deflate_rank}, cut={args.cut:g})", init_model, tr_tok, va_tok,
            cut=args.cut, deflate_rank=args.deflate_rank, use_compile=use_compile, steps=args.steps, eval_every=args.eval_every,
            bs=args.bs, accum=args.accum, block_size=args.block_size, lr=args.lr, seed=seed,
        ))

    res_ex = _avg_runs(ex_runs)
    res_lp = _avg_runs(lp_runs)
    speedup = res_ex["time_s"] / res_lp["time_s"]
    print(f"  --> E2E wall-clock speedup ({len(args.seeds)}-seed): {speedup:.2f}x  (val_loss delta at step {args.steps}: {res_lp['trace'][-1]['val_loss'] - res_ex['trace'][-1]['val_loss']:+.4f})")

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "params_m": round(n_params, 1),
            "dataset": dname,
            "tokens_per_step": tok_step,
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
