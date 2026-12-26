"""Pure-PyTorch dW GEMM microbenchmark: Exact cuBLAS vs. Leafprop (BF16, M=4 deferred)."""

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leafprop import Leafprop, optht_sample


def bench_shape(T: int, N: int, D: int, accum: int = 4, deflate_rank: int = 64, iters: int = 25):
    dev = "cuda"
    x = torch.randn(T, D, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(T, N, device=dev, dtype=torch.bfloat16)

    def time_fn(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1000.0

    def exact_dw():
        dw = torch.zeros(N, D, device=dev, dtype=torch.bfloat16)
        for _ in range(accum):
            dw.addmm_(dy.t(), x)
        return dw

    def make_lp(cut: float, rank: int):
        mod = nn.Sequential(nn.Linear(D, N, bias=False, device=dev, dtype=torch.bfloat16))
        opt = Leafprop(
            mod, torch.optim.SGD(mod.parameters(), lr=1e-3),
            cut=cut, deflate_rank=rank, warmup_steps=0, auto_exclude_isotropic=False, defer=True, min_dim=64,
        )
        leaf = opt._wrapped[0][-1]

        step_idx = [0]

        def run():
            opt.zero_grad(set_to_none=True)
            upd = (step_idx[0] % opt.q_update_every) == 0
            q = leaf.q_buf.to(dy.dtype) if leaf.q_buf is not None else None
            for mb in range(accum):
                if q is not None:
                    c = x @ q
                    g_lr = dy.t() @ c
                    dy_norm = torch.linalg.vector_norm(dy, dim=-1, dtype=torch.float32)
                    x_n2 = torch.linalg.vector_norm(x, dim=-1, dtype=torch.float32).square()
                    c_norm = torch.linalg.vector_norm(c, dim=-1, dtype=torch.float32)
                    s = dy_norm * (x_n2 - c_norm.square()).clamp_min(1e-2 * x_n2).sqrt()
                    idx, sc = optht_sample(s, cut)
                    sr = sc.sqrt().unsqueeze(1)
                    x_p = x[idx] - c[idx] @ q.t()
                    leaf._buf.append(((dy[idx].float() * sr).to(dy.dtype), (x_p.float() * sr).to(dy.dtype)))
                    leaf._g_lr_box[0].append(g_lr)
                    if upd and mb == 0:
                        w = (dy_norm / dy_norm.mean().clamp_min(1e-8)).clamp(max=10.0)
                        wc_f = c.float() * w.square().unsqueeze(1)
                        wc_s = wc_f / wc_f.abs().amax().clamp_min(1e-12)
                        leaf._g_lr_box[1] = (x.t() @ wc_s.to(dy.dtype)).float()
                else:
                    s = (
                        torch.linalg.vector_norm(dy, dim=-1, dtype=torch.float32)
                        * torch.linalg.vector_norm(x, dim=-1, dtype=torch.float32)
                    )
                    idx, sc = optht_sample(s, cut)
                    sr = sc.sqrt().unsqueeze(1)
                    leaf._buf.append(((dy[idx].float() * sr).to(dy.dtype), (x[idx].float() * sr).to(dy.dtype)))
            leaf.flush_dw()
            step_idx[0] += 1

        return run

    t_ex = time_fn(exact_dw)
    t_12 = time_fn(make_lp(12.0, deflate_rank))
    t_16 = time_fn(make_lp(16.0, deflate_rank))
    t_24 = time_fn(make_lp(24.0, deflate_rank))
    t_16_r0 = time_fn(make_lp(16.0, 0))
    print(
        f"  T={T:4d} {N:5d}x{D:<4d} (M={accum}, r={deflate_rank}) | cuBLAS={t_ex:6.2f}ms "
        f"| 12x={t_12:5.2f}ms ({t_ex/t_12:4.2f}x) "
        f"| 16x={t_16:5.2f}ms ({t_ex/t_16:4.2f}x) "
        f"| 24x={t_24:5.2f}ms ({t_ex/t_24:4.2f}x) "
        f"| r=0 16x={t_16_r0:5.2f}ms ({t_ex/t_16_r0:4.2f}x)"
    )
    return {
        "shape": f"{N}x{D} (T={T})",
        "cublas_ms": round(t_ex, 2),
        "ms12": round(t_12, 2), "sp12": round(t_ex / t_12, 2),
        "ms16": round(t_16, 2), "sp16": round(t_ex / t_16, 2),
        "ms24": round(t_24, 2), "sp24": round(t_ex / t_24, 2),
        "ms16_r0": round(t_16_r0, 2), "sp16_r0": round(t_ex / t_16_r0, 2),
    }


if __name__ == "__main__":
    gpu = torch.cuda.get_device_name(0)
    rank = 64
    print(f"Pure-PyTorch Deflated Leafprop dW microbenchmark ({gpu}, BF16, deflate_rank={rank}):")
    rows = []
    for T, N, D in [
        (4096, 4096, 4096),
        (4096, 11008, 4096),
        (4096, 22016, 4096),
    ]:
        rows.append(bench_shape(T, N, D, accum=4, deflate_rank=rank))
    out = Path(__file__).resolve().parent.parent / "runs/dw_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gpu": gpu, "accum": 4, "deflate_rank": rank, "rows": rows}, indent=2))
