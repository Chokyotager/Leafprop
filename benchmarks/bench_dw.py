"""Pure-PyTorch dW GEMM microbenchmark: Exact cuBLAS vs. Leafprop (BF16)."""

import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leafprop import Leafprop


def bench_shape(T: int, N: int, D: int, accum: int = 4, iters: int = 30):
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

    # Exact cuBLAS dW only (accum microbatches)
    def exact_dw():
        dw = torch.zeros(N, D, device=dev, dtype=torch.bfloat16)
        for _ in range(accum):
            dw.addmm_(dy.t(), x)
        return dw

    # Leafprop dW only (through LeafLinear backward with defer=True)
    def make_lp(cut: float):
        mod = nn.Sequential(nn.Linear(D, N, bias=False, device=dev, dtype=torch.bfloat16))
        opt = Leafprop(mod, torch.optim.SGD(mod.parameters(), lr=1e-3), cut=cut, defer=True, min_dim=64)
        leaf = opt._wrapped[0][3]
        def run():
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                # Measure only the Leafprop backward dW + flush path (match exact_dw)
                sn = 16 if N >= 256 else 1
                sd = 16 if D >= 256 else 1
                s = dy[:, ::sn].float().norm(dim=-1) * x[:, ::sd].float().norm(dim=-1)
                from leafprop import optht_sample
                idx, scale = optht_sample(s, cut)
                s_root = scale.sqrt().unsqueeze(1)
                leaf._buf.append(((dy[idx].float() * s_root).to(dy.dtype), (x[idx].float() * s_root).to(dy.dtype)))
            leaf.flush_dw()
        return run

    t_ex = time_fn(exact_dw)
    t_8 = time_fn(make_lp(8.0))
    t_12 = time_fn(make_lp(12.0))
    t_16 = time_fn(make_lp(16.0))
    print(
        f"  T={T:4d} {N:5d}x{D:<4d} (M={accum}) | cuBLAS={t_ex:6.2f}ms "
        f"| 8x={t_8:5.2f}ms ({t_ex/t_8:4.2f}x) "
        f"| 12x={t_12:5.2f}ms ({t_ex/t_12:4.2f}x) "
        f"| 16x={t_16:5.2f}ms ({t_ex/t_16:4.2f}x)"
    )
    return {
        "shape": f"{N}x{D} (T={T})",
        "cublas_ms": round(t_ex, 2),
        "ms8": round(t_8, 2), "sp8": round(t_ex / t_8, 2),
        "ms12": round(t_12, 2), "sp12": round(t_ex / t_12, 2),
        "ms16": round(t_16, 2), "sp16": round(t_ex / t_16, 2),
    }


if __name__ == "__main__":
    import json
    gpu = torch.cuda.get_device_name(0)
    print(f"Pure-PyTorch Leafprop dW microbenchmark ({gpu}, BF16):")
    rows = []
    for T, N, D in [
        (4096, 4096, 4096),
        (4096, 11008, 4096),
        (4096, 22016, 4096),
    ]:
        rows.append(bench_shape(T, N, D, accum=4))
    out = Path(__file__).resolve().parent.parent / "runs/dw_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gpu": gpu, "accum": 4, "rows": rows}, indent=2))
