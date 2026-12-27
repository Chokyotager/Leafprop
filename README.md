# Leafprop

[![DOI](https://zenodo.org/badge/github/1511890741.svg)](https://doi.org/10.5281/zenodo.25670665)

**Leafprop** is a single-file, pure-PyTorch optimiser wrapper that speeds up backpropagation by subsampling weight gradients (`dW`) without editing model code, pruning weights, or adding training bias. Drop it around any `nn.Module` and any `torch.optim.Optimizer` (`AdamW`, `SGD`, `Muon`, etc.).

- **Exact forward pass & exact activation gradients (`dX`):** Only weight gradients (`dW`) — the leaves of the autograd graph — are approximated.
- **Strictly unbiased, 100% dense weights:** Every weight stays dense and receives an unbiased gradient via streaming rank-64 subspace deflation plus importance sampling on the leftover residual.
- **Fast on standard GPUs:** Zero GPU → CPU synchronisation, `torch.compile(fullgraph=True)` compatible, and automatic 1-shot exclusion of isotropic outlier layers (`auto_exclude_isotropic=True`).
- **Single file, zero dependencies:** Copy [leafprop.py](leafprop.py) straight into any PyTorch project.

![Leafprop Benchmarks](docs/leafprop_benchmarks.svg)

---

## Quick Start

```bash
pip install leafprop
```

```python
import torch
from leafprop import Leafprop

base_opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
opt = Leafprop(
    model,
    base_opt,
    cut=16.0,                     # token/site subsampling factor (16-24 with deflation)
    deflate_rank=64,              # rank of exact activation subspace (0 to disable)
    auto_exclude_isotropic=True,  # auto-revert full-rank outlier layers (e.g. block 0) to exact
)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

for x, y in loader:
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = criterion(model(x), y)
    loss.backward()
    opt.step()
    sched.step()
```

- **Supported layers:** `nn.Linear` and `nn.Conv2d` (`groups=1`) with channels `>= min_dim` (default `256`) are wrapped automatically while keeping `state_dict()` keys identical. Any other slice-independent layer can be opted in via `generic_types=(nn.Conv1d, ...)`.
- **Safe by default (`defer=False`):** Works out of the box with DDP, FSDP, `GradScaler`, `clip_grad_norm_`, and `torch.compile`. For single-GPU gradient accumulation without `torch.compile` or DDP, `defer=True` merges sampled microbatch rows into one fused `dW` GEMM inside `opt.step()` (call `opt.flush()` before external gradient clipping).
- **Optional activation memory compression (`compress_activations=True`):** Pre-samples residual tokens during `forward()` and drops full `X` from VRAM immediately (saving only the compact rank-64 projection and sampled residual). Cuts **14%–38%** of total model activation memory while running slightly faster and staying unbiased — best suited for finetuning or VRAM-bound runs (e.g. `cut=12–16`), as it trades `||dY||`-weighted sampling for lower memory.

---

## How It Works

1. **Why only `dW`?** Approximating activations in the forward pass creates curvature bias through nonlinearities, and approximating activation gradients (`dX`) compounds variance through earlier layers. Weight gradients (`dW`) are *leaves* of the autograd graph — they never flow back into earlier layers, so unbiased noise never compounds with depth.
2. **Compute the main directions exactly, sample only the residual.** Most layer activations live near a low-dimensional subspace. For each `Linear` layer, Leafprop tracks an orthonormal basis of the top `r=64` directions using once-per-step full-sequence Householder QR, computes that rank-64 contribution **exactly across all tokens**, and applies unbiased Horvitz–Thompson importance sampling only to the small orthogonal residual (dropping 90–96% of residual tokens).
3. **Auto-exclude isotropic outliers.** During a brief 5-step exact warmup (`warmup_steps=5`), every layer warms its basis and measures what fraction of activation energy sits outside its top-64 subspace. Leafprop then runs a single 1-shot check and permanently reverts isotropic outlier layers (such as raw-embedding entry blocks) to exact `F.linear`, while leaving low-rank layers — including large vocabulary `lm_head` layers — accelerated.

<details>
<summary>Mathematical details &amp; theoretical notes</summary>

For a `Linear` layer with orthonormal basis $`Q \in \mathbb{R}^{D \times r}`$ fixed prior to sampling, let $`C = X Q`$ and $`X_\perp = X - C Q^\top`$:

<p align="center">

$`\displaystyle \widehat{dW} = \underbrace{(dY^\top C)\, Q^\top}_{\text{exact across all } T \text{ tokens}} + \underbrace{\sum_{t : z_t = 1} \frac{1}{p_t}\, dY_t\, X_{\perp, t}^\top}_{\text{unbiased OptHT on residual}}, \qquad \mathbb{E}[\widehat{dW}] = dY^\top X`$

</p>

- **Subspace refresh:** Every `q_update_every` steps (default `1`, refreshing once per step on microbatch `0` so subsequent microbatches reuse fresh $`Q_t`$ with zero QR overhead), $`Q`$ is updated by one step of subspace iteration weighted by $`\lVert dY_t \rVert_2^2`$ and orthonormalised via exact Householder QR (`torch.linalg.qr`).
- **Residual importance sampling:** Tokens are scored by $`s_t = \lVert dY_t \rVert_2 \lVert X_{\perp, t} \rVert_2`$ using exact full-channel norms (with a BF16 cancellation floor of $`10^{-2} \lVert X_t \rVert_2^2`$), given a uniform probability floor $`p_{\min} = 0.05 / c`$ for strictly positive support, and drawn via zero-sync systematic sampling (`cumsum` + `searchsorted`).
- **Warmup & auto-exclusion:** The first `warmup_steps=5` steps compute exact `dW` while converging $`Q`$ and measuring residual energy fraction $`\eta_\ell`$. At the end of warmup, any layer with $`\eta_\ell > \max(0.25,\, 3.5 \cdot \mathrm{median}_\ell(\eta_\ell))`$ (capped at 10% of wrapped layers) is permanently reverted to exact `dW`.
- **Qualifications:** Systematic sampling preserves exact marginal probabilities $`\mathbb{P}(z_t = 1) = p_t`$ (so $`\mathbb{E}[\widehat{dW}] = dW`$ holds unconditionally in exact arithmetic), though pairwise correlations mean independent-Bernoulli variance optimality does not automatically carry over; likewise, unbiased gradients do not imply unbiased parameter updates under nonlinear adaptive optimisers such as `AdamW`.

</details>

---

## Benchmarks (RTX 4070 `sm_89`, AMP BF16)

### End-to-End Training (`torch.compile`)

| Benchmark | Exact `AdamW` | Leafprop | Quality Delta | E2E Speedup |
| :--- | :---: | :---: | :---: | :---: |
| NanoGPT 124M (C4, 3-seed, `r=64, cut=24`, 200 steps) | `6.2571` (`135.5 s`) | **`6.2563`** (`128.2 s`) | **`-0.0008`** nats | **`1.06×`** |
| CIFAR-10 Mixer 34M (3-seed, `r=64, cut=24`, 8 epochs) | `77.33%` (`124.2 s`) | `76.36%` (`112.2 s`) | `-0.97%` acc | **`1.11×`** |
| Qwen3-0.6B Finetuning (C4, `r=0, cut=12`, 1,500 steps) | `3.0245` (PPL `20.58`) | `3.0437` (PPL `20.98`) | **`+0.0192`** nats | — |

*Zero manual exclusions: NanoGPT wrapped all 49 Linear layers (including `lm_head`) and auto-excluded only the raw-embedding entry block `h.0.*` (4/49); CIFAR-10 Mixer excluded 0/32.*

### Pure-PyTorch `dW` Speedup vs. cuBLAS (7B Shapes, `T=4096`, `M=4` deferred)

| Shape | Exact cuBLAS | Deflated `16×` (`r=64`) | Deflated `24×` (`r=64`) | Pure OptHT `16×` (`r=0`) |
| :--- | :---: | :---: | :---: | :---: |
| `4096 × 4096` (7B square) | `9.59 ms` | `3.61 ms` (**`2.66×`**) | `3.59 ms` (**`2.67×`**) | `2.68 ms` (**`3.58×`**) |
| `11008 × 4096` (7B MLP) | `24.00 ms` | `5.85 ms` (**`4.10×`**) | `4.98 ms` (**`4.81×`**) | `3.61 ms` (**`6.65×`**) |
| `22016 × 4096` (7B `gate+up`) | `47.34 ms` | `9.93 ms` (**`4.77×`**) | `8.16 ms` (**`5.80×`**) | `6.29 ms` (**`7.53×`**) |

---

## Reproducing

```bash
python -m unittest -v tests/test_leafprop.py
python benchmarks/bench_dw.py
python benchmarks/nanogpt_bench.py --steps 200 --eval-every 40 --accum 8 --cut 24 --deflate-rank 64 --seeds 42 43 44
python benchmarks/cifar10_bench.py --arch mixer --epochs 8 --bs 256 --cut 24 --deflate-rank 64 --seeds 42 43 44
python benchmarks/plot_benchmarks.py
```

---

## Citation & Licence

If you use this software, please cite it via [CITATION.cff](CITATION.cff). Released under the [MIT Licence](LICENSE).
