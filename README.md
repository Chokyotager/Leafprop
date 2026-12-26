# Leafprop

**Leafprop** is a single-file, pure-PyTorch optimiser wrapper for **unbiased subsampled weight backpropagation** on standard dense hardware. It wraps any `nn.Module` and any `torch.optim.Optimizer` (`AdamW`, `SGD`, `Muon`, etc.) without editing model code, pruning weights, or introducing permanent training bias.

- **Exact forward pass & exact activation gradients (`dX`):** Only weight gradients (`dW`) — leaves of the autograd graph — are subsampled.
- **Strictly unbiased** ($`\mathbb{E}[\widehat{dW}] = dW`$): Every weight remains 100% dense and receives a dense, unbiased gradient via streaming rank $`r`$ subspace deflation paired with Continuous Optimal Horvitz–Thompson importance sampling on the orthogonal residual.
- **Zero-sync & `torch.compile`-friendly:** Systematic (`cumsum` + `searchsorted`) GPU sampling and pure-matmul Newton–Schulz orthonormalisation run `fullgraph=True` under PyTorch Inductor with zero GPU → CPU synchronisation.
- **Single file, zero dependencies:** Copy [leafprop.py](leafprop.py) directly into any project (`torch` only).

![Leafprop Benchmarks](docs/leafprop_benchmarks.svg)

---

## Quick Start

```python
import torch
from leafprop import Leafprop

base_opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
opt = Leafprop(
    model,
    base_opt,
    cut=12.0,              # target token/site subsampling factor
    deflate_rank=16,       # streaming X-subspace deflation rank (0 to disable)
    q_update_every=8,      # refresh orthonormal basis every N optimiser steps
    defer=False,           # safe default: works with DDP, FSDP, GradScaler, torch.compile
    min_dim=256,           # skip tiny layers
    exclude=("lm_head",),  # recommended for weight-tied large-vocab LM heads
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

### Microbatch Deferral (`defer=True`)

When using single-GPU or per-rank gradient accumulation across $`M`$ microbatches (without `torch.compile` or DDP/FSDP autograd hooks), pass `defer=True`: during `loss.backward()`, Leafprop skips the `dW` GEMM and stages only the tiny selected residual rows `(dY_sel, X_sel)` and rank $`r`$ projections, then executes one fused thick $`K`$ GEMM inside `opt.step()` (call `opt.flush()` beforehand if using external `clip_grad_norm_` or `GradScaler.unscale_`).

### Supported Layers

| Layer | Handling |
| :--- | :--- |
| `nn.Linear` | Auto-wrapped (`LeafLinear`): streaming rank $`r`$ `X`-subspace deflation (`deflate_rank=16`) + token-axis OptHT `dW`, exact `dX` and bias, identical `state_dict` keys (`q_buf` is non-persistent). |
| `nn.Conv2d` (`groups=1`) | Auto-wrapped (`LeafConv2d`): exact patch L2 norm via 1-channel `conv2d` box-sum + sparse patch gather (no full `im2col`). |
| Any slice-independent `nn.Module` | Opt-in via `generic_types=(nn.Conv1d, ...)` (`LeafModule`): detached-parameter `functional_call` gives bit-exact `dX` and unbiased `dW` along axis `0`. Rejects `BatchNorm` and `Dropout` submodules automatically. |

---

## How It Works

### 1. The Leaf Asymmetry

For any zero-mean perturbation $`\eta`$ with $`\mathbb{E}[\eta] = 0`$ and $`\mathrm{Cov}(\eta) = \Sigma_\eta`$ injected at an intermediate tensor $`Y`$:

```math
\mathbb{E}[\widehat{g}] - g = \tfrac{1}{2}\mathrm{Tr}(H_Y \Sigma_\eta) + O(\lVert\eta\rVert^3), \qquad \mathrm{Var}(\widehat{g}) = \mathrm{Tr}(J_Y^\top J_Y \Sigma_\eta)
```

- **Forward pass** ($`H_Y \neq 0`$): Nonlinearities inject Jensen curvature bias that compounds with depth.
- **Internal activation gradients `dX`** ($`H_Y = 0`$, $`J_Y = \prod_\ell J_\ell`$): Unbiased, but variance compounds multiplicatively through earlier layers.
- **Leaf weight gradients `dW`** ($`H_Y = 0`$, $`J_Y = I`$): Leaves never enter downstream nonlinearities or earlier layers, giving **strictly zero bias and zero depth compounding**.

### 2. Streaming Subspace Deflation (`deflate_rank=16`)

Most `dW` variance comes from a handful of high-energy activation directions in $`X`$. For each `LeafLinear` layer, Leafprop maintains an orthonormal basis $`Q \in \mathbb{R}^{D \times r}`$ ($`Q^\top Q = I_r`$, default $`r = 16`$) fixed *prior* to sampling and splits $`X`$ into its exact rank $`r`$ projection $`C = X Q`$ plus the orthogonal residual $`X_\perp = X - C Q^\top`$:

```math
\widehat{dW} = \underbrace{(dY^\top C)\, Q^\top}_{\text{exact across all } T \text{ tokens}} + \underbrace{\sum_{t : z_t = 1} \frac{1}{p_t}\, dY_t\, X_{\perp, t}^\top}_{\text{unbiased OptHT on residual}}, \qquad \mathbb{E}[\widehat{dW}] = dY^\top X
```

Because $`Q`$ is fixed before drawing $`z_t`$, the estimator remains **strictly unbiased** for any $`Q`$, while $`X_\perp`$ is materialised only on the selected rows $`t : z_t = 1`$. Every `q_update_every` steps (default `8`), $`Q`$ is refreshed on a 128-token slice weighted by $`\lVert dY_t \rVert_2`$ (targeting the variance-minimising covariance $`\sum_t \lVert dY_t \rVert_2^2 X_t X_t^\top`$) via damped coupled Newton–Schulz orthonormalisation (pure matmuls, `torch.compile(fullgraph=True)` compatible). Set `deflate_rank=0` to recover pure OptHT (`r=0`) with maximum raw `dW` throughput on smaller widths.

### 3. Continuous Optimal Horvitz–Thompson Residual Sampling

To sample the residual $`dY^\top X_\perp`$, Leafprop computes exact full-channel coalesced norms $`\lVert dY_t \rVert_2`$ and exact Pythagorean residual norms $`\lVert X_{\perp, t} \rVert_2 = \sqrt{\max(0, \lVert X_t \rVert_2^2 - \lVert C_t \rVert_2^2)}`$ (faster than strided slicing on GPU memory and inspecting every channel with zero blind spots), scores each token by $`s_t = \lVert dY_t \rVert_2 \lVert X_{\perp, t} \rVert_2`$, reserves a uniform probability floor $`p_{\min} = \epsilon / c`$ ($`\epsilon = 0.05`$) to bound $`1/p_t \le c / \epsilon`$ and guarantee strictly positive support across all tokens, and allocates the remaining $`(1 - \epsilon) T / c`$ budget via $`p_t = p_{\min} + \min(1 - p_{\min}, \alpha s_t)`$ in 4 GPU-only fixed-point iterations (falling back to uniform $`p_t = 1/c`$ if all scores vanish).

Under FP16/BF16, the inverse-probability weight is split symmetrically as $`1/\sqrt{p_t}`$ across both `dY_sel` and `X_sel` in FP32 before casting back, preventing `inv_p` overflow and `inf * 0` NaNs.

**Theoretical qualifications:**
- Systematic (`cumsum` + `searchsorted`) sampling preserves exact marginal inclusion probabilities $`\mathbb{P}(z_t = 1) = p_t`$ (so $`\mathbb{E}[\widehat{dW}] = dW`$ holds unconditionally in exact arithmetic), while introducing pairwise correlations between selections; independent-Bernoulli minimum-variance optimality therefore does not automatically carry over.
- Unbiased gradients ($`\mathbb{E}[\widehat{dW}] = dW`$) do not imply unbiased parameter updates under nonlinear adaptive optimisers such as `AdamW`, whose second-moment denominator $`\sqrt{v_t}`$ depends on $`\mathbb{E}[\widehat{dW}^2]`$.

---

## Benchmarks (RTX 4070 `sm_89`, BF16)

### 1. Pure-PyTorch `dW` Speedup vs. cuBLAS (`M=4` deferred, zero custom kernels)

| Shape (`T=4096`, `M=4`) | Exact cuBLAS | Deflated `12×` (`r=16`) | Deflated `16×` (`r=16`) | Deflated `24×` (`r=16`) | Pure OptHT `16×` (`r=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4096 × 4096` (7B square) | `9.61 ms` | `3.44 ms` (**`2.80×`**) | `3.43 ms` (**`2.80×`**) | `3.42 ms` (**`2.81×`**) | `2.76 ms` (**`3.49×`**) |
| `11008 × 4096` (7B MLP) | `23.95 ms` | `6.22 ms` (**`3.85×`**) | `5.34 ms` (**`4.48×`**) | `4.42 ms` (**`5.42×`**) | `3.57 ms` (**`6.71×`**) |
| `22016 × 4096` (7B `gate+up`) | `47.40 ms` | `11.21 ms` (**`4.23×`**) | `9.28 ms` (**`5.11×`**) | `7.50 ms` (**`6.32×`**) | `6.31 ms` (**`7.51×`**) |

### 2. End-to-End Deflated Leafprop (`r=16`, `torch.compile`, AMP BF16)

Measured directly by `benchmarks/nanogpt_bench.py` and `benchmarks/cifar10_bench.py` (curves shown in the figure above):

| Benchmark | Exact `AdamW` | Deflated Leafprop (`r=16`) | Quality Delta | E2E Speedup |
| :--- | :---: | :---: | :---: | :---: |
| NanoGPT 124M (C4, `T=32,768/step`, 200 steps) | `6.2314` (`135.7 s`) | `6.3026` (`129.4 s`, **`cut=16`**) | `+0.0712` nats | **`1.05×`** |
| CIFAR-10 Mixer (34M, 8 epochs, `B=256`) | `76.89%` (`124.3 s`) | `74.81%` (`110.6 s`, **`cut=12`**) | `-2.08%` acc | **`1.12×`** |

At `cut=16`, `r=16` deflation matches pure OptHT's `cut=8` gap (`+0.0712` vs `+0.0733` nats) at **double the token subsampling factor**.

### 3. NanoGPT 124M Batch-Size Scaling (C4, fixed ~6.14M tokens, `r=0`, `cut=8`, `torch.compile`)

| Global Batch (`tok/step`) | Leafprop `dW` `tok/step` | Exact `AdamW` | Leafprop (`r=0, cut=8`) | Val Loss Gap | E2E Speedup (`D=768`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `M=1` (`4,096`) | `512` | `5.8899` (`137.5 s`) | `6.0962` (`127.5 s`) | `+0.2063` nats | `1.08×` |
| `M=8` (`32,768`) | `4,096` | `6.1949` (`127.0 s`) | `6.2682` (`116.7 s`) | `+0.0733` nats | `1.09×` |
| `M=16` (`65,536`) | `8,192` | `6.5044` (`126.7 s`) | **`6.4778`** (`116.0 s`) | **`-0.0266` nats** | **`1.09×`** |

### 4. NanoGPT 124M Estimator Ablation (C4, `T=4096`, `1,500` steps, `r=0`, `cut=8`, `torch.compile`)

| Variant | Time (`ms/step`) | step 500 | step 1000 | step 1500 | vs. Unbiased HT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Exact `AdamW` | `137.5 s` (`91.7 ms`) | `6.2262` | `5.9952` | `5.8899` | `-0.2063` |
| **Unbiased HT (`1/p`, Leafprop)** | `127.5 s` (`85.0 ms`) | `6.3273` | `6.1612` | **`6.0962`** | **baseline** |
| Power-damped HT ($`p^{-0.5}`$) | `127.6 s` (`85.1 ms`) | `6.4196` | `6.2854` | `6.2254` | `+0.1292` |
| Unbiased HT + MomSq-`AdamW` | `144.8 s` (`96.6 ms`) | `6.5083` | `6.3996` | `6.3450` | `+0.2488` |
| Biased Top-k (`w=1`) | `125.4 s` (`83.6 ms`) | `7.0755` | `6.8729` | `6.8694` | `+0.7732` |

### 5. Pretrained 28-Layer `Qwen/Qwen3-0.6B` Long Finetuning (all 196 Linear layers, `T=2048`, `1,500` steps = 3.07M C4 tokens)

Starting validation loss: `3.3323` (`PPL 28.00`).

| Run | step 150 | step 600 | step 1050 | step 1500 (Val Loss / PPL) | Gap vs. Exact |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Exact `AdamW` | `3.0669` (`21.47`) | `3.0321` (`20.74`) | `3.0254` (`20.60`) | **`3.0245` (`20.58`)** | — |
| **Leafprop (`r=0, cut=8`)** | `3.0761` (`21.67`) | `3.0465` (`21.04`) | `3.0402` (`20.91`) | **`3.0403` (`20.91`)** | **`+0.0158` nats** |
| **Leafprop (`r=0, cut=12`)** | `3.0790` (`21.74`) | `3.0502` (`21.12`) | `3.0439` (`20.99`) | **`3.0437` (`20.98`)** | **`+0.0192` nats** |

Short-horizon cut sweep on `Qwen/Qwen3-0.6B` (30 AdamW steps, `T=2048`, `r=0`):

| Cut | Exact (`1×`) | `4×` | `8×` | `12×` | `16×` | `32×` | `64×` *(32 tok)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Val PPL** | 17.51 | 17.38 | **17.45** | **17.57** | 17.68 | 17.88 | 18.11 |
| **Grad Norm** | 6.69 | 7.98 | 10.07 | 11.86 | 13.41 | 18.57 | 26.32 |

### 6. Long-Horizon CIFAR-10 Mixer (34M, 40 epochs, `B=256`, `r=0`, `torch.compile`)

| Run | Time | E2E Speedup | ep 10 | ep 20 | ep 40 (Acc / Test Loss) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Exact `AdamW` | `621.4 s` | `1.00×` | `74.83%` | `81.67%` | **`84.00%`** / `0.7697` |
| Leafprop (`r=0, cut=4`) | `554.0 s` | `1.12×` | `73.98%` | `80.43%` | `83.27%` / `0.7749` |
| Leafprop (`r=0, cut=8`) | `531.4 s` | **`1.17×`** | `71.13%` | `78.06%` | `81.92%` / **`0.6850`** |
| **Leafprop (`r=0, warmup 1→8 @ ep 8`)** | `549.4 s` | `1.13×` | `72.73%` | `80.17%` | **`83.33%`** / **`0.7350`** |

---

## Validation & Reproducing

```bash
python -m unittest -v tests/test_leafprop.py
python benchmarks/bench_dw.py
python benchmarks/nanogpt_bench.py --steps 200 --accum 8 --cut 16 --deflate-rank 16
python benchmarks/cifar10_bench.py --arch mixer --epochs 8 --bs 256 --cut 12 --deflate-rank 16
python benchmarks/plot_benchmarks.py
```

---

## Citation & Licence

If you use this software, please cite it via [CITATION.cff](CITATION.cff). Released under the [MIT Licence](LICENSE).
