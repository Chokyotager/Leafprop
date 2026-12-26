# Leafprop

**Leafprop** is a single-file, pure-PyTorch optimiser wrapper for **unbiased subsampled weight backpropagation** on standard dense hardware. It wraps any `nn.Module` and any `torch.optim.Optimizer` (`AdamW`, `SGD`, `Muon`, etc.) without editing model code, pruning weights, or introducing permanent training bias.

- **Exact forward pass & exact activation gradients (`dX`):** Only weight gradients (`dW`) — leaves of the autograd graph — are subsampled.
- **Strictly unbiased** ($`\mathbb{E}[\widehat{dW}] = dW`$): Every weight remains 100% dense and receives a dense, unbiased gradient via streaming full-sequence rank $`r`$ subspace deflation paired with Continuous Optimal Horvitz–Thompson importance sampling on the orthogonal residual.
- **Zero-sync & `torch.compile`-friendly:** Systematic (`cumsum` + `searchsorted`) GPU sampling and Householder QR orthonormalisation run `fullgraph=True` under PyTorch Inductor with zero GPU → CPU synchronisation, plus 1-shot automatic exclusion of isotropic outlier layers (`auto_exclude_isotropic=True`).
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
    cut=16.0,                     # target token/site subsampling factor (16-24 with deflation)
    deflate_rank=64,              # streaming full-T X-subspace deflation rank (0 to disable)
    q_update_every=8,             # refresh orthonormal basis every N optimiser steps
    auto_exclude_isotropic=True,  # 1-shot auto-exclusion of isotropic outlier layers (e.g. raw-embedding entry block)
    defer=False,                  # safe default: works with DDP, FSDP, GradScaler, torch.compile
    min_dim=256,                  # skip tiny layers
    exclude=("lm_head",),         # recommended for weight-tied large-vocab LM heads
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
| `nn.Linear` | Auto-wrapped (`LeafLinear`): streaming full-sequence rank $`r`$ `X`-subspace deflation (`deflate_rank=64`, capped at `in_features // 4`) + token-axis OptHT `dW`, exact `dX` and bias, identical `state_dict` keys (`q_buf` and `eta_buf` are non-persistent). |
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

### 2. Streaming Full-Sequence Subspace Deflation (`deflate_rank=64`) & Auto-Exclusion

Most `dW` variance comes from a handful of high-energy activation directions in $`X`$. For each `LeafLinear` layer, Leafprop maintains an FP32 orthonormal basis $`Q \in \mathbb{R}^{D \times r}`$ ($`Q^\top Q = I_r`$, default $`r = 64`$, capped at `in_features // 4`) fixed *prior* to sampling and splits $`X`$ into its exact rank $`r`$ projection $`C = X Q`$ plus the orthogonal residual $`X_\perp = X - C Q^\top`$:

```math
\widehat{dW} = \underbrace{(dY^\top C)\, Q^\top}_{\text{exact across all } T \text{ tokens}} + \underbrace{\sum_{t : z_t = 1} \frac{1}{p_t}\, dY_t\, X_{\perp, t}^\top}_{\text{unbiased OptHT on residual}}, \qquad \mathbb{E}[\widehat{dW}] = dY^\top X
```

Because $`Q`$ is fixed before drawing $`z_t`$, the estimator remains **strictly unbiased** for any $`Q`$, while $`X_\perp`$ is materialised only on the selected rows $`t : z_t = 1`$. After a 5-step QR warmup and every `q_update_every` steps thereafter (default `8`), $`Q`$ is refreshed via one exact full-sequence step of subspace iteration weighted by $`\lVert dY_t \rVert_2^2`$ reusing $`C = X Q`$:

```math
Z = X^\top \bigl(\mathrm{diag}(w_t^2)\, C\bigr), \qquad Q \leftarrow \mathrm{qr}(Z)
```

using exact Householder QR (`torch.linalg.qr`, `torch.compile(fullgraph=True)` compatible and accurate to $`< 10^{-6}`$ even at condition numbers of $`10^8`$).

**Automatic exclusion of isotropic outliers (`auto_exclude_isotropic=True`):** Because Leafprop already computes exact $`\lVert dY_t \rVert_2`$, $`\lVert X_t \rVert_2`$, and $`\lVert C_t \rVert_2`$, every layer tracks its residual variance fraction for free:

```math
\eta_\ell = \frac{\sum_t \lVert dY_t \rVert_2^2 \max\bigl(0,\, \lVert X_t \rVert_2^2 - \lVert C_t \rVert_2^2\bigr)}{\sum_t \lVert dY_t \rVert_2^2 \lVert X_t \rVert_2^2} \in [0, 1]
```

After the 5-step QR warmup, Leafprop performs a single 1-shot check and permanently reverts any layer whose $`\eta_\ell > \max(0.25,\, 3.5 \cdot \mathrm{median}_\ell(\eta_\ell))`$ (capped at 10% of wrapped layers) to exact `F.linear`. On NanoGPT 124M, this automatically isolates and reverts the raw-embedding entry block (`h.0.*`, 4/48 layers) while leaving 92% of layers accelerated at `24×`; on uniformly low-rank models (such as CIFAR-10 Mixer), 0 layers are excluded. Set `deflate_rank=0` to recover pure OptHT (`r=0`) with maximum raw `dW` throughput on smaller widths.

### 3. Continuous Optimal Horvitz–Thompson Residual Sampling

To sample the residual $`dY^\top X_\perp`$, Leafprop computes exact full-channel coalesced norms $`\lVert dY_t \rVert_2`$ and Pythagorean residual norms $`\lVert X_{\perp, t} \rVert_2 = \sqrt{\max(0,\, \lVert X_t \rVert_2^2 - \lVert C_t \rVert_2^2)}`$ (clamping the importance-score floor at $`10^{-2} \lVert X_t \rVert_2^2`$ under BF16 to avoid 7-bit mantissa cancellation spikes when deflation captures $`> 99\%`$ of activation energy, without affecting unbiasedness), scores each token by $`s_t = \lVert dY_t \rVert_2 \lVert X_{\perp, t} \rVert_2`$, reserves a uniform probability floor $`p_{\min} = \epsilon / c`$ ($`\epsilon = 0.05`$) to bound $`1/p_t \le c / \epsilon`$ and guarantee strictly positive support across all tokens, and allocates the remaining $`(1 - \epsilon) T / c`$ budget via $`p_t = p_{\min} + \min(1 - p_{\min}, \alpha s_t)`$ in 4 GPU-only fixed-point iterations (falling back to uniform $`p_t = 1/c`$ if all scores vanish).

Under BF16, the inverse-probability weight is split symmetrically as $`1/\sqrt{p_t}`$ across both `dY_sel` and `X_sel` in FP32 before casting back; under FP16 (max `65,504`), rank $`r`$ projections and weighted accumulations stay in FP32 to prevent overflow and `inf * 0` NaNs under extreme outliers or `GradScaler`.

**Theoretical qualifications:**
- Systematic (`cumsum` + `searchsorted`) sampling preserves exact marginal inclusion probabilities $`\mathbb{P}(z_t = 1) = p_t`$ (so $`\mathbb{E}[\widehat{dW}] = dW`$ holds unconditionally in exact arithmetic), while introducing pairwise correlations between selections; independent-Bernoulli minimum-variance optimality therefore does not automatically carry over.
- Unbiased gradients ($`\mathbb{E}[\widehat{dW}] = dW`$) do not imply unbiased parameter updates under nonlinear adaptive optimisers such as `AdamW`, whose second-moment denominator $`\sqrt{v_t}`$ depends on $`\mathbb{E}[\widehat{dW}^2]`$.

---

## Benchmarks (RTX 4070 `sm_89`, BF16)

### 1. Pure-PyTorch `dW` Speedup vs. cuBLAS (`M=4` deferred, zero custom kernels)

| Shape (`T=4096`, `M=4`) | Exact cuBLAS | Deflated `12×` (`r=64`) | Deflated `16×` (`r=64`) | Deflated `24×` (`r=64`) | Pure OptHT `16×` (`r=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4096 × 4096` (7B square) | `9.59 ms` | `3.40 ms` (**`2.82×`**) | `3.41 ms` (**`2.82×`**) | `3.41 ms` (**`2.82×`**) | `2.76 ms` (**`3.47×`**) |
| `11008 × 4096` (7B MLP) | `24.02 ms` | `6.34 ms` (**`3.79×`**) | `5.49 ms` (**`4.38×`**) | `4.62 ms` (**`5.20×`**) | `3.61 ms` (**`6.65×`**) |
| `22016 × 4096` (7B `gate+up`) | `47.32 ms` | `11.44 ms` (**`4.14×`**) | `9.55 ms` (**`4.95×`**) | `7.79 ms` (**`6.07×`**) | `6.28 ms` (**`7.53×`**) |

### 2. End-to-End Deflated Leafprop (`r=64`, `cut=24`, `torch.compile`, AMP BF16)

Measured directly by `benchmarks/nanogpt_bench.py` and `benchmarks/cifar10_bench.py` (curves shown in the figure above; `cut=24` drops **95.8%** of residual tokens):

| Benchmark | Exact `AdamW` | Deflated Leafprop (`r=64, cut=24`) | Auto-Excluded | Quality Delta | E2E Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| NanoGPT 124M (C4, `T=32,768/step`, 200 steps) | `6.2332` (`135.4 s`) | `6.2776` (`131.0 s`) | `h.0.*` (4/48) | **`+0.0444` nats** | **`1.03×`** |
| CIFAR-10 Mixer (34M, 8 epochs, `B=256`) | `76.89%` (`124.4 s`) | **`76.59%`** (`106.7 s`) | none (0/32) | **`-0.30%` acc** | **`1.17×`** |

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
python benchmarks/nanogpt_bench.py --steps 200 --accum 8 --cut 24 --deflate-rank 64
python benchmarks/cifar10_bench.py --arch mixer --epochs 8 --bs 256 --cut 24 --deflate-rank 64
python benchmarks/plot_benchmarks.py
```

---

## Citation & Licence

If you use this software, please cite it via [CITATION.cff](CITATION.cff). Released under the [MIT Licence](LICENSE).
