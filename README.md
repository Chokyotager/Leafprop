# Leafprop

**Leafprop** is a single-file, pure-PyTorch optimiser wrapper for **unbiased subsampled weight backpropagation** on standard dense hardware. It wraps any `nn.Module` and any `torch.optim.Optimizer` (`AdamW`, `SGD`, `Muon`, etc.) without editing model code, pruning weights, or introducing permanent training bias.

- **Exact forward pass & exact activation gradients (`dX`):** Only weight gradients (`dW`) — leaves of the autograd graph — are subsampled.
- **Strictly unbiased** ($\mathbb{E}[\widehat{dW}] = dW$): Every weight remains 100% dense and receives a dense, unbiased gradient via Continuous Optimal Horvitz–Thompson importance sampling along the token or spatial-site contraction axis.
- **Zero-sync & `torch.compile`-friendly:** Systematic (`cumsum` + `searchsorted`) GPU sampling eliminates GPU → CPU `nonzero()` synchronisation and `topk` padding, fusing cleanly under PyTorch Inductor.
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

When using single-GPU or per-rank gradient accumulation across $M$ microbatches (without `torch.compile` or DDP/FSDP autograd hooks), pass `defer=True`: during `loss.backward()`, Leafprop skips the `dW` GEMM and stages only the tiny selected rows `(dY_sel, X_sel)`, then executes one thick-$K$ GEMM inside `opt.step()` (call `opt.flush()` beforehand if using external `clip_grad_norm_` or `GradScaler.unscale_`).

### Supported Layers

| Layer | Handling |
| :--- | :--- |
| `nn.Linear` | Auto-wrapped (`LeafLinear`): token-axis OptHT `dW`, exact `dX` and bias, identical `state_dict` keys. |
| `nn.Conv2d` (`groups=1`) | Auto-wrapped (`LeafConv2d`): exact patch L2 norm via 1-channel `conv2d` box-sum + sparse patch gather (no full `im2col`). |
| Any slice-independent `nn.Module` | Opt-in via `generic_types=(nn.Conv1d, ...)` (`LeafModule`): detached-parameter `functional_call` gives bit-exact `dX` and unbiased `dW` along axis `0`. Rejects `BatchNorm` and `Dropout` submodules automatically. |

---

## How It Works

### 1. The Leaf Asymmetry

For any zero-mean perturbation $\eta$ with $\mathbb{E}[\eta] = 0$ and $\mathrm{Cov}(\eta) = \Sigma_\eta$ injected at an intermediate tensor $Y$:

$$
\mathbb{E}[\widehat{g}] - g = \tfrac{1}{2}\mathrm{Tr}(H_Y \Sigma_\eta) + O(\lVert\eta\rVert^3), \qquad \mathrm{Var}(\widehat{g}) = \mathrm{Tr}(J_Y^\top J_Y \Sigma_\eta)
$$

- **Forward pass** ($H_Y \neq 0$): Nonlinearities inject Jensen curvature bias that compounds with depth.
- **Internal activation gradients `dX`** ($H_Y = 0$, $J_Y = \prod_\ell J_\ell$): Unbiased, but variance compounds multiplicatively through earlier layers.
- **Leaf weight gradients `dW`** ($H_Y = 0$, $J_Y = I$): Leaves never enter downstream nonlinearities or earlier layers, giving **strictly zero bias and zero depth compounding**.

### 2. Continuous Optimal Horvitz–Thompson `dW`

Writing any dense linear or convolutional weight gradient as $dW = \sum_{t=1}^{T} dY_t \phi(X)_t^\top$, Leafprop scores each token or spatial site by $s_t = \lVert dY_t \rVert_2 \lVert \phi(X)_t \rVert_2$ (using 1/16 strided channels for $D \ge 256$), reserves a small uniform probability floor $p_{\min} = \epsilon / c$ ($\epsilon = 0.05$) to guarantee strictly positive support across all tokens even under strided scoring, and allocates the remaining $(1 - \epsilon) T / c$ budget via $p_t = p_{\min} + \min(1 - p_{\min}, \alpha s_t)$ in 4 GPU-only fixed-point iterations (falling back to uniform $p_t = 1/c$ if all strided scores vanish):

$$
\widehat{dW} = \sum_{t : z_t = 1} \frac{1}{p_t}\, dY_t\, \phi(X)_t^\top, \qquad \mathbb{P}(z_t = 1) = p_t
$$

Under FP16/BF16, the inverse-probability weight is split symmetrically as $1/\sqrt{p_t}$ across both `dY_sel` and `X_sel` in FP32 before casting back, preventing `inv_p` overflow and `inf * 0` NaNs.

**Theoretical qualifications:**
- Systematic (`cumsum` + `searchsorted`) sampling preserves exact marginal inclusion probabilities $\mathbb{P}(z_t = 1) = p_t$ (so $\mathbb{E}[\widehat{dW}] = dW$ holds unconditionally in exact arithmetic), while introducing pairwise correlations between selections; independent-Bernoulli minimum-variance optimality therefore does not automatically carry over.
- Unbiased gradients ($\mathbb{E}[\widehat{dW}] = dW$) do not imply unbiased parameter updates under nonlinear adaptive optimisers such as `AdamW`, whose second-moment denominator $\sqrt{v_t}$ depends on $\mathbb{E}[\widehat{dW}^2]$.

---

## Benchmarks (RTX 4070 `sm_89`, BF16)

### Pure-PyTorch `dW` Speedup vs. cuBLAS (`M=4` deferred, zero custom kernels)

| Shape (`T=4096`, `M=4`) | Exact cuBLAS | Leafprop `8×` | Leafprop `12×` | Leafprop `16×` |
| :--- | :---: | :---: | :---: | :---: |
| `4096 × 4096` (7B square) | `9.38 ms` | `2.96 ms` (**`3.17×`**) | `2.80 ms` (**`3.35×`**) | `2.79 ms` (**`3.36×`**) |
| `11008 × 4096` (7B MLP) | `24.03 ms` | `5.81 ms` (**`4.13×`**) | `4.38 ms` (**`5.49×`**) | `3.77 ms` (**`6.38×`**) |
| `22016 × 4096` (7B `gate+up`) | `47.33 ms` | `11.38 ms` (**`4.16×`**) | `8.26 ms` (**`5.73×`**) | `6.70 ms` (**`7.07×`**) |

### Depth Robustness on Pretrained 28-Layer `Qwen/Qwen3-0.6B` (all 196 Linear layers, `T=2048`, 30 AdamW steps)

| Cut | Exact (`1×`) | `4×` | `8×` | `12×` | `16×` | `32×` | `64×` *(32 tok)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Val PPL** | 17.51 | 17.38 | **17.45** | **17.57** | 17.68 | 17.88 | 18.11 |
| **Grad Norm** | 6.69 | 7.98 | 10.07 | 11.86 | 13.41 | 18.57 | 26.32 |

---

## Validation & Reproducing

```bash
python -m unittest -v tests/test_leafprop.py
python benchmarks/bench_dw.py
python benchmarks/nanogpt_bench.py --steps 600 --cut 6
python benchmarks/cifar10_bench.py --arch mixer --epochs 8 --bs 256 --cut 4
python benchmarks/plot_benchmarks.py
```

---

## Citation & Licence

If you use this software, please cite it via [CITATION.cff](CITATION.cff). Released under the [MIT Licence](LICENSE).
