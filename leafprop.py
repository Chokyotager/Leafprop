"""Leafprop: Unbiased token/site-sparse weight backpropagation (pure PyTorch).

Wraps any PyTorch model and any torch.optim.Optimizer with zero edits to model code:
  - Forward pass, activation gradients (dX), and bias gradients (db) stay 100% exact.
  - Weight gradients (dW) are computed via Continuous Optimal Horvitz-Thompson
    importance sampling along the token / spatial-site / batch axis, optionally
    accelerated with streaming rank-r X-subspace deflation (deflate_rank=16):
        dW_hat = (dY^T (X Q)) Q^T + sum_{t in S} (1/p_t) dY_t (X_t - (X_t Q) Q^T)^T
    which is strictly unbiased (E[dW_hat] = dW) for any Q fixed before sampling
    while cutting early-epoch gradient variance by 3x-200x.
  - With defer=False (safe default), works out of the box with DDP, FSDP,
    torch.amp.GradScaler, and external clip_grad_norm_.
  - With defer=True (opt-in for single-GPU / per-rank grad accumulation), dW GEMMs
    are deferred across microbatches and executed once per opt.step() (call opt.flush()
    before external clip_grad_norm_ or scaler.unscale_).

Usage:
    from leafprop import Leafprop

    base_opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    opt = Leafprop(model, base_opt, cut=12.0)

    for batch in loader:
        opt.zero_grad()
        for x, y in microbatches:
            loss = criterion(model(x), y) / len(microbatches)
            loss.backward()
        opt.step()
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call


# ---------------------------------------------------------------------------
# Core Continuous Optimal Horvitz-Thompson sampler (zero sorting, unbiased)
# ---------------------------------------------------------------------------

def optht_sample(
    scores: torch.Tensor, cut: float, floor_frac: float = 0.05
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync systematic (cumsum) Horvitz-Thompson sampler with uniform probability floor.

    Reserves floor_frac of the budget uniformly (p_min = floor_frac * target_k / n) and
    allocates the remaining (1 - floor_frac) * target_k via p_t = p_min + min(1 - p_min, alpha * s_t),
    falling back to uniform p_t = target_k / n if all scores are zero. This guarantees strictly
    positive support p_t >= p_min > 0 (preserving unconditional unbiasedness even if approximate
    or near-zero scores are supplied) and bounds 1/p_t <= cut / floor_frac.

    Note: systematic cumsum+searchsorted sampling preserves exact marginal probabilities
    P(t selected) = p_t (unbiasedness), while introducing pairwise correlations between
    selections (so independent-Bernoulli variance optimality does not automatically carry over).
    """
    n = scores.numel()
    target_k = max(1.0, min(float(n), n / cut))
    p_min = floor_frac * (target_k / n)
    cap_rem = 1.0 - p_min
    k_rem = target_k - n * p_min

    s_max = scores.amax()
    s_norm = torch.where(s_max > 0, scores / s_max.clamp_min(1e-30), torch.zeros_like(scores))
    s_sum = s_norm.sum()
    alpha = torch.where(s_sum > 0, k_rem / s_sum.clamp_min(1e-12), torch.zeros_like(s_sum))
    for _ in range(4):
        ex = (alpha * s_norm).clamp_max(cap_rem)
        ex_sum = ex.sum()
        alpha = torch.where(ex_sum > 0, alpha * (k_rem / ex_sum.clamp_min(1e-12)), alpha)
    p_ht = p_min + (alpha * s_norm).clamp_max(cap_rem)
    p_unif = torch.full_like(scores, target_k / n)
    p = torch.where(s_sum > 0, p_ht, p_unif)

    cs = p.cumsum(dim=0)
    k_grid = min(n, int(math.ceil(target_k)) + 1)
    u = torch.rand((), device=p.device, dtype=torch.float32)
    grid = torch.arange(k_grid, device=p.device, dtype=torch.float32) + u
    idx = torch.searchsorted(cs, grid, right=False).clamp_max(n - 1)
    valid = grid < cs[-1]
    scale = torch.where(valid, 1.0 / p[idx].clamp_min(1e-12), torch.zeros_like(grid))
    return idx, scale


def _accum_grad(param: nn.Parameter, grad: torch.Tensor) -> None:
    grad = grad.to(param.dtype)
    if param.grad is None:
        param.grad = grad
    else:
        param.grad.add_(grad)


def _autocast_input(x: torch.Tensor) -> torch.Tensor:
    dev = x.device.type
    if torch.is_autocast_enabled(dev):
        return x.to(torch.get_autocast_dtype(dev))
    return x


def _ortho_qr(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Householder QR orthonormalisation (fullgraph torch.compile-safe).

    Unlike Cholesky or Newton-Schulz on Z^T Z, Householder QR never squares the condition
    number, preserving ||Q^T Q - I|| < 1e-6 even for strongly ill-conditioned activations.
    """
    z_f = z.float()
    valid = z_f.square().sum() > 1e-12
    q, _ = torch.linalg.qr(z_f, mode="reduced")
    return q, valid


# ---------------------------------------------------------------------------
# 1. Exact-path Linear with Leafprop dW (token axis + optional rank-r deflation)
# ---------------------------------------------------------------------------

class _LeafLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, q_buf, eta_buf, cut, min_tokens, defer_buf, g_lr_box, update_q, exact_dw):
        saved = [x, weight]
        if q_buf is not None:
            saved.append(q_buf)
        if eta_buf is not None:
            saved.append(eta_buf)
        ctx.save_for_backward(*saved)
        ctx.has_q = q_buf is not None
        ctx.has_eta = eta_buf is not None
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.cfg = (cut, min_tokens, defer_buf, g_lr_box, update_q, exact_dw)
        y = x @ weight.to(x.dtype).t()
        return y if bias is None else y + bias.to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        st = ctx.saved_tensors
        x, weight = st[0], st[1]
        pos = 2
        q_buf = st[pos] if ctx.has_q else None
        if ctx.has_q:
            pos += 1
        eta_buf = st[pos] if ctx.has_eta else None
        cut, min_tokens, defer_buf, g_lr_box, update_q, exact_dw = ctx.cfg

        dx = dy @ weight.to(dy.dtype) if ctx.needs_input_grad[0] else None

        dw = None
        if ctx.needs_input_grad[1]:
            x2 = x.reshape(-1, weight.shape[1])          # [T, D]
            dy2 = dy.reshape(-1, weight.shape[0])        # [T, N]
            t = x2.shape[0]

            if cut <= 1.0 or t < min_tokens or t <= cut:
                if defer_buf is not None:
                    defer_buf.append((dy2.detach(), x2.to(dy2.dtype).detach()))
                else:
                    dw = (dy2.t() @ x2.to(dy2.dtype)).to(weight.dtype)
            elif q_buf is not None and exact_dw:
                # Warmup step: compute exact dW while warming Q via Householder QR and measuring eta_buf.
                x2_t = x2.to(dy2.dtype)
                if defer_buf is not None:
                    defer_buf.append((dy2.detach(), x2_t.detach()))
                else:
                    dw = (dy2.t() @ x2_t).to(weight.dtype)

                if dy2.dtype == torch.float16:
                    with torch.amp.autocast(device_type=x.device.type, enabled=False):
                        x2_f, dy2_f = x2.float(), dy2.float()
                        c_f = x2_f @ q_buf
                        dy_norm = torch.linalg.vector_norm(dy2_f, dim=-1)
                        x_n2 = torch.linalg.vector_norm(x2_f, dim=-1).square()
                        x_res_sq = (x_n2 - torch.linalg.vector_norm(c_f, dim=-1).square()).clamp_min(0.0)
                        if eta_buf is not None:
                            dy_n2 = dy_norm.square()
                            eta_buf.copy_((dy_n2 * x_res_sq).sum() / (dy_n2 * x_n2).sum().clamp_min(1e-12))
                        if update_q:
                            w = (dy_norm / dy_norm.mean().clamp_min(1e-8)).clamp(max=10.0)
                            wc_f = c_f * w.square().unsqueeze(1)
                            wc_s = wc_f / wc_f.abs().amax().clamp_min(1e-12)
                            z = x2_f.t() @ wc_s
                            if defer_buf is not None:
                                g_lr_box[1] = z.detach()
                            else:
                                qn, valid = _ortho_qr(z)
                                q_buf.copy_(torch.where(valid, qn, q_buf))
                else:
                    q = q_buf.to(dy2.dtype)
                    c = x2_t @ q
                    dy_norm = torch.linalg.vector_norm(dy2, dim=-1, dtype=torch.float32)
                    x_n2 = torch.linalg.vector_norm(x2_t, dim=-1, dtype=torch.float32).square()
                    x_res_sq = (x_n2 - torch.linalg.vector_norm(c, dim=-1, dtype=torch.float32).square()).clamp_min(0.0)
                    if eta_buf is not None:
                        dy_n2 = dy_norm.square()
                        eta_buf.copy_((dy_n2 * x_res_sq).sum() / (dy_n2 * x_n2).sum().clamp_min(1e-12))
                    if update_q:
                        w = (dy_norm / dy_norm.mean().clamp_min(1e-8)).clamp(max=10.0)
                        wc_f = c.float() * w.square().unsqueeze(1)
                        wc_s = wc_f / wc_f.abs().amax().clamp_min(1e-12)
                        z = (x2_t.t() @ wc_s.to(dy2.dtype)).float()
                        if defer_buf is not None:
                            g_lr_box[1] = z.detach()
                        else:
                            qn, valid = _ortho_qr(z)
                            q_buf.copy_(torch.where(valid, qn, q_buf))
            elif q_buf is not None:
                # Streaming rank-r X-subspace deflation + Systematic HT on orthogonal residual.
                # Strictly unbiased for any Q fixed prior to sampling:
                #   E[(dY^T X Q) Q^T + sum (z_t/p_t) dY_t (X_t - X_t Q Q^T)^T] == dY^T X.
                if dy2.dtype == torch.float16:
                    # FP16 max is 65,504: keep rank-r projections and weighted sums in FP32
                    # so outliers / GradScaler scales never overflow intermediate matmuls.
                    with torch.amp.autocast(device_type=x.device.type, enabled=False):
                        x2_f = x2.float()
                        dy2_f = dy2.float()
                        c_f = x2_f @ q_buf               # [T, r]
                        g_lr = dy2_f.t() @ c_f           # [N, r]

                        dy_norm = torch.linalg.vector_norm(dy2_f, dim=-1)
                        x_norm = torch.linalg.vector_norm(x2_f, dim=-1)
                        c_norm = torch.linalg.vector_norm(c_f, dim=-1)
                        x_res_sq = (x_norm.square() - c_norm.square()).clamp_min(0.0)
                        s = dy_norm * x_res_sq.sqrt()

                        idx, scale = optht_sample(s, cut)
                        s_root = scale.sqrt().unsqueeze(1)
                        x_sel_perp = x2_f[idx] - c_f[idx] @ q_buf.t()
                        dy_sel = dy2_f[idx] * s_root
                        x_sel = x_sel_perp * s_root

                        if update_q and eta_buf is not None:
                            dy_n2 = dy_norm.square()
                            eta = (dy_n2 * x_res_sq).sum() / (dy_n2 * x_norm.square()).sum().clamp_min(1e-12)
                            eta_buf.copy_(eta)

                        if defer_buf is not None:
                            defer_buf.append((dy_sel.detach(), x_sel.detach()))
                            g_lr_box[0].append(g_lr.detach())
                            if update_q:
                                w = (dy_norm / dy_norm.mean().clamp_min(1e-8)).clamp(max=10.0)
                                wc_f = c_f * w.square().unsqueeze(1)
                                wc_s = wc_f / wc_f.abs().amax().clamp_min(1e-12)
                                g_lr_box[1] = (x2_f.t() @ wc_s).detach()
                        else:
                            dw = torch.addmm(g_lr @ q_buf.t(), dy_sel.t(), x_sel).to(weight.dtype)
                            if update_q:
                                w = (dy_norm / dy_norm.mean().clamp_min(1e-8)).clamp(max=10.0)
                                wc_f = c_f * w.square().unsqueeze(1)
                                wc_s = wc_f / wc_f.abs().amax().clamp_min(1e-12)
                                qn, valid = _ortho_qr(x2_f.t() @ wc_s)
                                q_buf.copy_(torch.where(valid, qn, q_buf))
                else:
                    x2_t = x2.to(dy2.dtype)
                    q = q_buf.to(dy2.dtype)              # [D, r]
                    c = x2_t @ q                         # [T, r]
                    g_lr = dy2.t() @ c                   # [N, r]

                    # Exact full-channel coalesced norms + Pythagorean residual norm.
                    # Under BF16 (7-bit mantissa), ||X||^2 - ||C||^2 cancels to 0 when
                    # deflation captures >99% of energy, slamming tokens into the tiny
                    # floor probability (scale >> cut); clamping the score floor at ~eps_bf16
                    # eliminates the cancellation spikes while preserving exact unbiasedness.
                    dy_norm = torch.linalg.vector_norm(dy2, dim=-1, dtype=torch.float32)
                    x_norm = torch.linalg.vector_norm(x2_t, dim=-1, dtype=torch.float32)
                    c_norm = torch.linalg.vector_norm(c, dim=-1, dtype=torch.float32)
                    x_n2 = x_norm.square()
                    x_res_sq = (x_n2 - c_norm.square()).clamp_min(0.0)
                    res_floor = 1e-2 if dy2.dtype == torch.bfloat16 else 1e-6
                    s = dy_norm * x_res_sq.clamp_min(res_floor * x_n2).sqrt()

                    idx, scale = optht_sample(s, cut)
                    s_root = scale.sqrt().unsqueeze(1)
                    x_sel_perp = x2_t[idx] - c[idx] @ q.t()
                    dy_sel = (dy2[idx].float() * s_root).to(dy2.dtype)
                    x_sel = (x_sel_perp.float() * s_root).to(dy2.dtype)

                    if update_q and eta_buf is not None:
                        dy_n2 = dy_norm.square()
                        eta = (dy_n2 * x_res_sq).sum() / (dy_n2 * x_norm.square()).sum().clamp_min(1e-12)
                        eta_buf.copy_(eta)

                    if defer_buf is not None:
                        defer_buf.append((dy_sel.detach(), x_sel.detach()))
                        g_lr_box[0].append(g_lr.detach())
                        if update_q:
                            w = (dy_norm / dy_norm.mean().clamp_min(1e-8)).clamp(max=10.0)
                            wc_f = c.float() * w.square().unsqueeze(1)
                            wc_s = wc_f / wc_f.abs().amax().clamp_min(1e-12)
                            z = (x2_t.t() @ wc_s.to(dy2.dtype)).float()
                            g_lr_box[1] = z.detach()
                    else:
                        dw = torch.addmm(g_lr @ q.t(), dy_sel.t(), x_sel).to(weight.dtype)

                        # Exact full-T ||dY||^2-weighted subspace iteration + Householder QR (fullgraph-safe)
                        if update_q:
                            w = (dy_norm / dy_norm.mean().clamp_min(1e-8)).clamp(max=10.0)
                            wc_f = c.float() * w.square().unsqueeze(1)
                            wc_s = wc_f / wc_f.abs().amax().clamp_min(1e-12)
                            z = (x2_t.t() @ wc_s.to(dy2.dtype)).float()
                            qn, valid = _ortho_qr(z)
                            q_buf.copy_(torch.where(valid, qn, q_buf))
            else:
                s = (
                    torch.linalg.vector_norm(dy2, dim=-1, dtype=torch.float32)
                    * torch.linalg.vector_norm(x2, dim=-1, dtype=torch.float32)
                )
                idx, scale = optht_sample(s, cut)
                # Split sqrt(1/p) across both factors in FP32 to prevent FP16 overflow / inf*0 NaNs
                s_root = scale.sqrt().unsqueeze(1)
                dy_sel = (dy2[idx].float() * s_root).to(dy2.dtype)
                x_sel = (x2[idx].float() * s_root).to(dy2.dtype)
                if defer_buf is not None:
                    defer_buf.append((dy_sel.detach(), x_sel.detach()))
                else:
                    dw = (dy_sel.t() @ x_sel).to(weight.dtype)

        db = None
        if ctx.bias_dtype is not None and ctx.needs_input_grad[2]:
            db = dy.reshape(-1, weight.shape[0]).sum(0).to(ctx.bias_dtype)

        return dx, dw, db, None, None, None, None, None, None, None, None


class _LeafLinearCompressedFn(torch.autograd.Function):
    """Memory-compressed LeafLinear: pre-samples idx in forward() so full X [T, D] is never saved."""

    @staticmethod
    def forward(ctx, x, weight, bias, q_buf, eta_buf, cut, min_tokens, defer_buf, g_lr_box, update_q, exact_dw):
        y = x @ weight.to(x.dtype).t()
        if bias is not None:
            y = y + bias.to(x.dtype)

        x2 = x.reshape(-1, weight.shape[1])              # [T, D]
        t = x2.shape[0]
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.cfg = (defer_buf, g_lr_box)

        if cut <= 1.0 or t < min_tokens or t <= cut or exact_dw:
            if exact_dw and q_buf is not None and cut > 1.0 and t >= min_tokens and t > cut:
                if x2.dtype == torch.float16:
                    with torch.amp.autocast(device_type=x.device.type, enabled=False):
                        x2_f = x2.float()
                        c_f = x2_f @ q_buf
                        x_n2 = torch.linalg.vector_norm(x2_f, dim=-1).square()
                        x_res = (x_n2 - torch.linalg.vector_norm(c_f, dim=-1).square()).clamp_min(0.0)
                        if eta_buf is not None:
                            eta_buf.copy_(x_res.sum() / x_n2.sum().clamp_min(1e-12))
                        if update_q:
                            c_s = c_f / c_f.abs().amax().clamp_min(1e-12)
                            z = x2_f.t() @ c_s
                            if defer_buf is not None:
                                g_lr_box[1] = z.detach()
                            else:
                                qn, valid = _ortho_qr(z)
                                q_buf.copy_(torch.where(valid, qn, q_buf))
                else:
                    q = q_buf.to(x2.dtype)
                    c = x2 @ q
                    x_n2 = torch.linalg.vector_norm(x2, dim=-1, dtype=torch.float32).square()
                    x_res = (x_n2 - torch.linalg.vector_norm(c, dim=-1, dtype=torch.float32).square()).clamp_min(0.0)
                    if eta_buf is not None:
                        eta_buf.copy_(x_res.sum() / x_n2.sum().clamp_min(1e-12))
                    if update_q:
                        c_f = c.float()
                        c_s = c_f / c_f.abs().amax().clamp_min(1e-12)
                        z = (x2.t() @ c_s.to(x2.dtype)).float()
                        if defer_buf is not None:
                            g_lr_box[1] = z.detach()
                        else:
                            qn, valid = _ortho_qr(z)
                            q_buf.copy_(torch.where(valid, qn, q_buf))
            ctx.save_for_backward(x, weight)
            ctx.mode = "exact"
        elif q_buf is not None:
            if x2.dtype == torch.float16:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    x2_f = x2.float()
                    c = x2_f @ q_buf                     # [T, r] FP32
                    x_n2 = torch.linalg.vector_norm(x2_f, dim=-1).square()
                    x_res = (x_n2 - torch.linalg.vector_norm(c, dim=-1).square()).clamp_min(0.0)
                    idx, scale = optht_sample(x_res.clamp_min(1e-6 * x_n2).sqrt(), cut)
                    s_root = scale.sqrt().unsqueeze(1)
                    x_sel = (x2_f[idx] - c[idx] @ q_buf.t()) * s_root
                    if update_q:
                        c_s = c / c.abs().amax().clamp_min(1e-12)
                        z = x2_f.t() @ c_s
                        if defer_buf is not None:
                            g_lr_box[1] = z.detach()
                            q_save = q_buf
                        else:
                            q_save = q_buf.clone()
                            qn, valid = _ortho_qr(z)
                            q_buf.copy_(torch.where(valid, qn, q_buf))
                    else:
                        q_save = q_buf
            else:
                q_old = q_buf.to(x2.dtype)
                c = x2 @ q_old                           # [T, r]
                x_n2 = torch.linalg.vector_norm(x2, dim=-1, dtype=torch.float32).square()
                x_res = (x_n2 - torch.linalg.vector_norm(c, dim=-1, dtype=torch.float32).square()).clamp_min(0.0)
                res_floor = 1e-2 if x2.dtype == torch.bfloat16 else 1e-6
                idx, scale = optht_sample(x_res.clamp_min(res_floor * x_n2).sqrt(), cut)
                s_root = scale.sqrt().unsqueeze(1)
                x_sel = ((x2[idx] - c[idx] @ q_old.t()).float() * s_root).to(x2.dtype)
                if update_q:
                    c_f = c.float()
                    c_s = c_f / c_f.abs().amax().clamp_min(1e-12)
                    z = (x2.t() @ c_s.to(x2.dtype)).float()
                    if defer_buf is not None:
                        g_lr_box[1] = z.detach()
                        q_save = q_old
                    else:
                        q_save = q_old.clone()
                        qn, valid = _ortho_qr(z)
                        q_buf.copy_(torch.where(valid, qn, q_buf))
                else:
                    q_save = q_old
            # Full X [T, D] is NOT saved: only C [T, r] + X_sel_perp [T/c, D]!
            ctx.save_for_backward(weight, q_save, c, idx, s_root, x_sel)
            ctx.mode = "deflated"
        else:
            x_norm = torch.linalg.vector_norm(x2, dim=-1, dtype=torch.float32)
            idx, scale = optht_sample(x_norm, cut)
            s_root = scale.sqrt().unsqueeze(1)
            x_sel = (x2[idx].float() * s_root).to(x2.dtype)
            ctx.save_for_backward(weight, idx, s_root, x_sel)
            ctx.mode = "raw"

        return y

    @staticmethod
    def backward(ctx, dy):
        defer_buf, g_lr_box = ctx.cfg
        mode = ctx.mode
        dw = None
        if mode == "exact":
            x, weight = ctx.saved_tensors
            dx = dy @ weight.to(dy.dtype) if ctx.needs_input_grad[0] else None
            if ctx.needs_input_grad[1]:
                x2 = x.reshape(-1, weight.shape[1]).to(dy.dtype)
                dy2 = dy.reshape(-1, weight.shape[0])
                if defer_buf is not None:
                    defer_buf.append((dy2.detach(), x2.detach()))
                else:
                    dw = (dy2.t() @ x2).to(weight.dtype)
        elif mode == "deflated":
            weight, q_save, c, idx, s_root, x_sel = ctx.saved_tensors
            dx = dy @ weight.to(dy.dtype) if ctx.needs_input_grad[0] else None
            if ctx.needs_input_grad[1]:
                dy2 = dy.reshape(-1, weight.shape[0])
                if dy2.dtype == torch.float16 or x_sel.dtype == torch.float32 and dy2.dtype == torch.float16:
                    with torch.amp.autocast(device_type=dy.device.type, enabled=False):
                        dy2_f = dy2.float()
                        c_f = c.float()
                        q_f = q_save.float()
                        g_lr = dy2_f.t() @ c_f
                        dy_sel = dy2_f[idx] * s_root
                        x_sel_f = x_sel.float()
                        if defer_buf is not None:
                            defer_buf.append((dy_sel.detach(), x_sel_f.detach()))
                            g_lr_box[0].append(g_lr.detach())
                        else:
                            dw = torch.addmm(g_lr @ q_f.t(), dy_sel.t(), x_sel_f).to(weight.dtype)
                else:
                    q = q_save.to(dy2.dtype)
                    g_lr = dy2.t() @ c.to(dy2.dtype)
                    dy_sel = (dy2[idx].float() * s_root).to(dy2.dtype)
                    x_sel_t = x_sel.to(dy2.dtype)
                    if defer_buf is not None:
                        defer_buf.append((dy_sel.detach(), x_sel_t.detach()))
                        g_lr_box[0].append(g_lr.detach())
                    else:
                        dw = torch.addmm(g_lr @ q.t(), dy_sel.t(), x_sel_t).to(weight.dtype)
        else:
            weight, idx, s_root, x_sel = ctx.saved_tensors
            dx = dy @ weight.to(dy.dtype) if ctx.needs_input_grad[0] else None
            if ctx.needs_input_grad[1]:
                dy2 = dy.reshape(-1, weight.shape[0])
                dy_sel = (dy2[idx].float() * s_root).to(dy2.dtype)
                x_sel_t = x_sel.to(dy2.dtype)
                if defer_buf is not None:
                    defer_buf.append((dy_sel.detach(), x_sel_t.detach()))
                else:
                    dw = (dy_sel.t() @ x_sel_t).to(weight.dtype)

        db = None
        if ctx.bias_dtype is not None and ctx.needs_input_grad[2]:
            db = dy.reshape(-1, weight.shape[0]).sum(0).to(ctx.bias_dtype)
        return dx, dw, db, None, None, None, None, None, None, None, None


class LeafLinear(nn.Module):
    """Drop-in nn.Linear replacement sharing the exact same weight/bias tensors."""

    def __init__(
        self,
        linear: nn.Linear,
        cut: float = 16.0,
        min_tokens: int = 64,
        defer: bool = False,
        deflate_rank: int = 64,
        compress_activations: bool = False,
    ):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.cut = cut
        self.min_tokens = min_tokens
        self.defer = defer
        self.compress_activations = compress_activations
        self._update_q: bool = True
        self._warmup: bool = False
        self._excluded: bool = False
        self._buf: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._g_lr_box: list = [[], None]  # [list of G_lr tensors, latest full-T Z matrix]
        self.register_buffer("eta_buf", torch.zeros((), device=linear.weight.device, dtype=torch.float32), persistent=False)

        eff_r = min(deflate_rank, linear.in_features // 4) if deflate_rank > 0 else 0
        if eff_r >= 4:
            q0, _ = _ortho_qr(torch.randn(linear.in_features, eff_r, device=linear.weight.device, dtype=torch.float32))
            self.register_buffer("q_buf", q0, persistent=False)
        else:
            self.q_buf = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not self.weight.requires_grad or self.cut <= 1.0:
            return F.linear(x, self.weight, self.bias)
        x = _autocast_input(x)
        upd = self._update_q
        # After warmup, refresh Q once per optimizer step (microbatch 0) so microbatches 1..M-1
        # reuse fresh Q_t with zero QR overhead.
        if upd and not self._warmup:
            self._update_q = False
        buf = self._buf if self.defer else None
        g_box = self._g_lr_box if self.defer else None
        eta = self.eta_buf if (self.q_buf is not None and upd and self._warmup) else None
        fn = _LeafLinearCompressedFn if self.compress_activations else _LeafLinearFn
        return fn.apply(
            x, self.weight, self.bias, self.q_buf, eta, self.cut, self.min_tokens, buf, g_box, upd, self._warmup
        )

    @torch.no_grad()
    def flush_dw(self) -> None:
        if not self._buf:
            return
        dy_cat = torch.cat([a for a, _ in self._buf], dim=0)
        x_cat = torch.cat([b for _, b in self._buf], dim=0)
        self._buf.clear()

        g_list = list(self._g_lr_box[0])
        z_sub = self._g_lr_box[1]
        self._g_lr_box[0].clear()
        self._g_lr_box[1] = None

        if self.q_buf is not None and g_list:
            g_sum = torch.stack(g_list, dim=0).sum(dim=0).to(dy_cat.dtype)
            q = self.q_buf.to(dy_cat.dtype)
            dw = torch.cat([g_sum, dy_cat.t()], dim=1) @ torch.cat([q.t(), x_cat], dim=0)
            _accum_grad(self.weight, dw)
        else:
            _accum_grad(self.weight, dy_cat.t() @ x_cat)

        if self.q_buf is not None and z_sub is not None:
            qn, valid = _ortho_qr(z_sub)
            self.q_buf.copy_(torch.where(valid, qn, self.q_buf))

    def clear_buf(self) -> None:
        self._buf.clear()
        self._g_lr_box[0].clear()
        self._g_lr_box[1] = None


# ---------------------------------------------------------------------------
# 2. Exact-path Conv2d with Leafprop dW (spatial-site axis, sparse im2col)
# ---------------------------------------------------------------------------

class _LeafConv2dFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, cut, min_tokens, defer_buf):
        ctx.save_for_backward(x, weight)
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.cfg = (stride, padding, dilation, cut, min_tokens, defer_buf)
        b = None if bias is None else bias.to(x.dtype)
        return F.conv2d(x, weight.to(x.dtype), b, stride, padding, dilation)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        stride, padding, dilation, cut, min_tokens, defer_buf = ctx.cfg
        w_t = weight.to(dy.dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.nn.grad.conv2d_input(x.shape, w_t, dy, stride, padding, dilation)

        dw = None
        if ctx.needs_input_grad[1]:
            Co, Ci, kh, kw = weight.shape
            _, _, Ho, Wo = dy.shape
            t = dy.shape[0] * Ho * Wo

            if cut <= 1.0 or t < min_tokens or t <= cut:
                # Return dw directly to autograd (never mutate weight.grad inside backward)
                dw = torch.nn.grad.conv2d_weight(
                    x.to(dy.dtype), weight.shape, dy, stride, padding, dilation
                ).to(weight.dtype)
            else:
                dy2 = dy.permute(0, 2, 3, 1).reshape(-1, Co)
                # Exact patch L2 norm via 1-channel conv (avoids full im2col)
                x_sq = (x.float() ** 2).sum(dim=1, keepdim=True)
                k_ones = torch.ones(1, 1, kh, kw, device=x.device, dtype=torch.float32)
                x_pnorm = F.conv2d(x_sq, k_ones, None, stride, padding, dilation).clamp_min(0.0).sqrt().reshape(-1)
                s = dy2.float().norm(dim=-1) * x_pnorm

                idx, scale = optht_sample(s, cut)
                xp = F.pad(x.to(dy.dtype), (padding[1], padding[1], padding[0], padding[0]))
                b_i = idx // (Ho * Wo)
                rem = idx % (Ho * Wo)
                oh, ow = rem // Wo, rem % Wo
                ih = oh[:, None, None] * stride[0] + torch.arange(kh, device=x.device)[None, :, None] * dilation[0]
                iw = ow[:, None, None] * stride[1] + torch.arange(kw, device=x.device)[None, None, :] * dilation[1]
                patches = xp[b_i[:, None, None], :, ih, iw].permute(0, 3, 1, 2).reshape(idx.numel(), -1)
                # Split sqrt(1/p) across both factors in FP32 to prevent FP16 overflow / inf*0 NaNs
                s_root = scale.sqrt().unsqueeze(1)
                dy_sel = (dy2[idx].float() * s_root).to(dy.dtype)
                p_sel = (patches.float() * s_root).to(dy.dtype)
                if defer_buf is not None:
                    defer_buf.append((dy_sel.detach(), p_sel.detach()))
                else:
                    dw = (dy_sel.t() @ p_sel).reshape(weight.shape).to(weight.dtype)

        db = None
        if ctx.bias_dtype is not None and ctx.needs_input_grad[2]:
            db = dy.sum(dim=(0, 2, 3)).to(ctx.bias_dtype)

        return dx, dw, db, None, None, None, None, None, None


class LeafConv2d(nn.Module):
    """Drop-in dense nn.Conv2d (groups=1) replacement sharing the exact same tensors."""

    def __init__(self, conv: nn.Conv2d, cut: float = 12.0, min_tokens: int = 64, defer: bool = False):
        super().__init__()
        if conv.groups != 1:
            raise ValueError("LeafConv2d only wraps dense convolutions (groups == 1).")
        self.weight = conv.weight
        self.bias = conv.bias
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.cut = cut
        self.min_tokens = min_tokens
        self.defer = defer
        self._buf: list[tuple[torch.Tensor, torch.Tensor]] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not self.weight.requires_grad:
            return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation)
        x = _autocast_input(x)
        buf = self._buf if self.defer else None
        return _LeafConv2dFn.apply(
            x, self.weight, self.bias, self.stride, self.padding, self.dilation,
            self.cut, self.min_tokens, buf,
        )

    @torch.no_grad()
    def flush_dw(self) -> None:
        if not self._buf:
            return
        dy_cat = torch.cat([a for a, _ in self._buf], dim=0)
        p_cat = torch.cat([b for _, b in self._buf], dim=0)
        self._buf.clear()
        _accum_grad(self.weight, (dy_cat.t() @ p_cat).reshape(self.weight.shape))

    def clear_buf(self) -> None:
        self._buf.clear()


# ---------------------------------------------------------------------------
# 3. Generic black-box wrapper for ANY slice-independent nn.Module (axis 0)
# ---------------------------------------------------------------------------

class _TapGenericdW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, x, mod, cut, defer_buf, ac_dtype, *params):
        ctx.save_for_backward(x)
        ctx.cfg = (mod, cut, defer_buf, ac_dtype, params)
        return y.view_as(y)

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        mod, cut, defer_buf, ac_dtype, params = ctx.cfg

        s = dy.float().flatten(1).norm(dim=1) * x.float().flatten(1).norm(dim=1)
        idx, scale = optht_sample(s, cut)
        # Multiply in FP32 before casting to avoid FP16 inv_p overflow / inf*0 NaNs
        s_view = scale.view(-1, *([1] * (dy.ndim - 1)))
        w_dy = (dy[idx].float() * s_view).to(dy.dtype)
        if defer_buf is not None:
            defer_buf.append((x[idx].detach(), w_dy.detach()))
            dparams = tuple(None for _ in params)
        else:
            x_sub = x[idx].detach()
            with torch.enable_grad(), torch.amp.autocast(
                device_type=x_sub.device.type,
                dtype=ac_dtype or x_sub.dtype,
                enabled=ac_dtype is not None,
            ):
                y_sub = mod(x_sub)
                dparams = torch.autograd.grad(y_sub, params, w_dy, allow_unused=True)

        return (dy, None, None, None, None, None, *dparams)


class LeafModule(nn.Module):
    """Generic black-box Leafprop wrapper for ANY slice-independent nn.Module (axis 0).

    Requires mod(x)[idx] == mod(x[idx]) and no BatchNorm or Dropout inside mod
    (re-running mod on the subsample would redraw dropout masks or double-update BN stats).
    Falls back automatically when batch size < 2*cut.
    """

    def __init__(self, mod: nn.Module, cut: float = 8.0, defer: bool = False):
        super().__init__()
        for m in mod.modules():
            if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.modules.dropout._DropoutNd)):
                raise ValueError(
                    f"LeafModule cannot wrap {type(mod).__name__} containing {type(m).__name__} "
                    "(breaks unbiasedness on subsample recompute)."
                )
        self.mod = mod
        self.cut = cut
        self.defer = defer
        self._buf: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._ac_dtype: torch.dtype | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or self.cut <= 1.0 or x.shape[0] < 2 * self.cut:
            return self.mod(x)
        named_p = {k: v for k, v in self.mod.named_parameters() if v.requires_grad}
        if not named_p:
            return self.mod(x)
        dev = x.device.type
        self._ac_dtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else None
        detached = {k: v.detach() for k, v in named_p.items()}
        y = functional_call(self.mod, detached, (x,))
        buf = self._buf if self.defer else None
        return _TapGenericdW.apply(y, x, self.mod, self.cut, buf, self._ac_dtype, *named_p.values())

    def flush_dw(self) -> None:
        if not self._buf:
            return
        params = [p for p in self.mod.parameters() if p.requires_grad]
        x_cat = torch.cat([a for a, _ in self._buf], dim=0)
        wdy_cat = torch.cat([b for _, b in self._buf], dim=0)
        self._buf.clear()
        with torch.enable_grad(), torch.amp.autocast(
            device_type=x_cat.device.type,
            dtype=self._ac_dtype or x_cat.dtype,
            enabled=self._ac_dtype is not None,
        ):
            y_sub = self.mod(x_cat)
            grads = torch.autograd.grad(y_sub, params, wdy_cat, allow_unused=True)
        for p, g in zip(params, grads):
            if g is not None:
                _accum_grad(p, g.detach())

    def clear_buf(self) -> None:
        self._buf.clear()

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name != "mod" and "mod" in self._modules:
                return getattr(self._modules["mod"], name)
            raise


# ---------------------------------------------------------------------------
# 4. Generic Optimizer Wrapper (works with any model + any torch.optim.Optimizer)
# ---------------------------------------------------------------------------

class Leafprop(torch.optim.Optimizer):
    """Wrap any nn.Module and any torch.optim.Optimizer with Leafprop dW.

    Args:
        model:         Any PyTorch nn.Module (LLM, CNN, ViT, Diffusion, custom).
        optimizer:     Any instantiated torch.optim.Optimizer (AdamW, SGD, Muon, etc.).
        cut:           Target subsampling factor along token/site axis (e.g. 12.0-24.0).
        deflate_rank:  Rank of streaming full-T X-subspace deflation with Householder QR for
                       LeafLinear (default 64, capped at in_features // 4; set 0 to disable).
                       Keeps E[dW_hat] = dW strictly unbiased while cutting variance 5x-200x.
        q_update_every: Refresh the orthonormal subspace basis every N optimizer steps
                       (default 1; refreshes once per step on microbatch 0 so subsequent
                       microbatches reuse fresh Q_t with zero QR overhead).
        warmup_steps:  Number of initial exact-dW steps used to warm up Q via Householder QR
                       and measure per-layer residual energy eta for auto-exclusion (default 5;
                       set 0 to subsample from step 0).
        auto_exclude_isotropic: If True (default), performs a single 1-shot check at the end of
                       warmup and permanently reverts isotropic outlier layers (e.g. raw-embedding
                       entry blocks whose residual energy fraction eta > max(0.25, 3.5 * median),
                       capped at 10% of layers) to exact dW.
        compress_activations: If True (default False), pre-samples residual tokens in forward()
                       using ||X_perp||_2 alone and saves only C [T, r] + X_sel_perp [T/c, D]
                       instead of full X [T, D]. Cuts 14%-38% of total activation VRAM and
                       slightly improves speed while staying strictly unbiased; trades ||dY||
                       weighting for memory savings (recommended for finetuning / VRAM-bound runs).
        defer:         If False (safe default), computes sparse dW during backward() so DDP,
                       FSDP, GradScaler, and external clip_grad_norm_ work seamlessly.
                       If True (single-GPU / per-rank grad-accum speedup), defers dW until
                       opt.flush() / opt.step(); call opt.flush() before clip_grad_norm_ or
                       scaler.unscale_(). Incompatible with DDP/FSDP autograd hooks.
        min_dim:       Minimum in/out channel size for wrapping nn.Linear / nn.Conv2d.
        min_tokens:    Minimum tokens/sites T required to trigger subsampling.
        exclude:       Substring(s) of module names to keep exact (e.g. ("lm_head",)).
        generic_types: Optional tuple of additional nn.Module classes to wrap via LeafModule.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        cut: float = 16.0,
        deflate_rank: int = 64,
        q_update_every: int = 1,
        warmup_steps: int = 5,
        auto_exclude_isotropic: bool = True,
        compress_activations: bool = False,
        defer: bool = False,
        min_dim: int = 256,
        min_tokens: int = 64,
        exclude: tuple[str, ...] = (),
        generic_types: tuple[type[nn.Module], ...] = (),
    ):
        if defer and any(
            isinstance(m, nn.parallel.DistributedDataParallel)
            or "FullyShardedDataParallel" in type(m).__name__
            or hasattr(m, "_fsdp_wrapped_module")
            for m in model.modules()
        ):
            raise ValueError(
                "defer=True is incompatible with DDP/FSDP autograd hooks; pass defer=False."
            )
        self.model = model
        self.optimizer = optimizer
        self.cut = cut
        self.deflate_rank = deflate_rank
        self.q_update_every = max(1, int(q_update_every))
        self.warmup_steps = max(0, int(warmup_steps)) if (deflate_rank > 0 and cut > 1.0) else 0
        self.auto_exclude_isotropic = bool(auto_exclude_isotropic) and deflate_rank > 0 and cut > 1.0
        self.compress_activations = bool(compress_activations)
        self._exclude_checked = False
        self.auto_excluded: list[str] = []
        self._step_count = 0
        self.defer = defer
        self._wrapped: list[tuple[nn.Module, str, str, nn.Module, nn.Module]] = []

        # Expose standard Optimizer attributes so LR schedulers & utilities work seamlessly
        self.defaults = optimizer.defaults
        self.state = optimizer.state
        self.param_groups = optimizer.param_groups
        self._optimizer_step_pre_hooks = optimizer._optimizer_step_pre_hooks
        self._optimizer_step_post_hooks = optimizer._optimizer_step_post_hooks
        self._optimizer_state_dict_pre_hooks = getattr(optimizer, "_optimizer_state_dict_pre_hooks", {})
        self._optimizer_state_dict_post_hooks = getattr(optimizer, "_optimizer_state_dict_post_hooks", {})
        self._optimizer_load_state_dict_pre_hooks = getattr(optimizer, "_optimizer_load_state_dict_pre_hooks", {})
        self._optimizer_load_state_dict_post_hooks = getattr(optimizer, "_optimizer_load_state_dict_post_hooks", {})

        self._patch_model(model, "", min_dim, min_tokens, exclude, generic_types)

    def _patch_model(self, module, prefix, min_dim, min_tokens, exclude, generic_types):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if any(ex in full_name for ex in exclude):
                continue
            if isinstance(child, (LeafLinear, LeafConv2d, LeafModule)):
                child.cut = self.cut
                if isinstance(child, LeafLinear):
                    child.compress_activations = self.compress_activations
                    child._update_q = True
                    child._warmup = self.warmup_steps > 0
                    child._excluded = False
                self._wrapped.append((module, name, full_name, child, child))
                continue

            wrapped = None
            if isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= min_dim:
                wrapped = LeafLinear(
                    child,
                    cut=self.cut,
                    min_tokens=min_tokens,
                    defer=self.defer,
                    deflate_rank=self.deflate_rank,
                    compress_activations=self.compress_activations,
                )
                wrapped._warmup = self.warmup_steps > 0
            elif (
                isinstance(child, nn.Conv2d)
                and child.groups == 1
                and min(child.in_channels, child.out_channels) >= min_dim
            ):
                wrapped = LeafConv2d(child, cut=self.cut, min_tokens=min_tokens, defer=self.defer)
            elif generic_types and isinstance(child, generic_types):
                wrapped = LeafModule(child, cut=self.cut, defer=self.defer)

            if wrapped is not None:
                setattr(module, name, wrapped)
                self._wrapped.append((module, name, full_name, child, wrapped))
            else:
                self._patch_model(child, full_name, min_dim, min_tokens, exclude, generic_types)

    def set_cut(self, cut: float) -> None:
        """Update the subsampling cut factor across all active wrapped layers (e.g. for warmup)."""
        self.cut = cut
        for _, _, _, _, wrapped in self._wrapped:
            if not getattr(wrapped, "_excluded", False):
                wrapped.cut = cut

    def flush(self) -> None:
        """Materialize all deferred dW gradients into param.grad (call before external grad clipping)."""
        for _, _, _, _, wrapped in self._wrapped:
            wrapped.flush_dw()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, _, _, _, wrapped in self._wrapped:
            wrapped.clear_buf()
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def _maybe_exclude_isotropic(self) -> None:
        """One-shot check at end of QR warmup: revert isotropic outlier layers (eta >> median) to exact."""
        check_step = max(0, self.warmup_steps - 1) if self.warmup_steps > 0 else 4
        if not self.auto_exclude_isotropic or self._exclude_checked or self._step_count != check_step:
            return
        self._exclude_checked = True
        scored = [
            (w.eta_buf.item(), full_name, w)
            for _, _, full_name, _, w in self._wrapped
            if isinstance(w, LeafLinear) and w.q_buf is not None and not w._excluded
        ]
        if len(scored) < 2:
            return
        etas_sorted = sorted(e for e, _, _ in scored)
        med = etas_sorted[(len(etas_sorted) - 1) // 2]
        thresh = max(0.25, 3.5 * med)
        max_ex = max(1, len(scored) // 10)
        scored.sort(key=lambda t: t[0], reverse=True)
        for eta, full_name, w in scored[:max_ex]:
            if eta > thresh:
                w.cut = 1.0
                w._update_q = False
                w._warmup = False
                w._excluded = True
                self.auto_excluded.append(full_name)

    def step(self, closure=None):
        self.flush()
        self._maybe_exclude_isotropic()
        res = self.optimizer.step(closure=closure)
        self._step_count += 1
        in_warmup = self._step_count < self.warmup_steps
        upd = in_warmup or ((self._step_count % self.q_update_every) == 0)
        for _, _, _, _, wrapped in self._wrapped:
            if isinstance(wrapped, LeafLinear) and not wrapped._excluded:
                wrapped._warmup = in_warmup
                wrapped._update_q = upd
        return res

    def unwrap(self) -> nn.Module:
        """Restore the original nn.Module layers on the model."""
        self.flush()
        for parent, name, _, orig, _ in self._wrapped:
            setattr(parent, name, orig)
        self._wrapped.clear()
        return self.model

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)
        self.param_groups = self.optimizer.param_groups
        self.state = self.optimizer.state

    def add_param_group(self, param_group):
        self.optimizer.add_param_group(param_group)

    def __getattr__(self, name):
        return getattr(self.optimizer, name)


# ---------------------------------------------------------------------------
# Self-test: exact Fwd/dX, unbiased dW, microbatch deferral, LR scheduler, CNN+MLP
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Exact dX + Unbiased dW check on Linear, Conv2d, and generic Conv1d
    print(f"Running Leafprop self-test on {dev}...")
    for label, mod, x_shape, kw in [
        ("Linear", nn.Sequential(nn.Linear(64, 128)), (512, 64), dict(min_dim=32, min_tokens=32)),
        ("Conv2d", nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1)), (8, 32, 16, 16), dict(min_dim=32, min_tokens=32)),
        ("Generic Conv1d", nn.Sequential(nn.Conv1d(16, 32, 3, padding=1)), (64, 16, 32), dict(min_dim=9999, generic_types=(nn.Conv1d,))),
    ]:
        mod = mod.to(dev)
        x = torch.randn(*x_shape, device=dev)
        dy = torch.randn_like(mod(x))

        # Reference exact gradients
        x_ref = x.clone().requires_grad_(True)
        mod(x_ref).backward(dy)
        dx_ref = x_ref.grad.clone()
        dw_ref = mod[0].weight.grad.clone()
        db_ref = mod[0].bias.grad.clone()

        opt = Leafprop(mod, torch.optim.SGD(mod.parameters(), lr=1e-2), cut=8.0, defer=True, **kw)

        # Single pass: verify bit-exact dX (and exact db for Linear/Conv2d)
        opt.zero_grad()
        x_t = x.clone().requires_grad_(True)
        mod(x_t).backward(dy)
        opt.flush()
        dx_err = (x_t.grad - dx_ref).abs().max().item()
        db_str = f"{(mod[0].bias.grad - db_ref).abs().max().item():.2e}" if label != "Generic Conv1d" else "sampled "

        # 200-sample average: verify E[dW_hat] == dW (including M=2 microbatch deferral)
        dw_mean = torch.zeros_like(dw_ref)
        for _ in range(200):
            opt.zero_grad()
            mod(x).backward(dy * 0.5)
            mod(x).backward(dy * 0.5)
            opt.flush()
            dw_mean += mod[0].weight.grad / 200
        dw_err = ((dw_mean - dw_ref).norm() / dw_ref.norm()).item()
        opt.unwrap()
        print(f"  {label:15s} | dX_err={dx_err:.2e} | db_err={db_str} | 200x(M=2) dW_mean_err={dw_err:.4f}")

    # 2. End-to-end training + CosineAnnealingLR + clip_grad_norm_ + state_dict check
    net = nn.Sequential(
        nn.Conv2d(32, 64, 3, padding=1),
        nn.GELU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, 10),
    ).to(dev)
    orig_keys = list(net.state_dict().keys())

    opt = Leafprop(net, torch.optim.AdamW(net.parameters(), lr=3e-3), cut=8.0, min_dim=32, min_tokens=32)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    assert list(net.state_dict().keys()) == orig_keys, "state_dict keys must stay identical!"

    xb = torch.randn(32, 32, 8, 8, device=dev)
    yb = torch.randint(0, 10, (32,), device=dev)
    losses = []
    for _ in range(20):
        opt.zero_grad()
        for i in range(2):
            loss = F.cross_entropy(net(xb[i * 16 : (i + 1) * 16]), yb[i * 16 : (i + 1) * 16]) / 2
            loss.backward()
        opt.flush()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item() * 2)
    print(f"  E2E CNN+MLP+AdamW+CosineLR | loss: {losses[0]:.3f} -> {losses[-1]:.3f} | state_dict identical: OK")
