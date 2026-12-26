"""Generate crisp publication-style SVG benchmark figure from saved JSON traces.

Zero external dependencies (pure Python standard library). Reads:
  - runs/nanogpt_trace.json
  - runs/cifar10_trace.json
  - runs/dw_bench.json  (optional)
and writes docs/leafprop_benchmarks.svg.

Usage:
    python benchmarks/plot_benchmarks.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path


COL_EXACT = "#475569"   # slate
COL_LP = "#2563eb"      # royal blue
COL_GRID = "#e2e8f0"
COL_AXIS = "#334155"
COL_TEXT = "#0f172a"
COL_MUTED = "#64748b"


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = max(hi - lo, 1e-9)
    raw = span / max(1, n - 1)
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * mag
        if span / step <= n + 0.5:
            break
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + 1e-9 * step:
        if v >= lo - 1e-9 * step:
            ticks.append(round(v, 6))
        v += step
    return ticks


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _line_panel(
    x0: float, y0: float, w: float, h: float,
    title: str, xlabel: str, ylabel: str,
    ex_pts: list[tuple[float, float]],
    lp_pts: list[tuple[float, float]],
    lp_label: str,
    badge: str | None = None,
    legend_loc: str = "tr",
    ex_band: list[tuple[float, float, float]] | None = None,
    lp_band: list[tuple[float, float, float]] | None = None,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 54, 18, 36, 44
    px, py, pw, ph = x0 + pad_l, y0 + pad_t, w - pad_l - pad_r, h - pad_t - pad_b

    all_x = [p[0] for p in ex_pts + lp_pts]
    all_y = [p[1] for p in ex_pts + lp_pts]
    if ex_band:
        all_y.extend([b[1] for b in ex_band] + [b[2] for b in ex_band])
    if lp_band:
        all_y.extend([b[1] for b in lp_band] + [b[2] for b in lp_band])
    xmin, xmax = 0.0, max(all_x) * 1.03
    ymin_raw, ymax_raw = min(all_y), max(all_y)
    yspan = max(ymax_raw - ymin_raw, 1e-6)
    ymin = ymin_raw - 0.07 * yspan
    ymax = ymax_raw + 0.08 * yspan

    def sx(v: float) -> float:
        return px + (v - xmin) / max(xmax - xmin, 1e-9) * pw

    def sy(v: float) -> float:
        return py + ph - (v - ymin) / max(ymax - ymin, 1e-9) * ph

    out = []
    # Panel frame
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'<text x="{x0 + 14}" y="{y0 + 23}" font-size="12" font-weight="600" fill="{COL_TEXT}">{title}</text>')

    if badge:
        bw = len(badge) * 6.2 + 16
        bx = x0 + w - bw - 12
        out.append(f'<rect x="{bx:.1f}" y="{y0 + 9}" width="{bw:.1f}" height="20" rx="10" fill="#dbeafe"/>')
        out.append(f'<text x="{bx + bw / 2:.1f}" y="{y0 + 22.5}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1d4ed8">{badge}</text>')

    # Gridlines & ticks
    for tv in _nice_ticks(ymin, ymax, 5):
        yy = sy(tv)
        if py - 2 <= yy <= py + ph + 2:
            out.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
            out.append(f'<text x="{px - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{COL_MUTED}">{_fmt(tv)}</text>')
    for tv in _nice_ticks(xmin, xmax, 5):
        xx = sx(tv)
        if px - 2 <= xx <= px + pw + 2:
            out.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{COL_GRID}" stroke-width="1"/>')
            out.append(f'<text x="{xx:.1f}" y="{py + ph + 15}" text-anchor="middle" font-size="10" fill="{COL_MUTED}">{_fmt(tv)}</text>')

    # Axes
    out.append(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    out.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}" stroke="{COL_AXIS}" stroke-width="1.2"/>')
    out.append(f'<text x="{px + pw / 2:.1f}" y="{y0 + h - 9}" text-anchor="middle" font-size="11" fill="{COL_AXIS}">{xlabel}</text>')
    out.append(
        f'<text x="{x0 + 15}" y="{py + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="{COL_AXIS}" '
        f'transform="rotate(-90 {x0 + 15} {py + ph / 2:.1f})">{ylabel}</text>'
    )

    # Shaded min-max range bands + crisp vertical whisker ticks (behind polylines)
    for band, fill_col, stroke_col, op in [
        (ex_band, "#cbd5e1", COL_EXACT, "0.45"),
        (lp_band, "#93c5fd", COL_LP, "0.38"),
    ]:
        if band:
            pts = [(sx(x), sy(hi)) for x, _, hi in band] + [(sx(x), sy(lo)) for x, lo, _ in reversed(band)]
            d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
            out.append(f'<path d="{d}" fill="{fill_col}" fill-opacity="{op}" stroke="none"/>')
            for x, lo, hi in band:
                xx, y_lo, y_hi = sx(x), sy(lo), sy(hi)
                out.append(f'<line x1="{xx:.1f}" y1="{y_lo:.1f}" x2="{xx:.1f}" y2="{y_hi:.1f}" stroke="{stroke_col}" stroke-width="1" stroke-opacity="0.55"/>')

    # Polylines + markers
    ex_d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in ex_pts)
    lp_d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in lp_pts)
    out.append(f'<polyline fill="none" stroke="{COL_EXACT}" stroke-width="2.1" stroke-dasharray="5,3" points="{ex_d}"/>')
    out.append(f'<polyline fill="none" stroke="{COL_LP}" stroke-width="2.4" points="{lp_d}"/>')
    for x, y in ex_pts:
        out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.3" fill="{COL_EXACT}"/>')
    for x, y in lp_pts:
        out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.6" fill="{COL_LP}"/>')

    # Legend
    leg_w = max(142, int(len(lp_label) * 6.2 + 44))
    lx = px + pw - leg_w - 6 if legend_loc.endswith("r") else px + 10
    ly = py + 8 if legend_loc.startswith("t") else py + ph - 46
    out.append(f'<rect x="{lx}" y="{ly}" width="{leg_w}" height="38" rx="5" fill="#ffffff" fill-opacity="0.92" stroke="#e2e8f0"/>')
    out.append(f'<line x1="{lx + 8}" y1="{ly + 13}" x2="{lx + 26}" y2="{ly + 13}" stroke="{COL_EXACT}" stroke-width="2.1" stroke-dasharray="5,3"/>')
    out.append(f'<text x="{lx + 32}" y="{ly + 16.5}" font-size="10.5" fill="{COL_TEXT}">Exact AdamW</text>')
    out.append(f'<line x1="{lx + 8}" y1="{ly + 28}" x2="{lx + 26}" y2="{ly + 28}" stroke="{COL_LP}" stroke-width="2.4"/>')
    out.append(f'<text x="{lx + 32}" y="{ly + 31.5}" font-size="10.5" fill="{COL_TEXT}">{lp_label}</text>')

    return "\n".join(out)


def _bar_panel(x0: float, y0: float, w: float, h: float, dw_rows: list[dict], gpu: str, rank: int = 16) -> str:
    pad_l, pad_r, pad_t, pad_b = 148, 44, 38, 34
    px, py, pw, ph = x0 + pad_l, y0 + pad_t, w - pad_l - pad_r, h - pad_t - pad_b
    has_24 = "sp24" in dw_rows[0]
    cols = (
        [("#93c5fd", "sp12", "12x cut"), ("#3b82f6", "sp16", "16x cut"), ("#1d4ed8", "sp24", "24x cut")]
        if has_24
        else [("#93c5fd", "sp8", "8x cut"), ("#3b82f6", "sp12", "12x cut"), ("#1d4ed8", "sp16", "16x cut")]
    )
    max_sp = max(r[cols[-1][1]] for r in dw_rows) * 1.15

    short_gpu = gpu.replace("NVIDIA GeForce ", "")
    r_tag = f", r={rank}" if rank else ""
    out = [
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="{x0 + 14}" y="{y0 + 23}" font-size="12" font-weight="600" fill="{COL_TEXT}">Pure-PyTorch Deflated Leafprop dW Speedup vs. cuBLAS (BF16, M=4{r_tag}, {short_gpu})</text>',
    ]

    # Grid
    for tv in _nice_ticks(0.0, max_sp, 6):
        xx = px + tv / max_sp * pw
        out.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{COL_GRID}" stroke-width="1"/>')
        out.append(f'<text x="{xx:.1f}" y="{py + ph + 15}" text-anchor="middle" font-size="10" fill="{COL_MUTED}">{_fmt(tv)}x</text>')

    # 1x baseline line
    x1 = px + 1.0 / max_sp * pw
    out.append(f'<line x1="{x1:.1f}" y1="{py}" x2="{x1:.1f}" y2="{py + ph}" stroke="{COL_EXACT}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    row_h = ph / len(dw_rows)
    bar_h = min(13.0, row_h * 0.25)

    for i, r in enumerate(dw_rows):
        cy = py + (i + 0.5) * row_h
        out.append(f'<text x="{px - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" font-weight="500" fill="{COL_TEXT}">{r["shape"]}</text>')
        for j, (col, key, _) in enumerate(cols):
            val = r[key]
            bw = val / max_sp * pw
            by = cy + (j - 1.5) * (bar_h + 2) + 2
            out.append(f'<rect x="{px:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="2.5" fill="{col}"/>')
            out.append(f'<text x="{px + bw + 5:.1f}" y="{by + bar_h - 2:.1f}" font-size="9.5" font-weight="600" fill="{COL_TEXT}">{val:.2f}x</text>')

    # Legend top-right
    lx = x0 + w - 210
    ly = y0 + 10
    for j, (col, _, lbl) in enumerate(cols):
        out.append(f'<rect x="{lx + j * 66}" y="{ly + 4}" width="10" height="10" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx + j * 66 + 14}" y="{ly + 12.5}" font-size="10" fill="{COL_AXIS}">{lbl}</text>')

    return "\n".join(out)


def main():
    root = Path(__file__).resolve().parent.parent
    ng = json.loads((root / "runs/nanogpt_trace.json").read_text())
    cf = json.loads((root / "runs/cifar10_trace.json").read_text())
    dw_path = root / "runs/dw_bench.json"
    dw = json.loads(dw_path.read_text()) if dw_path.exists() else None

    W = 980
    H = 770 if dw else 560
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif;">',
        f'<rect width="{W}" height="{H}" fill="#f8fafc" rx="10"/>',
        f'<text x="20" y="28" font-size="16" font-weight="700" fill="{COL_TEXT}">Leafprop — Convergence Parity &amp; End-to-End Wall-Clock Speedup (Pure PyTorch + torch.compile)</text>',
        f'<text x="20" y="45" font-size="11" fill="{COL_MUTED}">Hardware: {ng["meta"]["gpu"]} · AMP BF16 (FP32 master weights) · Identical initial weights, batch order, and LR schedule</text>',
    ]

    # Row 1: NanoGPT (drop step 0 huge init loss for cleaner zoom; keep step >= eval_every)
    ng_ex = ng["exact"]["trace"][1:]
    ng_lp = ng["leafprop"]["trace"][1:]
    ng_sp = ng["meta"]["speedup"]
    ng_lbl = ng["leafprop"]["label"]
    ng_ds = ng["meta"]["dataset"].split()[0]
    ng_seeds = ng["meta"].get("seeds", 1)
    has_band = "val_loss_min" in ng_ex[0] and "val_loss_max" in ng_ex[0]
    ng_tag = f"{ng_ds}, {ng_seeds}-seed min–max" if (ng_seeds > 1 and has_band) else (f"{ng_ds}, {ng_seeds}-seed" if ng_seeds > 1 else ng_ds)
    ng_prefix = f"NanoGPT {ng['meta']['params_m']:.0f}M ({ng_tag})"

    parts.append(_line_panel(
        16, 58, 466, 236,
        f"{ng_prefix} — vs. Steps",
        "Optimiser steps", "Validation loss",
        [(p["step"], p["val_loss"]) for p in ng_ex],
        [(p["step"], p["val_loss"]) for p in ng_lp],
        ng_lbl, legend_loc="tr",
        ex_band=[(p["step"], p["val_loss_min"], p["val_loss_max"]) for p in ng_ex] if has_band else None,
        lp_band=[(p["step"], p["val_loss_min"], p["val_loss_max"]) for p in ng_lp] if has_band else None,
    ))
    parts.append(_line_panel(
        498, 58, 466, 236,
        f"{ng_prefix} — vs. Wall-Clock",
        "Training wall-clock time (s)", "Validation loss",
        [(p["time_s"], p["val_loss"]) for p in ng_ex],
        [(p["time_s"], p["val_loss"]) for p in ng_lp],
        ng_lbl, badge=f"{ng_sp:.2f}x faster E2E", legend_loc="tr",
        ex_band=[(p["time_s"], p["val_loss_min"], p["val_loss_max"]) for p in ng_ex] if has_band else None,
        lp_band=[(p["time_s"], p["val_loss_min"], p["val_loss_max"]) for p in ng_lp] if has_band else None,
    ))

    # Row 2: CIFAR-10
    cf_ex = cf["exact"]["trace"][1:]
    cf_lp = cf["leafprop"]["trace"][1:]
    cf_sp = cf["meta"]["speedup"]
    cf_lbl = cf["leafprop"]["label"]
    cf_seeds = cf["meta"].get("seeds", 1)
    cf_has_band = "test_acc_min" in cf_ex[0] and "test_acc_max" in cf_ex[0]
    cf_tag = (
        f"{cf['meta']['params_m']:.0f}M, {cf_seeds}-seed min–max"
        if (cf_seeds > 1 and cf_has_band)
        else (f"{cf['meta']['params_m']:.0f}M, {cf_seeds}-seed" if cf_seeds > 1 else f"{cf['meta']['params_m']:.0f}M")
    )
    cf_prefix = f"CIFAR-10 {cf['meta']['arch'].title()} ({cf_tag})"

    parts.append(_line_panel(
        16, 308, 466, 236,
        f"{cf_prefix} — vs. Steps",
        "Optimiser steps", "Test accuracy (%)",
        [(p["step"], p["test_acc"]) for p in cf_ex],
        [(p["step"], p["test_acc"]) for p in cf_lp],
        cf_lbl, legend_loc="br",
        ex_band=[(p["step"], p["test_acc_min"], p["test_acc_max"]) for p in cf_ex] if cf_has_band else None,
        lp_band=[(p["step"], p["test_acc_min"], p["test_acc_max"]) for p in cf_lp] if cf_has_band else None,
    ))
    parts.append(_line_panel(
        498, 308, 466, 236,
        f"{cf_prefix} — vs. Wall-Clock",
        "Training wall-clock time (s)", "Test accuracy (%)",
        [(p["time_s"], p["test_acc"]) for p in cf_ex],
        [(p["time_s"], p["test_acc"]) for p in cf_lp],
        cf_lbl, badge=f"{cf_sp:.2f}x faster E2E", legend_loc="br",
        ex_band=[(p["time_s"], p["test_acc_min"], p["test_acc_max"]) for p in cf_ex] if cf_has_band else None,
        lp_band=[(p["time_s"], p["test_acc_min"], p["test_acc_max"]) for p in cf_lp] if cf_has_band else None,
    ))

    # Row 3: Pure-PyTorch dW speedup bar chart
    if dw:
        parts.append(_bar_panel(16, 558, 948, 196, dw["rows"], dw["gpu"], dw.get("deflate_rank", 0)))

    parts.append("</svg>")
    out_svg = root / "docs/leafprop_benchmarks.svg"
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts))
    print(f"Wrote {out_svg}")


if __name__ == "__main__":
    main()
