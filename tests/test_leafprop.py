"""Unit tests for Leafprop (exactness, unbiasedness, AMP/FP16 safety, deferral, API)."""

import unittest
import torch
import torch.nn as nn
import torch.nn.functional as F

from leafprop import Leafprop, LeafModule


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TestLeafprop(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_linear_exact_dx_and_unbiased_dw(self):
        mod = nn.Sequential(nn.Linear(64, 128)).to(DEVICE)
        x = torch.randn(512, 64, device=DEVICE)
        dy = torch.randn(512, 128, device=DEVICE)

        x_ref = x.clone().requires_grad_(True)
        mod(x_ref).backward(dy)
        dx_ref = x_ref.grad.clone()
        dw_ref = mod[0].weight.grad.clone()
        db_ref = mod[0].bias.grad.clone()

        for defer in (False, True):
            opt = Leafprop(mod, torch.optim.SGD(mod.parameters(), lr=1e-2), cut=8.0, warmup_steps=0, defer=defer, min_dim=32, min_tokens=32)
            opt.zero_grad()
            x_t = x.clone().requires_grad_(True)
            mod(x_t).backward(dy)
            opt.flush()
            self.assertLess((x_t.grad - dx_ref).abs().max().item(), 1e-5)
            self.assertLess((mod[0].bias.grad - db_ref).abs().max().item(), 1e-5)

            dw_mean = torch.zeros_like(dw_ref)
            for _ in range(200):
                opt.zero_grad()
                mod(x).backward(dy * 0.5)
                mod(x).backward(dy * 0.5)
                opt.flush()
                dw_mean += mod[0].weight.grad / 200
            rel_err = ((dw_mean - dw_ref).norm() / dw_ref.norm()).item()
            self.assertLess(rel_err, 0.25)
            opt.unwrap()
            self.assertIsInstance(mod[0], nn.Linear)

    def test_conv2d_exact_dx_and_unbiased_dw(self):
        mod = nn.Sequential(nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)).to(DEVICE)
        x = torch.randn(8, 32, 16, 16, device=DEVICE)
        dy = torch.randn_like(mod(x))

        x_ref = x.clone().requires_grad_(True)
        mod(x_ref).backward(dy)
        dx_ref = x_ref.grad.clone()
        dw_ref = mod[0].weight.grad.clone()
        db_ref = mod[0].bias.grad.clone()

        opt = Leafprop(mod, torch.optim.SGD(mod.parameters(), lr=1e-2), cut=8.0, defer=True, min_dim=32, min_tokens=32)
        opt.zero_grad()
        x_t = x.clone().requires_grad_(True)
        mod(x_t).backward(dy)
        opt.flush()
        self.assertLess((x_t.grad - dx_ref).abs().max().item(), 1e-4)
        self.assertLess((mod[0].bias.grad - db_ref).abs().max().item(), 1e-4)

        dw_mean = torch.zeros_like(dw_ref)
        for _ in range(200):
            opt.zero_grad()
            mod(x).backward(dy)
            opt.flush()
            dw_mean += mod[0].weight.grad / 200
        rel_err = ((dw_mean - dw_ref).norm() / dw_ref.norm()).item()
        self.assertLess(rel_err, 0.25)
        opt.unwrap()

    def test_generic_module_exact_dx_and_guards(self):
        mod = nn.Sequential(nn.Conv1d(16, 32, 3, padding=1)).to(DEVICE)
        x = torch.randn(64, 16, 32, device=DEVICE)
        dy = torch.randn_like(mod(x))

        x_ref = x.clone().requires_grad_(True)
        mod(x_ref).backward(dy)
        dx_ref = x_ref.grad.clone()

        opt = Leafprop(
            mod, torch.optim.AdamW(mod.parameters(), lr=1e-3),
            cut=4.0, defer=False, min_dim=9999, generic_types=(nn.Conv1d,),
        )
        opt.zero_grad()
        x_t = x.clone().requires_grad_(True)
        mod(x_t).backward(dy)
        self.assertLess((x_t.grad - dx_ref).abs().max().item(), 1e-5)
        self.assertIsNotNone(mod[0].weight.grad)
        opt.unwrap()

        # Must reject Dropout and BatchNorm inside LeafModule
        with self.assertRaises(ValueError):
            LeafModule(nn.Sequential(nn.Linear(16, 16), nn.Dropout(0.1)))
        with self.assertRaises(ValueError):
            LeafModule(nn.Sequential(nn.Conv2d(8, 8, 3), nn.BatchNorm2d(8)))

    def test_state_dict_tied_frozen_and_lr_scheduler(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(64, 64)
                self.fc = nn.Linear(64, 64)
                self.frozen = nn.Linear(64, 64)
                self.frozen.weight.requires_grad_(False)
                self.head = nn.Linear(64, 64, bias=False)
                self.head.weight = self.emb.weight

            def forward(self, ids):
                return self.head(F.silu(self.frozen(F.silu(self.fc(self.emb(ids))))))

        net = Net().to(DEVICE)
        orig_keys = list(net.state_dict().keys())
        opt = Leafprop(net, torch.optim.AdamW(net.parameters(), lr=1e-3), cut=4.0, min_dim=32, min_tokens=16)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5)
        self.assertEqual(list(net.state_dict().keys()), orig_keys)

        ids = torch.randint(0, 64, (4, 32), device=DEVICE)
        opt.zero_grad()
        loss = F.cross_entropy(net(ids).reshape(-1, 64), ids.reshape(-1))
        loss.backward()
        opt.step()
        sched.step()
        self.assertIsNone(net.frozen.weight.grad)
        self.assertIsNotNone(net.emb.weight.grad)
        self.assertIsNotNone(net.fc.weight.grad)
        opt.unwrap()

    def test_strided_counterexample_stays_unbiased(self):
        # Adversarial counterexample: energy lives strictly on channel 1 (missed by ::16 stride)
        mod = nn.Sequential(nn.Linear(256, 256, bias=False)).to(DEVICE)
        opt = Leafprop(mod, torch.optim.SGD(mod.parameters(), lr=1e-2), cut=8.0, warmup_steps=0, min_dim=64, min_tokens=16)

        # Case A: all 64 tokens have X_t = dY_t = e_1 -> true dW[1,1] == 64
        x = torch.zeros(64, 256, device=DEVICE)
        dy = torch.zeros(64, 256, device=DEVICE)
        x[:, 1] = 1.0
        dy[:, 1] = 1.0
        acc = 0.0
        for _ in range(400):
            opt.zero_grad()
            mod(x).backward(dy)
            acc += mod[0].weight.grad[1, 1].item() / 400
        self.assertAlmostEqual(acc, 64.0, delta=2.0)

        # Case B: token 0 on channel 0 (visible to ::16), tokens 1..63 on channel 1 (hidden) -> true dW[1,1] == 63
        x[0, 1], dy[0, 1] = 0.0, 0.0
        x[0, 0], dy[0, 0] = 10.0, 10.0
        acc_b = 0.0
        for _ in range(1500):
            opt.zero_grad()
            mod(x).backward(dy)
            acc_b += mod[0].weight.grad[1, 1].item() / 1500
        self.assertAlmostEqual(acc_b, 63.0, delta=6.0)
        opt.unwrap()

    def test_deflated_linear_variance_reduction_and_compile(self):
        # Verify deflate_rank=16: (1) unbiased for defer=False & defer=True,
        # (2) collapses variance on low-rank X, (3) state_dict unchanged, (4) fullgraph compile OK.
        mod = nn.Sequential(nn.Linear(128, 128, bias=False)).to(DEVICE)
        orig_keys = list(mod.state_dict().keys())

        # Low-rank-8 activations + tiny isotropic noise -> deflation should crush variance >10x
        u = torch.randn(512, 8, device=DEVICE)
        v = torch.randn(8, 128, device=DEVICE)
        x = u @ v + 0.05 * torch.randn(512, 128, device=DEVICE)
        dy = torch.randn(512, 128, device=DEVICE)
        dw_ref = dy.t() @ x

        for defer in (False, True):
            opt = Leafprop(
                mod, torch.optim.SGD(mod.parameters(), lr=1e-2),
                cut=8.0, deflate_rank=16, warmup_steps=0, defer=defer, min_dim=64, min_tokens=32,
            )
            self.assertEqual(list(mod.state_dict().keys()), orig_keys)
            # Warmup 3 steps so Q snaps onto the rank-8 subspace
            for _ in range(3):
                opt.zero_grad()
                mod(x).backward(dy)
                opt.flush()
            # Measure single-step rel_var after Q converges
            opt.zero_grad()
            mod(x).backward(dy)
            opt.flush()
            rel_err = ((mod[0].weight.grad - dw_ref).norm() / dw_ref.norm()).item()
            self.assertLess(rel_err, 0.25)

            # Check unbiased mean over 100 steps
            dw_mean = torch.zeros_like(dw_ref)
            for _ in range(100):
                opt.zero_grad()
                mod(x).backward(dy)
                opt.flush()
                dw_mean += mod[0].weight.grad / 100
            self.assertLess(((dw_mean - dw_ref).norm() / dw_ref.norm()).item(), 0.08)
            opt.unwrap()

        if DEVICE == "cuda":
            opt = Leafprop(mod, torch.optim.AdamW(mod.parameters(), lr=1e-3), cut=8.0, deflate_rank=16, warmup_steps=0, defer=False, min_dim=64)
            cm = torch.compile(mod, fullgraph=True)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cm(x).square().mean().backward()
                opt.step()
            self.assertTrue(torch.isfinite(mod[0].weight.grad).all())
            opt.unwrap()

    def test_all_zero_grad_stays_finite_zero(self):
        mod = nn.Sequential(nn.Linear(128, 128)).to(DEVICE)
        opt = Leafprop(mod, torch.optim.AdamW(mod.parameters(), lr=1e-3), cut=8.0, warmup_steps=0, min_dim=64, min_tokens=32)
        opt.zero_grad()
        mod(torch.randn(256, 128, device=DEVICE)).backward(torch.zeros(256, 128, device=DEVICE))
        self.assertIsNotNone(mod[0].weight.grad)
        self.assertTrue(torch.isfinite(mod[0].weight.grad).all())
        self.assertEqual(mod[0].weight.grad.abs().max().item(), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA FP16/GradScaler test")
    def test_fp16_outliers_and_grad_scaler(self):
        lin = nn.Sequential(nn.Linear(256, 256, device="cuda"))
        opt = Leafprop(lin, torch.optim.AdamW(lin.parameters(), lr=1e-3), cut=12.0, warmup_steps=0, defer=False, min_dim=64, min_tokens=32)

        # Extreme outlier + padding zeros: p_t << 1.5e-5 must never overflow FP16
        x = torch.randn(512, 256, device="cuda", dtype=torch.float16) * 1e-3
        x[0], x[1:200] = 50.0, 0.0
        dy = torch.randn(512, 256, device="cuda", dtype=torch.float16) * 1e-3
        dy[0], dy[1:200] = 50.0, 0.0
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            y = lin(x)
        y.backward(dy)
        self.assertTrue(torch.isfinite(lin[0].weight.grad).all())

        # GradScaler compatibility with default defer=False
        scaler = torch.amp.GradScaler("cuda")
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = lin(torch.randn(256, 256, device="cuda")).square().mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        self.assertTrue(torch.isfinite(lin[0].weight.grad).all())
        scaler.step(opt)
        scaler.update()

    def test_auto_exclude_isotropic_and_qr_conditioning(self):
        # 1. Householder QR must stay exact even at condition number 1e8
        from leafprop import _ortho_qr
        u, _ = torch.linalg.qr(torch.randn(256, 32, device=DEVICE), mode="reduced")
        z = u * torch.logspace(0, -8, 32, device=DEVICE).unsqueeze(0)
        q, ok = _ortho_qr(z)
        self.assertTrue(bool(ok.item()))
        self.assertLess((q.t() @ q - torch.eye(32, device=DEVICE)).abs().max().item(), 1e-5)

        # 2. Mixed network: 1 isotropic layer + 4 low-rank layers -> only isotropic layer auto-excluded
        class MixedNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.iso = nn.Linear(128, 128, bias=False)
                self.lr1 = nn.Linear(128, 128, bias=False)
                self.lr2 = nn.Linear(128, 128, bias=False)
                self.lr3 = nn.Linear(128, 128, bias=False)
                self.lr4 = nn.Linear(128, 128, bias=False)

            def forward(self, x_iso, x_lr):
                return self.iso(x_iso) + self.lr1(x_lr) + self.lr2(x_lr) + self.lr3(x_lr) + self.lr4(x_lr)

        net = MixedNet().to(DEVICE)
        orig_keys = list(net.state_dict().keys())
        opt = Leafprop(
            net, torch.optim.AdamW(net.parameters(), lr=1e-4),
            cut=16.0, deflate_rank=16, auto_exclude_isotropic=True, min_dim=64, min_tokens=32,
        )
        self.assertEqual(list(net.state_dict().keys()), orig_keys)

        v = torch.randn(4, 128, device=DEVICE)
        for _ in range(6):
            opt.zero_grad(set_to_none=True)
            x_iso = torch.randn(256, 128, device=DEVICE)
            x_lr = torch.randn(256, 4, device=DEVICE) @ v + 0.01 * torch.randn(256, 128, device=DEVICE)
            net(x_iso, x_lr).square().mean().backward()
            opt.step()

        self.assertEqual(opt.auto_excluded, ["iso"])
        self.assertEqual(net.iso.cut, 1.0)
        self.assertEqual(net.lr1.cut, 16.0)
        opt.unwrap()

    def test_compress_activations_unbiased_memory_and_compile(self):
        # Verify compress_activations=True: exact dX/db, unbiased dW (defer=False/True, r=16 & r=0),
        # FP16 safety, fullgraph compile, and substantially lower saved-activation VRAM.
        mod = nn.Sequential(nn.Linear(128, 128)).to(DEVICE)
        u = torch.randn(512, 8, device=DEVICE)
        v = torch.randn(8, 128, device=DEVICE)
        x = u @ v + 0.05 * torch.randn(512, 128, device=DEVICE)
        dy = torch.randn(512, 128, device=DEVICE)

        x_ref = x.clone().requires_grad_(True)
        mod(x_ref).backward(dy)
        dx_ref = x_ref.grad.clone()
        dw_ref = mod[0].weight.grad.clone()
        db_ref = mod[0].bias.grad.clone()

        for rank, defer in [(16, False), (16, True), (0, False)]:
            opt = Leafprop(
                mod, torch.optim.SGD(mod.parameters(), lr=1e-2),
                cut=8.0, deflate_rank=rank, warmup_steps=0, compress_activations=True,
                defer=defer, min_dim=64, min_tokens=32,
            )
            opt.zero_grad()
            x_t = x.clone().requires_grad_(True)
            mod(x_t).backward(dy)
            opt.flush()
            self.assertLess((x_t.grad - dx_ref).abs().max().item(), 1e-4)
            self.assertLess((mod[0].bias.grad - db_ref).abs().max().item(), 1e-4)

            dw_mean = torch.zeros_like(dw_ref)
            for _ in range(150):
                opt.zero_grad()
                mod(x).backward(dy)
                opt.flush()
                dw_mean += mod[0].weight.grad / 150
            self.assertLess(((dw_mean - dw_ref).norm() / dw_ref.norm()).item(), 0.20)
            opt.unwrap()

        if DEVICE == "cuda":
            # Verify substantial saved-activation VRAM reduction on a pure-Linear stack
            stack = nn.Sequential(*[nn.Linear(512, 512, bias=False) for _ in range(8)]).cuda().bfloat16()
            xb = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16)
            torch.cuda.empty_cache()
            base_m = torch.cuda.memory_allocated()
            out_ex = stack(xb)
            ex_acts = torch.cuda.memory_allocated() - base_m
            del out_ex
            torch.cuda.empty_cache()

            opt = Leafprop(
                stack, torch.optim.AdamW(stack.parameters(), lr=1e-3),
                cut=24.0, deflate_rank=64, warmup_steps=0, compress_activations=True, min_dim=256,
            )
            base_m = torch.cuda.memory_allocated()
            out_cm = stack(xb)
            cm_acts = torch.cuda.memory_allocated() - base_m
            del out_cm
            self.assertLess(cm_acts, 0.40 * ex_acts)
            opt.unwrap()

            # Verify fullgraph compile + FP16 outlier safety
            lin = nn.Sequential(nn.Linear(256, 256, device="cuda"))
            opt = Leafprop(
                lin, torch.optim.AdamW(lin.parameters(), lr=1e-3),
                cut=12.0, deflate_rank=16, warmup_steps=0, compress_activations=True, min_dim=64, min_tokens=32,
            )
            cm = torch.compile(lin, fullgraph=True)
            x_bf = torch.randn(512, 256, device="cuda")
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cm(x_bf).square().mean().backward()
                opt.step()
            self.assertTrue(torch.isfinite(lin[0].weight.grad).all())

            x_fp = torch.randn(512, 256, device="cuda", dtype=torch.float16) * 1e-3
            x_fp[0], x_fp[1:200] = 50.0, 0.0
            dy_fp = torch.randn(512, 256, device="cuda", dtype=torch.float16) * 1e-3
            dy_fp[0], dy_fp[1:200] = 50.0, 0.0
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y_fp = lin(x_fp)
            y_fp.backward(dy_fp)
            self.assertTrue(torch.isfinite(lin[0].weight.grad).all())
            opt.unwrap()


if __name__ == "__main__":
    unittest.main()
