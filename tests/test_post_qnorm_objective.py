import sys
import unittest
from pathlib import Path

import torch
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import experiment_gemma_qat_output as qat_output  # noqa: E402
from littlebit.forward import littlebit_forward  # noqa: E402
from littlebit.ste import STEBinary  # noqa: E402


class PostQNormObjectiveTests(unittest.TestCase):
    def test_default_objective_is_q_proj_mse(self):
        args = qat_output.parse_args([])
        self.assertEqual(args.objective, "q_proj_mse")

    def test_q_norm_mse_objective_is_accepted(self):
        args = qat_output.parse_args(["--objective", "q_norm_mse"])
        self.assertEqual(args.objective, "q_norm_mse")

    def test_invalid_objective_is_rejected(self):
        with self.assertRaises(SystemExit):
            qat_output.parse_args(["--objective", "invalid_obj"])

    def test_student_post_qnorm_matches_gemma3_rmsnorm(self):
        torch.manual_seed(0)
        q_norm = Gemma3RMSNorm(dim=8, eps=1e-6)
        with torch.no_grad():
            q_norm.weight.copy_(torch.randn(8))
        q_norm.requires_grad_(False)

        pred = torch.randn(5, 32)  # 4 heads * 8 head_dim
        actual = qat_output.apply_post_qnorm(pred, q_norm, num_heads=4, head_dim=8)
        expected = q_norm(pred.reshape(5, 4, 8))

        self.assertEqual(actual.shape, (5, 4, 8))
        self.assertTrue(torch.allclose(actual, expected, atol=1e-12))

    def test_qnorm_remains_frozen_and_littlebit_params_receive_finite_gradients(self):
        torch.manual_seed(1)
        m, n, r = 32, 16, 4
        q_norm = Gemma3RMSNorm(dim=8, eps=1e-6)
        with torch.no_grad():
            q_norm.weight.copy_(torch.randn(8))
        q_norm.requires_grad_(False)
        q_norm_weight_before = q_norm.weight.detach().clone()

        U = torch.nn.Parameter(torch.randn(m, r) * 0.2)
        V = torch.nn.Parameter(torch.randn(r, n) * 0.2)
        u1 = torch.nn.Parameter(torch.ones(1, m))
        u2 = torch.nn.Parameter(torch.ones(1, r))
        v1 = torch.nn.Parameter(torch.ones(r, 1))
        v2 = torch.nn.Parameter(torch.ones(1, n))
        params = (U, V, u1, u2, v1, v2)

        x = torch.randn(6, n)
        target = torch.randn(6, 4, 8)
        opt = torch.optim.Adam(params, lr=1e-3)
        opt.zero_grad()

        pred = littlebit_forward(x, STEBinary.apply(U), STEBinary.apply(V), u1, u2, v1, v2)
        pred_norm = qat_output.apply_post_qnorm(pred, q_norm, num_heads=4, head_dim=8)
        loss = torch.mean((target - pred_norm).square())
        loss.backward()

        self.assertIsNone(q_norm.weight.grad)
        for p in params:
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all().item())
        opt.step()
        self.assertTrue(torch.equal(q_norm.weight, q_norm_weight_before))

    def test_positive_per_head_scaling_invariance(self):
        torch.manual_seed(2)
        q_norm = Gemma3RMSNorm(dim=16, eps=1e-6)
        with torch.no_grad():
            q_norm.weight.copy_(torch.randn(16))
        q_norm.requires_grad_(False)

        pred = torch.randn(8, 64) * 5.0  # 4 heads * 16 head_dim, large norm >> sqrt(eps)
        scales = torch.tensor([1.5, 3.0, 0.5, 2.5]).view(1, 4, 1)
        scaled_pred = (pred.reshape(8, 4, 16) * scales).reshape(8, 64)

        out_base = qat_output.apply_post_qnorm(pred, q_norm, num_heads=4, head_dim=16)
        out_scaled = qat_output.apply_post_qnorm(scaled_pred, q_norm, num_heads=4, head_dim=16)

        self.assertTrue(torch.allclose(out_base, out_scaled, rtol=1e-4, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
