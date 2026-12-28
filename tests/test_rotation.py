import random
import unittest

import torch

from littlebit.quantization import binary_quantize
from littlebit.rotation import apply_latent_rotation, compute_joint_itq_rotation


class JointItqRotationTests(unittest.TestCase):
    def test_rotation_is_orthogonal(self):
        torch.manual_seed(0)
        U = torch.randn(16, 6, dtype=torch.float64)
        V = torch.randn(6, 12, dtype=torch.float64)

        R, diagnostics = compute_joint_itq_rotation(
            U, V, n_iter=15, seed=42, return_diagnostics=True
        )
        eye = torch.eye(6, dtype=torch.float64)

        self.assertEqual(R.shape, (6, 6))
        self.assertTrue(torch.allclose(R.T @ R, eye, atol=1e-12))
        self.assertTrue(torch.allclose(R @ R.T, eye, atol=1e-12))
        self.assertLess(diagnostics["orthogonality_error"], 1e-12)

    def test_preserves_unquantized_factor_product(self):
        torch.manual_seed(1)
        U = torch.randn(20, 8, dtype=torch.float64)
        V = torch.randn(8, 10, dtype=torch.float64)

        R = compute_joint_itq_rotation(U, V, n_iter=20, seed=7)
        U_rot, V_rot = apply_latent_rotation(U, V, R)

        self.assertEqual(U_rot.shape, U.shape)
        self.assertEqual(V_rot.shape, V.shape)
        self.assertTrue(torch.allclose(U_rot @ V_rot, U @ V, atol=1e-12))

    def test_b_step_produces_strict_binary_values(self):
        torch.manual_seed(2)
        U = torch.randn(10, 4, dtype=torch.float32)
        V = torch.randn(4, 8, dtype=torch.float32)

        R = compute_joint_itq_rotation(U, V, n_iter=10, seed=11)
        X = torch.cat([U, V.T], dim=0)
        B = binary_quantize(X @ R)

        self.assertTrue(torch.all((B == -1.0) | (B == 1.0)).item())

    def test_objective_is_monotonically_non_increasing(self):
        torch.manual_seed(3)
        U = torch.randn(24, 8, dtype=torch.float64)
        V = torch.randn(8, 16, dtype=torch.float64)

        _, diagnostics = compute_joint_itq_rotation(
            U, V, n_iter=20, seed=42, return_diagnostics=True
        )
        history = diagnostics["objective_history"]

        self.assertEqual(len(history), 20)
        for prev, curr in zip(history, history[1:]):
            self.assertLessEqual(curr, prev + 1e-10)

    def test_deterministic_for_identical_seed(self):
        torch.manual_seed(4)
        U = torch.randn(12, 5, dtype=torch.float32)
        V = torch.randn(5, 9, dtype=torch.float32)

        R1 = compute_joint_itq_rotation(U, V, n_iter=10, seed=99)
        R2 = compute_joint_itq_rotation(U, V, n_iter=10, seed=99)

        self.assertTrue(torch.equal(R1, R2))

    def test_global_rng_isolation(self):
        U = torch.randn(8, 4, dtype=torch.float32)
        V = torch.randn(4, 6, dtype=torch.float32)

        random.seed(123)
        torch.manual_seed(123)
        py_state_before = random.getstate()
        torch_state_before = torch.get_rng_state()

        _ = compute_joint_itq_rotation(U, V, n_iter=5, seed=42)

        self.assertEqual(random.getstate(), py_state_before)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state_before))

    def test_rank_one_and_rectangular_factors(self):
        torch.manual_seed(5)
        for m, r, n in ((10, 1, 6), (3, 1, 7), (17, 4, 5), (5, 4, 17)):
            with self.subTest(m=m, r=r, n=n):
                U = torch.randn(m, r, dtype=torch.float64)
                V = torch.randn(r, n, dtype=torch.float64)
                R = compute_joint_itq_rotation(U, V, n_iter=10, seed=42)
                U_rot, V_rot = apply_latent_rotation(U, V, R)
                self.assertEqual(R.shape, (r, r))
                self.assertTrue(torch.allclose(U_rot @ V_rot, U @ V, atol=1e-12))

    def test_input_validation(self):
        U = torch.randn(6, 3, dtype=torch.float32)
        V = torch.randn(3, 4, dtype=torch.float32)

        with self.assertRaises(ValueError):
            compute_joint_itq_rotation(U.unsqueeze(0), V)
        with self.assertRaises(ValueError):
            compute_joint_itq_rotation(U, torch.randn(2, 4, dtype=torch.float32))
        with self.assertRaises(TypeError):
            compute_joint_itq_rotation(U.to(torch.int64), V.to(torch.int64))
        with self.assertRaises(TypeError):
            compute_joint_itq_rotation(U, V.to(torch.float64))
        with self.assertRaises(ValueError):
            compute_joint_itq_rotation(U, V, n_iter=0)
        with self.assertRaises(ValueError):
            U_nan = U.clone()
            U_nan[0, 0] = float("nan")
            compute_joint_itq_rotation(U_nan, V)
        with self.assertRaises(ValueError):
            apply_latent_rotation(U, V, torch.eye(2, dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()
