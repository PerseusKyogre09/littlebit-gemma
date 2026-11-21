import unittest

import torch

from littlebit.scaling import initialize_scaling_vectors


class InitializeScalingVectorsTests(unittest.TestCase):
    def setUp(self):
        self.U = torch.tensor(
            [[1.0, -2.0], [3.0, 4.0], [-5.0, 6.0]],
        )
        self.V = torch.tensor(
            [[2.0, -1.0, 3.0], [-4.0, 5.0, 6.0]],
        )

    def test_output_shapes(self):
        u1, u2, v1, v2 = initialize_scaling_vectors(self.U, self.V)

        self.assertEqual(u1.shape, (3, 1))
        self.assertEqual(u2.shape, (1, 2))
        self.assertEqual(v1.shape, (2, 1))
        self.assertEqual(v2.shape, (1, 3))

    def test_preserves_device(self):
        u1, u2, v1, v2 = initialize_scaling_vectors(self.U, self.V)

        for factor in (u1, u2, v1, v2):
            self.assertEqual(factor.device, self.U.device)

    def test_return_order_matches_decompositions(self):
        u1, u2, v1, v2 = initialize_scaling_vectors(self.U, self.V)
        u_approximation = u1 @ u2
        v_approximation = v1 @ v2

        self.assertEqual(u_approximation.shape, self.U.shape)
        self.assertEqual(v_approximation.shape, self.V.shape)
        self.assertLessEqual(torch.linalg.matrix_rank(u_approximation).item(), 1)
        self.assertLessEqual(torch.linalg.matrix_rank(v_approximation).item(), 1)
        self.assertLess(
            torch.linalg.norm(self.U.abs() - u_approximation).item(),
            torch.linalg.norm(self.U.abs()).item(),
        )
        self.assertLess(
            torch.linalg.norm(self.V.abs() - v_approximation).item(),
            torch.linalg.norm(self.V.abs()).item(),
        )

    def test_rejects_non_matrix_input(self):
        with self.assertRaises(ValueError):
            initialize_scaling_vectors(self.U.unsqueeze(0), self.V)
        with self.assertRaises(ValueError):
            initialize_scaling_vectors(self.U, self.V.unsqueeze(0))

    def test_rejects_incompatible_latent_dimensions(self):
        with self.assertRaises(ValueError):
            initialize_scaling_vectors(self.U, torch.ones(3, 2))

    def test_rejects_non_floating_inputs(self):
        with self.assertRaises(TypeError):
            initialize_scaling_vectors(self.U.to(torch.int64), self.V)
        with self.assertRaises(TypeError):
            initialize_scaling_vectors(self.U, self.V.to(torch.int64))


if __name__ == "__main__":
    unittest.main()
