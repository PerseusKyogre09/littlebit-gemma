import unittest

import torch

from littlebit.decomposition import low_rank_svd, rank_one_magnitude_decomposition


class LowRankSvdTests(unittest.TestCase):
    def test_reconstructs_rank_one_matrix(self):
        weight = torch.tensor(
            [[2.0, 4.0, 6.0], [1.0, 2.0, 3.0]],
            dtype=torch.float64,
        )

        left, right = low_rank_svd(weight, 1)

        self.assertTrue(torch.allclose(left @ right, weight, atol=1e-12))

    def test_full_rank_reconstructs_matrix(self):
        weight = torch.tensor(
            [[3.0, 1.0], [0.0, 2.0], [1.0, -1.0]],
            dtype=torch.float64,
        )

        left, right = low_rank_svd(weight, 2)

        self.assertTrue(torch.allclose(left @ right, weight, atol=1e-12))

    def test_factor_shapes(self):
        weight = torch.randn(5, 3)

        left, right = low_rank_svd(weight, 2)

        self.assertEqual(left.shape, (5, 2))
        self.assertEqual(right.shape, (2, 3))
        self.assertEqual(left.device, weight.device)
        self.assertEqual(right.device, weight.device)

    def test_rejects_non_matrix_input(self):
        with self.assertRaises(ValueError):
            low_rank_svd(torch.ones(2, 2, 2), 1)

    def test_rejects_invalid_rank(self):
        weight = torch.ones(2, 3)
        for rank in (0, -1, 3):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                low_rank_svd(weight, rank)

    def test_rejects_non_integer_rank(self):
        with self.assertRaises(TypeError):
            low_rank_svd(torch.ones(2, 2), 1.5)


class RankOneMagnitudeDecompositionTests(unittest.TestCase):
    def test_exactly_reconstructs_rank_one_matrix(self):
        matrix = torch.tensor(
            [[2.0, 4.0, 6.0], [1.0, 2.0, 3.0]],
            dtype=torch.float64,
        )

        left, right = rank_one_magnitude_decomposition(matrix)

        self.assertTrue(torch.allclose(left @ right, matrix, atol=1e-12))

    def test_approximates_matrix_with_higher_rank(self):
        matrix = torch.tensor(
            [[3.0, 1.0], [0.0, 2.0], [1.0, 1.0]],
            dtype=torch.float64,
        )

        left, right = rank_one_magnitude_decomposition(matrix)
        approximation = left @ right

        self.assertLess(torch.linalg.matrix_rank(approximation).item(), 2)
        self.assertGreater(torch.linalg.norm(matrix - approximation).item(), 0)
        self.assertLess(
            torch.linalg.norm(matrix - approximation).item(),
            torch.linalg.norm(matrix).item(),
        )

    def test_output_shapes_and_device(self):
        matrix = torch.rand(5, 3)

        left, right = rank_one_magnitude_decomposition(matrix)

        self.assertEqual(left.shape, (5, 1))
        self.assertEqual(right.shape, (1, 3))
        self.assertEqual(left.device, matrix.device)
        self.assertEqual(right.device, matrix.device)

    def test_rejects_non_matrix_input(self):
        with self.assertRaises(ValueError):
            rank_one_magnitude_decomposition(torch.ones(2, 2, 2))

    def test_rejects_non_floating_input(self):
        with self.assertRaises(TypeError):
            rank_one_magnitude_decomposition(torch.tensor([[1, 2], [3, 4]]))

    def test_rejects_negative_values(self):
        with self.assertRaises(ValueError):
            rank_one_magnitude_decomposition(torch.tensor([[1.0, -1.0]]))

    def test_rejects_empty_dimensions(self):
        for shape in ((0, 3), (3, 0)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                rank_one_magnitude_decomposition(torch.empty(shape))


if __name__ == "__main__":
    unittest.main()
