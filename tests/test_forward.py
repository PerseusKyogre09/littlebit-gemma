import unittest

import torch

from littlebit.forward import littlebit_forward


class LittleBitForwardTests(unittest.TestCase):
    def make_inputs(self, batch_size=2, dtype=torch.float64, device="cpu"):
        return (
            torch.randn(batch_size, 3, dtype=dtype, device=device),
            torch.randn(4, 2, dtype=dtype, device=device),
            torch.randn(2, 3, dtype=dtype, device=device),
            torch.randn(1, 4, dtype=dtype, device=device),
            torch.randn(1, 2, dtype=dtype, device=device),
            torch.randn(2, 1, dtype=dtype, device=device),
            torch.randn(1, 3, dtype=dtype, device=device),
        )

    def test_output_shape(self):
        result = littlebit_forward(*self.make_inputs())

        self.assertEqual(result.shape, (2, 4))

    def test_matches_explicit_reconstructed_weight_matmul(self):
        torch.manual_seed(42)
        inputs = self.make_inputs(batch_size=3, dtype=torch.float64)
        x, Uq, Vq, u1, u2, v1, v2 = inputs
        W_eff = (u1.T * Uq * (v1.T * u2)) @ (Vq * v2)
        expected = x @ W_eff.T

        result = littlebit_forward(*inputs)

        self.assertEqual(result.shape, (3, 4))
        self.assertTrue(torch.allclose(result, expected, rtol=1e-12, atol=1e-12))

    def test_supports_multiple_batch_sizes(self):
        for batch_size in (1, 5):
            with self.subTest(batch_size=batch_size):
                result = littlebit_forward(*self.make_inputs(batch_size))
                self.assertEqual(result.shape, (batch_size, 4))

    def test_rejects_non_matrix_input(self):
        inputs = list(self.make_inputs())
        inputs[0] = inputs[0].unsqueeze(0)

        with self.assertRaises(ValueError):
            littlebit_forward(*inputs)

    def test_rejects_incompatible_shapes(self):
        inputs = list(self.make_inputs())
        inputs[2] = torch.randn(2, 5, dtype=torch.float64)

        with self.assertRaises(ValueError):
            littlebit_forward(*inputs)

    def test_rejects_device_mismatch(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        inputs = list(self.make_inputs())
        inputs[1] = inputs[1].cuda()

        with self.assertRaises(ValueError):
            littlebit_forward(*inputs)

    def test_rejects_dtype_mismatch(self):
        inputs = list(self.make_inputs())
        inputs[1] = inputs[1].to(torch.float32)

        with self.assertRaises(TypeError):
            littlebit_forward(*inputs)


if __name__ == "__main__":
    unittest.main()
