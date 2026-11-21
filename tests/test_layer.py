import unittest

import torch

from littlebit.forward import littlebit_forward
from littlebit.layer import LittleBitLinear
from littlebit.quantization import binary_quantize


class LittleBitLinearTests(unittest.TestCase):
    def make_factors(self):
        return (
            torch.tensor([[0.2, -0.7], [1.2, 0.3], [-0.4, 0.8]]),
            torch.tensor([[0.1, -0.9, 0.4, 0.6], [-0.2, 0.5, 1.0, -0.3]]),
            torch.tensor([[1.0, 0.8, 1.2]]),
            torch.tensor([[0.7, 1.1]]),
            torch.tensor([[0.9], [1.3]]),
            torch.tensor([[1.0, 0.6, 0.8, 1.1]]),
        )

    def test_initialization_and_buffers(self):
        layer = LittleBitLinear(*self.make_factors())

        self.assertEqual(set(dict(layer.named_buffers())), {"U", "V", "u1", "u2", "v1", "v2"})
        self.assertEqual(dict(layer.named_parameters()), {})
        self.assertTrue(torch.equal(layer.U, self.make_factors()[0]))

    def test_output_shape(self):
        layer = LittleBitLinear(*self.make_factors())

        result = layer(torch.randn(5, 4))

        self.assertEqual(result.shape, (5, 3))

    def test_matches_manual_component_calls(self):
        factors = self.make_factors()
        layer = LittleBitLinear(*factors)
        x = torch.randn(2, 4)
        U, V, u1, u2, v1, v2 = factors
        expected = littlebit_forward(
            x,
            binary_quantize(U),
            binary_quantize(V),
            u1,
            u2,
            v1,
            v2,
        )

        result = layer(x)

        self.assertTrue(torch.allclose(result, expected))

    def test_rejects_invalid_shapes(self):
        factors = list(self.make_factors())
        factors[2] = torch.ones(1, 2)

        with self.assertRaises(ValueError):
            LittleBitLinear(*factors)


if __name__ == "__main__":
    unittest.main()
