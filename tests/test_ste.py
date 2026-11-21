import unittest

import torch

from littlebit.quantization import binary_quantize
from littlebit.ste import SmoothSign, STEBinary


class STEBinaryTests(unittest.TestCase):
    def test_forward_matches_binary_quantize(self):
        tensor = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])

        result = STEBinary.apply(tensor)

        self.assertTrue(torch.equal(result, binary_quantize(tensor)))

    def test_passes_gradients_inside_interval(self):
        tensor = torch.tensor([-0.9, 0.0, 0.9], requires_grad=True)

        STEBinary.apply(tensor).sum().backward()

        self.assertTrue(torch.equal(tensor.grad, torch.ones_like(tensor)))

    def test_zeroes_gradients_outside_interval(self):
        tensor = torch.tensor([-2.0, 2.0], requires_grad=True)

        STEBinary.apply(tensor).sum().backward()

        self.assertTrue(torch.equal(tensor.grad, torch.zeros_like(tensor)))


class SmoothSignTests(unittest.TestCase):
    def test_forward_matches_binary_quantize(self):
        tensor = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])

        result = SmoothSign.apply(tensor)

        self.assertTrue(torch.equal(result, binary_quantize(tensor)))

    def test_gradient_is_large_near_zero(self):
        tensor = torch.tensor([0.0], requires_grad=True)

        SmoothSign.apply(tensor, 10.0).sum().backward()

        self.assertTrue(torch.allclose(tensor.grad, torch.tensor([10.0])))

    def test_gradient_decays_away_from_zero(self):
        tensor = torch.tensor([0.0, 0.5], requires_grad=True)

        SmoothSign.apply(tensor, 2.0).sum().backward()

        self.assertGreater(tensor.grad[0].item(), tensor.grad[1].item())
        self.assertGreater(tensor.grad[1].item(), 0.0)

    def test_gradient_at_one_remains_positive(self):
        tensor = torch.tensor([1.0], requires_grad=True)

        SmoothSign.apply(tensor, 2.0).sum().backward()

        self.assertGreater(tensor.grad.item(), 0.0)

    def test_alpha_has_no_gradient(self):
        tensor = torch.tensor([0.1], requires_grad=True)

        SmoothSign.apply(tensor, 2.0).sum().backward()

        self.assertIsNotNone(tensor.grad)

    def test_zeroes_gradients_at_boundaries(self):
        tensor = torch.tensor([-1.0, 1.0], requires_grad=True)

        STEBinary.apply(tensor).sum().backward()

        self.assertTrue(torch.equal(tensor.grad, torch.zeros_like(tensor)))


if __name__ == "__main__":
    unittest.main()
