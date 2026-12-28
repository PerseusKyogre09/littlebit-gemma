import unittest

import torch

from littlebit.quantization import binary_quantize


class BinaryQuantizeTests(unittest.TestCase):
    def test_positive_values_map_to_positive_one(self):
        result = binary_quantize(torch.tensor([0.1, 2.0]))

        self.assertTrue(torch.equal(result, torch.ones(2)))

    def test_negative_values_map_to_negative_one(self):
        result = binary_quantize(torch.tensor([-0.1, -2.0]))

        self.assertTrue(torch.equal(result, -torch.ones(2)))

    def test_zero_maps_to_positive_one(self):
        result = binary_quantize(torch.tensor([0.0, -0.0]))

        self.assertTrue(torch.equal(result, torch.ones(2)))

    def test_mixed_values(self):
        result = binary_quantize(torch.tensor([-3.0, 0.0, 4.0]))

        self.assertTrue(torch.equal(result, torch.tensor([-1.0, 1.0, 1.0])))

    def test_preserves_shape_device_and_dtype(self):
        tensor = torch.tensor([[-2.0, 0.0], [1.0, 3.0]], dtype=torch.float64)

        result = binary_quantize(tensor)

        self.assertEqual(result.shape, tensor.shape)
        self.assertEqual(result.device, tensor.device)
        self.assertEqual(result.dtype, tensor.dtype)

    def test_does_not_modify_input(self):
        tensor = torch.tensor([-2.0, 0.0, 3.0])
        original = tensor.clone()

        binary_quantize(tensor)

        self.assertTrue(torch.equal(tensor, original))

    def test_rejects_non_floating_input(self):
        with self.assertRaises(TypeError):
            binary_quantize(torch.tensor([1, -1]))

    def test_rejects_nan_and_infinities(self):
        for bad_value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_value=bad_value), self.assertRaises(ValueError):
                binary_quantize(torch.tensor([-1.0, bad_value, 1.0]))


if __name__ == "__main__":
    unittest.main()
