import random
import sys
import unittest
from pathlib import Path

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import experiment_gemma_qat_output as qat_output  # noqa: E402


class QatOutputSeedingTests(unittest.TestCase):
    def test_calibration_seed_defaults_to_training_seed(self):
        args = qat_output.parse_args(["--seed", "42"])

        self.assertEqual(args.seed, 42)
        self.assertEqual(args.calibration_seed, 42)

    def test_explicit_calibration_seed_overrides_default(self):
        args = qat_output.parse_args(["--seed", "42", "--calibration-seed", "101"])

        self.assertEqual(args.seed, 42)
        self.assertEqual(args.calibration_seed, 101)

    def test_changing_calibration_seed_changes_document_order(self):
        order_42 = qat_output.select_document_order(100, 42)
        order_101 = qat_output.select_document_order(100, 101)

        self.assertNotEqual(order_42, order_101)
        self.assertEqual(sorted(order_42), list(range(100)))
        self.assertEqual(sorted(order_101), list(range(100)))

    def test_minibatch_sequence_is_invariant_to_calibration_seed(self):
        random.seed(42)
        torch.manual_seed(42)
        global_state_before = random.getstate()

        _ = qat_output.select_document_order(100, 42)
        rng_a = torch.Generator(device="cpu").manual_seed(42)
        seq_a = [
            qat_output.sample_minibatch_indices(torch, 6144, 256, rng_a)
            for _ in range(10)
        ]

        self.assertEqual(random.getstate(), global_state_before)

        _ = qat_output.select_document_order(100, 101)
        rng_b = torch.Generator(device="cpu").manual_seed(42)
        seq_b = [
            qat_output.sample_minibatch_indices(torch, 6144, 256, rng_b)
            for _ in range(10)
        ]

        for batch_a, batch_b in zip(seq_a, seq_b):
            self.assertTrue(torch.equal(batch_a, batch_b))


if __name__ == "__main__":
    unittest.main()
