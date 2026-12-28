#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

LOGGER = logging.getLogger("littlebit.experiment_gemma_scale_optimization")

MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
PROJECTION_PATH = "model.layers.0.self_attn.q_proj"
RANK = 128
LEARNING_RATE = 1e-2
OPTIMIZATION_STEPS = 500
RESULT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-qproj-rank128-scale-optimization.json"
)


def make_weight_approximation(Uq, Vq, u1, u2, v1, v2):
    scaled_left = u1.transpose(0, 1) * Uq * (v1.transpose(0, 1) * u2)
    scaled_right = Vq * v2
    return scaled_left @ scaled_right


def relative_frobenius_error(weight, approximation, torch):
    return (
        torch.linalg.norm(weight - approximation, ord="fro")
        / torch.linalg.norm(weight, ord="fro")
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )

    try:
        import torch
        from transformers import AutoModelForCausalLM
        from littlebit.decomposition import low_rank_svd
        from littlebit.quantization import binary_quantize
        from littlebit.scaling import initialize_scaling_vectors
    except (ImportError, RuntimeError):
        LOGGER.exception(
            "A required package is unavailable; use the project container."
        )
        return 1

    try:
        if torch.version.hip is None:
            LOGGER.error("This experiment requires a ROCm-enabled PyTorch build.")
            return 1
        if not torch.cuda.is_available():
            LOGGER.error("No ROCm GPU is visible to PyTorch.")
            return 1
        device = torch.device("cuda")
    except RuntimeError:
        LOGGER.exception("PyTorch could not initialize the ROCm device.")
        return 1

    LOGGER.info(
        "Loading %s at revision %s on %s",
        MODEL_ID,
        MODEL_REVISION,
        device,
    )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        model.to(device)
        model.eval()

        projection = model.model.layers[0].self_attn.q_proj
        weight = projection.weight.detach().to(dtype=torch.float32)
        U, V = low_rank_svd(weight, rank=RANK)
        Uq = binary_quantize(U).detach()
        Vq = binary_quantize(V).detach()
        Uq_before = Uq.clone()
        Vq_before = Vq.clone()

        u1_column, u2_initial, v1_initial, v2_initial = (
            initialize_scaling_vectors(U, V)
        )
        scales = (
            torch.nn.Parameter(u1_column.transpose(0, 1).detach().clone()),
            torch.nn.Parameter(u2_initial.detach().clone()),
            torch.nn.Parameter(v1_initial.detach().clone()),
            torch.nn.Parameter(v2_initial.detach().clone()),
        )
        u1, u2, v1, v2 = scales

        with torch.no_grad():
            initial_approximation = make_weight_approximation(
                Uq, Vq, u1, u2, v1, v2
            )
            initial_mse = torch.mean((weight - initial_approximation).square()).item()
            initial_error = relative_frobenius_error(
                weight,
                initial_approximation,
                torch,
            ).item()

        optimizer = torch.optim.Adam(scales, lr=LEARNING_RATE)
        for _ in range(OPTIMIZATION_STEPS):
            optimizer.zero_grad(set_to_none=True)
            approximation = make_weight_approximation(
                Uq, Vq, u1, u2, v1, v2
            )
            loss = torch.mean((weight - approximation).square())
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            final_approximation = make_weight_approximation(
                Uq, Vq, u1, u2, v1, v2
            )
            final_error = relative_frobenius_error(
                weight,
                final_approximation,
                torch,
            ).item()
            final_mse = torch.mean((weight - final_approximation).square()).item()
            if not torch.equal(Uq, Uq_before) or not torch.equal(Vq, Vq_before):
                raise RuntimeError("Binary factors changed during scale optimization")
            torch.cuda.synchronize(device)

        percentage_improvement = (
            (initial_error - final_error) / initial_error * 100
            if initial_error != 0
            else 0.0
        )
        scale_parameter_count = sum(scale.numel() for scale in scales)

        print(f"Projection: {PROJECTION_PATH}")
        print(f"Initial relative Frobenius error: {initial_error:.8f}")
        print(f"Final relative Frobenius error: {final_error:.8f}")
        print(f"Initial MSE: {initial_mse:.8f}")
        print(f"Final MSE: {final_mse:.8f}")
        print(f"Error improvement: {percentage_improvement:.2f}%")
        print(f"Optimized scale parameters: {scale_parameter_count:,}")
        print(f"Learning rate: {LEARNING_RATE}")
        print(f"Optimization steps: {OPTIMIZATION_STEPS}")

        result = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "compute_device": str(device),
            "projection_path": PROJECTION_PATH,
            "rank": RANK,
            "initial_relative_frobenius_error": initial_error,
            "final_relative_frobenius_error": final_error,
            "initial_mse": initial_mse,
            "final_mse": final_mse,
            "percentage_improvement": percentage_improvement,
            "optimized_scale_parameter_count": scale_parameter_count,
            "learning_rate": LEARNING_RATE,
            "optimization_steps": OPTIMIZATION_STEPS,
        }
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULT_PATH.open("w", encoding="utf-8") as result_file:
            json.dump(result, result_file, indent=2)
            result_file.write("\n")
        LOGGER.info("Results written to %s", RESULT_PATH)
    except (AttributeError, OSError, RuntimeError, ValueError, ImportError):
        LOGGER.exception(
            "Scale optimization failed. Check model access, authentication, "
            "revision, and available GPU memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
