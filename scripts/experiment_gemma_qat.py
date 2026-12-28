#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

LOGGER = logging.getLogger("littlebit.experiment_gemma_qat")

MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
PROJECTION_PATH = "model.layers.0.self_attn.q_proj"
RANK = 128
LEARNING_RATE = 0.001
OPTIMIZATION_STEPS = 500
RESULT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-qproj-rank128-qat.json"
)
CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-qproj-rank128-qat.pt"
)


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
        from littlebit.forward import littlebit_forward
        from littlebit.scaling import initialize_scaling_vectors
        from littlebit.ste import STEBinary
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
        U_initial, V_initial = low_rank_svd(weight, rank=RANK)

        u1_column, u2_initial, v1_initial, v2_initial = (
            initialize_scaling_vectors(U_initial, V_initial)
        )
        U = torch.nn.Parameter(U_initial.detach().clone())
        V = torch.nn.Parameter(V_initial.detach().clone())
        U_before_optimization = U.detach().clone()
        V_before_optimization = V.detach().clone()
        scales = (
            torch.nn.Parameter(u1_column.transpose(0, 1).detach().clone()),
            torch.nn.Parameter(u2_initial.detach().clone()),
            torch.nn.Parameter(v1_initial.detach().clone()),
            torch.nn.Parameter(v2_initial.detach().clone()),
        )
        u1, u2, v1, v2 = scales
        trainable_parameters = (U, V, *scales)

        def quantized_factors():
            return STEBinary.apply(U), STEBinary.apply(V)

        with torch.no_grad():
            Uq_initial, Vq_initial = quantized_factors()
            if not torch.all((Uq_initial == -1) | (Uq_initial == 1)).all():
                raise RuntimeError("U forward factor is not binary-valued")
            if not torch.all((Vq_initial == -1) | (Vq_initial == 1)).all():
                raise RuntimeError("V forward factor is not binary-valued")
            initial_approximation = littlebit_forward(
                torch.eye(weight.shape[1], dtype=weight.dtype, device=device),
                Uq_initial,
                Vq_initial,
                u1,
                u2,
                v1,
                v2,
            ).T
            initial_error = relative_frobenius_error(
                weight,
                initial_approximation,
                torch,
            ).item()
            initial_mse = torch.mean((weight - initial_approximation).square()).item()

        optimizer = torch.optim.Adam(
            trainable_parameters,
            lr=LEARNING_RATE,
        )
        identity = torch.eye(weight.shape[1], dtype=weight.dtype, device=device)
        for _ in range(OPTIMIZATION_STEPS):
            optimizer.zero_grad(set_to_none=True)
            Uq, Vq = quantized_factors()
            approximation = littlebit_forward(
                identity,
                Uq,
                Vq,
                u1,
                u2,
                v1,
                v2,
            ).T
            loss = torch.mean((weight - approximation).square())
            if not torch.isfinite(loss).item():
                raise RuntimeError("QAT loss became non-finite during optimization")
            loss.backward()
            if U.grad is None:
                raise RuntimeError("U did not receive a gradient during QAT")
            if V.grad is None:
                raise RuntimeError("V did not receive a gradient during QAT")
            optimizer.step()

        with torch.no_grad():
            Uq_final, Vq_final = quantized_factors()
            if not torch.all((Uq_final == -1) | (Uq_final == 1)).all():
                raise RuntimeError("U forward factor is not binary-valued")
            if not torch.all((Vq_final == -1) | (Vq_final == 1)).all():
                raise RuntimeError("V forward factor is not binary-valued")
            final_approximation = littlebit_forward(
                identity,
                Uq_final,
                Vq_final,
                u1,
                u2,
                v1,
                v2,
            ).T
            final_error = relative_frobenius_error(
                weight,
                final_approximation,
                torch,
            ).item()
            final_mse = torch.mean((weight - final_approximation).square()).item()
            if any(not parameter.requires_grad for parameter in trainable_parameters):
                raise RuntimeError("A QAT parameter is not trainable")
            if torch.equal(U, U_before_optimization):
                raise RuntimeError("U did not change during QAT optimization")
            if torch.equal(V, V_before_optimization):
                raise RuntimeError("V did not change during QAT optimization")
            torch.cuda.synchronize(device)

        percentage_improvement = (
            (initial_error - final_error) / initial_error * 100
            if initial_error != 0
            else 0.0
        )
        trainable_parameter_count = sum(
            parameter.numel() for parameter in trainable_parameters
        )

        checkpoint = {
            "U": U.detach().cpu(),
            "V": V.detach().cpu(),
            "u1": u1.detach().cpu(),
            "u2": u2.detach().cpu(),
            "v1": v1.detach().cpu(),
            "v2": v2.detach().cpu(),
            "metadata": {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "projection_path": PROJECTION_PATH,
                "rank": RANK,
            },
        }
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, CHECKPOINT_PATH)

        loaded_checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )
        expected_metadata = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "projection_path": PROJECTION_PATH,
            "rank": RANK,
        }
        loaded_metadata = loaded_checkpoint.get("metadata")
        if not isinstance(loaded_metadata, dict):
            raise RuntimeError("Checkpoint metadata is missing or invalid")
        for name, expected_value in expected_metadata.items():
            if loaded_metadata.get(name) != expected_value:
                raise RuntimeError(
                    f"Checkpoint metadata {name!r} is missing or incorrect: "
                    f"expected {expected_value!r}, got {loaded_metadata.get(name)!r}"
                )
        expected_shapes = {
            "U": (weight.shape[0], RANK),
            "V": (RANK, weight.shape[1]),
            "u1": (1, weight.shape[0]),
            "u2": (1, RANK),
            "v1": (RANK, 1),
            "v2": (1, weight.shape[1]),
        }
        for name, expected_shape in expected_shapes.items():
            tensor = loaded_checkpoint.get(name)
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected_shape:
                raise RuntimeError(
                    f"Checkpoint tensor {name} has an unexpected shape"
                )

        print(f"Projection: {PROJECTION_PATH}")
        print(f"Rank: {RANK}")
        print(f"Initial relative Frobenius error: {initial_error:.8f}")
        print(f"Final relative Frobenius error: {final_error:.8f}")
        print(f"Initial MSE: {initial_mse:.8f}")
        print(f"Final MSE: {final_mse:.8f}")
        print(f"Error improvement: {percentage_improvement:.2f}%")
        print(f"Trainable parameter count: {trainable_parameter_count:,}")
        print(f"Learning rate: {LEARNING_RATE}")
        print(f"Optimization steps: {OPTIMIZATION_STEPS}")
        print(f"Checkpoint: {CHECKPOINT_PATH}")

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
            "trainable_parameter_count": trainable_parameter_count,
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
            "QAT experiment failed. Check model access, authentication, "
            "revision, and available GPU memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
