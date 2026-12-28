#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

LOGGER = logging.getLogger("littlebit.experiment_gemma_scaled_binary")

MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
PROJECTION_PATH = "model.layers.0.self_attn.q_proj"
RANK = 128
RESULT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-qproj-rank128-scaled-binary.json"
)


def relative_frobenius_error(reference, approximation):
    return (
        torch.linalg.norm(reference - approximation, ord="fro")
        / torch.linalg.norm(reference, ord="fro")
    ).item()


def main() -> int:
    global torch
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

        with torch.no_grad():
            U, V = low_rank_svd(weight, rank=RANK)
            Uq = binary_quantize(U)
            Vq = binary_quantize(V)
            u1_column, u2, v1, v2 = initialize_scaling_vectors(U, V)
            u1_row = u1_column.transpose(0, 1)

            rank_128_approximation = U @ V
            binary_approximation = Uq @ Vq
            scaled_left = u1_row.transpose(0, 1) * Uq * (v1.transpose(0, 1) * u2)
            scaled_right = Vq * v2
            scaled_binary_approximation = scaled_left @ scaled_right

            test_input = torch.randn(
                (2, weight.shape[1]),
                dtype=torch.float32,
                device=device,
            )
            forward_output = littlebit_forward(
                test_input,
                Uq,
                Vq,
                u1_row,
                u2,
                v1,
                v2,
            )
            matrix_output = test_input @ scaled_binary_approximation.T
            if not torch.allclose(
                forward_output,
                matrix_output,
                atol=1e-4,
                rtol=1e-4,
            ):
                raise RuntimeError(
                    "littlebit_forward output does not match the scaled "
                    "effective matrix multiplication"
                )

            rank_128_error = relative_frobenius_error(
                weight,
                rank_128_approximation,
            )
            binary_error = relative_frobenius_error(weight, binary_approximation)
            scaled_binary_error = relative_frobenius_error(
                weight,
                scaled_binary_approximation,
            )
            binary_additional_error = binary_error - rank_128_error
            scaled_additional_error = scaled_binary_error - rank_128_error
            scaling_improvement = binary_error - scaled_binary_error

            original_parameter_count = weight.numel()
            factor_parameter_count = U.numel() + V.numel()
            theoretical_packed_storage_bits = Uq.numel() + Vq.numel()
            theoretical_packed_storage_bytes = (
                theoretical_packed_storage_bits + 7
            ) // 8
            scale_parameter_count = (
                u1_row.numel() + u2.numel() + v1.numel() + v2.numel()
            )

            torch.cuda.synchronize(device)

        print(f"Projection: {PROJECTION_PATH}")
        print(f"Uq shape: {tuple(Uq.shape)}; dtype: {Uq.dtype}")
        print(f"Vq shape: {tuple(Vq.shape)}; dtype: {Vq.dtype}")
        print(f"u1 row shape: {tuple(u1_row.shape)}; dtype: {u1_row.dtype}")
        print(f"u2 shape: {tuple(u2.shape)}; dtype: {u2.dtype}")
        print(f"v1 shape: {tuple(v1.shape)}; dtype: {v1.dtype}")
        print(f"v2 shape: {tuple(v2.shape)}; dtype: {v2.dtype}")
        print(f"Rank-128 SVD relative Frobenius error: {rank_128_error:.8f}")
        print(f"Binary relative Frobenius error: {binary_error:.8f}")
        print(f"Scaled binary relative Frobenius error: {scaled_binary_error:.8f}")
        print(f"Additional error before scaling: {binary_additional_error:.8f}")
        print(f"Additional error after scaling: {scaled_additional_error:.8f}")
        print(f"Scaling improvement: {scaling_improvement:.8f}")
        print(f"Original parameter count: {original_parameter_count:,}")
        print(f"Factor parameter count: {factor_parameter_count:,}")
        print(
            "Theoretical packed binary storage, excluding scales "
            f"(one bit/value; not actual tensor memory): "
            f"{theoretical_packed_storage_bits:,} bits / "
            f"{theoretical_packed_storage_bytes:,} bytes"
        )
        print(f"Scale parameter count: {scale_parameter_count:,}")

        result = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "compute_device": str(device),
            "projection_path": PROJECTION_PATH,
            "rank": RANK,
            "Uq_shape": list(Uq.shape),
            "Vq_shape": list(Vq.shape),
            "u1_shape": list(u1_row.shape),
            "u2_shape": list(u2.shape),
            "v1_shape": list(v1.shape),
            "v2_shape": list(v2.shape),
            "rank_128_relative_frobenius_error": rank_128_error,
            "binary_relative_frobenius_error": binary_error,
            "scaled_binary_relative_frobenius_error": scaled_binary_error,
            "additional_binary_error_before_scaling": binary_additional_error,
            "additional_binary_error_after_scaling": scaled_additional_error,
            "scaling_improvement": scaling_improvement,
            "original_parameter_count": original_parameter_count,
            "factor_parameter_count": factor_parameter_count,
            "theoretical_packed_binary_storage_bits": theoretical_packed_storage_bits,
            "theoretical_packed_binary_storage_bytes": theoretical_packed_storage_bytes,
            "scale_parameter_count": scale_parameter_count,
        }
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULT_PATH.open("w", encoding="utf-8") as result_file:
            json.dump(result, result_file, indent=2)
            result_file.write("\n")
        LOGGER.info("Results written to %s", RESULT_PATH)
    except (AttributeError, OSError, RuntimeError, ValueError, ImportError):
        LOGGER.exception(
            "Scaled binary projection experiment failed. Check model access, "
            "authentication, revision, and available GPU memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
