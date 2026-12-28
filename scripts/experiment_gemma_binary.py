#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

LOGGER = logging.getLogger("littlebit.experiment_gemma_binary")

MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
PROJECTION_PATH = "model.layers.0.self_attn.q_proj"
RANK = 128
RESULT_PATH = Path(__file__).resolve().parents[1] / "experiments" / "gemma-qproj-rank128-binary.json"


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
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            U, V = low_rank_svd(weight, rank=RANK)
            low_rank_approximation = U @ V
            low_rank_error = (
                torch.linalg.norm(weight - low_rank_approximation, ord="fro")
                / torch.linalg.norm(weight, ord="fro")
            ).item()

            Uq = binary_quantize(U)
            Vq = binary_quantize(V)
            binary_approximation = Uq @ Vq
            binary_error = (
                torch.linalg.norm(weight - binary_approximation, ord="fro")
                / torch.linalg.norm(weight, ord="fro")
            ).item()
            additional_error = binary_error - low_rank_error

            original_parameter_count = weight.numel()
            factor_parameter_count = U.numel() + V.numel()
            theoretical_packed_storage_bits = factor_parameter_count
            theoretical_packed_storage_bytes = (factor_parameter_count + 7) // 8

            if device.type == "cuda":
                torch.cuda.synchronize(device)

        print(f"Projection: {PROJECTION_PATH}")
        print(f"U shape: {tuple(U.shape)}; dtype: {U.dtype}")
        print(f"V shape: {tuple(V.shape)}; dtype: {V.dtype}")
        print(f"Uq shape: {tuple(Uq.shape)}; dtype: {Uq.dtype}")
        print(f"Vq shape: {tuple(Vq.shape)}; dtype: {Vq.dtype}")
        print(f"Original parameter count: {original_parameter_count:,}")
        print(f"Factor parameter count: {factor_parameter_count:,}")
        print(f"Low-rank relative Frobenius error: {low_rank_error:.8f}")
        print(f"Binary relative Frobenius error: {binary_error:.8f}")
        print(f"Additional binary quantisation error: {additional_error:.8f}")
        print(
            "Theoretical packed binary storage (one bit/value): "
            f"{theoretical_packed_storage_bits:,} bits / "
            f"{theoretical_packed_storage_bytes:,} bytes "
            "(not actual tensor memory)"
        )

        result = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "compute_device": str(device),
            "projection_path": PROJECTION_PATH,
            "rank": RANK,
            "U_shape": list(U.shape),
            "V_shape": list(V.shape),
            "Uq_shape": list(Uq.shape),
            "Vq_shape": list(Vq.shape),
            "low_rank_relative_frobenius_error": low_rank_error,
            "binary_relative_frobenius_error": binary_error,
            "additional_binary_error": additional_error,
            "original_parameter_count": original_parameter_count,
            "factor_parameter_count": factor_parameter_count,
            "theoretical_packed_binary_storage_bits": theoretical_packed_storage_bits,
            "theoretical_packed_binary_storage_bytes": theoretical_packed_storage_bytes,
        }
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULT_PATH.open("w", encoding="utf-8") as result_file:
            json.dump(result, result_file, indent=2)
            result_file.write("\n")
        LOGGER.info("Results written to %s", RESULT_PATH)
    except (AttributeError, OSError, RuntimeError, ValueError, ImportError):
        LOGGER.exception(
            "Binary projection experiment failed. Check model access, "
            "authentication, revision, and available GPU memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
