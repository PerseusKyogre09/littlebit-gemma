#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

LOGGER = logging.getLogger("littlebit.experiment_gemma_projection")

MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
PROJECTION_PATH = "model.layers.0.self_attn.q_proj"
RANK = 128
RESULT_PATH = Path(__file__).resolve().parents[1] / "experiments" / "gemma-qproj-rank128-svd.json"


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
        original_weight = projection.weight
        weight = original_weight.detach().to(dtype=torch.float32)

        with torch.no_grad():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            left, right = low_rank_svd(weight, rank=RANK)
            approximation = left @ right

            original_parameter_count = weight.numel()
            factor_parameter_count = left.numel() + right.numel()
            compression_ratio = original_parameter_count / factor_parameter_count
            parameter_reduction_percent = (
                1 - factor_parameter_count / original_parameter_count
            ) * 100
            reconstruction_error = (
                torch.linalg.norm(weight - approximation, ord="fro")
                / torch.linalg.norm(weight, ord="fro")
            ).item()

            retained_energy_percent = (
                1.0 - reconstruction_error**2
            ) * 100

            if device.type == "cuda":
                torch.cuda.synchronize(device)

        print(f"Projection: {PROJECTION_PATH}")
        print(f"Original weight shape: {tuple(weight.shape)}")
        print(f"Original weight dtype: {weight.dtype}")
        print(f"Left factor shape: {tuple(left.shape)}")
        print(f"Left factor dtype: {left.dtype}")
        print(f"Right factor shape: {tuple(right.shape)}")
        print(f"Right factor dtype: {right.dtype}")
        print(f"Original parameters: {original_parameter_count:,}")
        print(f"Factor parameters: {factor_parameter_count:,}")
        print(f"Compression ratio: {compression_ratio:.4f}×")
        print(f"Parameter reduction: {parameter_reduction_percent:.2f}%")
        print(f"Relative Frobenius error: {reconstruction_error:.8f}")
        print(f"Retained squared singular-value energy: {retained_energy_percent:.4f}%")

        result = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "compute_device": str(device),
            "projection_path": PROJECTION_PATH,
            "rank": RANK,
            "original_weight_shape": list(weight.shape),
            "original_weight_dtype": str(original_weight.dtype),
            "left_factor_shape": list(left.shape),
            "left_factor_dtype": str(left.dtype),
            "right_factor_shape": list(right.shape),
            "right_factor_dtype": str(right.dtype),
            "original_parameter_count": original_parameter_count,
            "factor_parameter_count": factor_parameter_count,
            "compression_ratio": compression_ratio,
            "parameter_reduction_percent": parameter_reduction_percent,
            "relative_frobenius_error": reconstruction_error,
            "retained_squared_singular_value_energy_percent": retained_energy_percent,
        }
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULT_PATH.open("w", encoding="utf-8") as result_file:
            json.dump(result, result_file, indent=2)
            result_file.write("\n")
        LOGGER.info("Results written to %s", RESULT_PATH)
    except (AttributeError, OSError, RuntimeError, ValueError, ImportError):
        LOGGER.exception(
            "Projection experiment failed. Check model access, "
            "authentication, revision, and available GPU memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
