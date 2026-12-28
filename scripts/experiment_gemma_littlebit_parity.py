#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

LOGGER = logging.getLogger("littlebit.experiment_gemma_littlebit_parity")

MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
PROJECTION_PATH = "model.model.layers.0.self_attn.q_proj"
RANK = 128
SVD_SEED = 2718
OFFICIAL_SCALE_SEED = 31415
LOCAL_SCALE_SEED = 31415
ACTIVATION_SEED = 16180
RESULT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-qproj-rank128-littlebit-parity.json"
)


def relative_frobenius_error(reference, approximation, torch):
    return (
        torch.linalg.vector_norm(reference - approximation)
        / torch.linalg.vector_norm(reference)
    ).item()


def local_rank_one_magnitude(matrix, torch):
    left, singular_values, right_h = torch.linalg.svd(
        matrix,
        full_matrices=False,
    )
    root = torch.sqrt(singular_values[0])
    return left[:, :1] * root, root * right_h[:1, :]


def official_rank_one_magnitude(matrix, torch):
    left, singular_values, right = torch.svd_lowrank(matrix, q=1)
    right_h = right.T
    root = torch.sqrt(singular_values[0])
    left_row = (left[:, :1] * root).T.contiguous()
    right_row = (root * right_h[:1, :]).contiguous()
    return left_row, right_row


def official_style_decomposition(weight, rank, torch):
    left_vectors, singular_values, right_vectors = torch.svd_lowrank(
        weight,
        q=rank,
    )
    sqrt_s = torch.sqrt(torch.diag(singular_values))[:, :rank]
    U = (left_vectors @ sqrt_s).contiguous()
    V = (sqrt_s.T @ right_vectors.T).contiguous()
    return U, V, singular_values


def official_scales(U, V, torch):
    v1, v2 = official_rank_one_magnitude(torch.abs(V), torch)
    u1, u2 = official_rank_one_magnitude(torch.abs(U), torch)
    return u1, u2, v1, v2


def local_scales(U, V, initialize_scaling_vectors):
    u1_column, u2, v1_column, v2 = initialize_scaling_vectors(U, V)
    return u1_column.T.contiguous(), u2, v1_column.T.contiguous(), v2


def effective_weight(Uq, Vq, scales, torch):
    u1_row, u2, v1_row, v2 = scales
    left = u1_row.T * Uq * (v1_row * u2)
    right = Vq * v2
    return left @ right


def comparison_metrics(reference, candidate, torch):
    difference = reference - candidate
    reference_norm = torch.linalg.vector_norm(reference)
    return {
        "relative_frobenius_difference": (
            torch.linalg.vector_norm(difference) / reference_norm
        ).item(),
        "mean_squared_difference": torch.mean(difference.square()).item(),
        "maximum_absolute_difference": difference.abs().max().item(),
    }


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
        from littlebit.quantization import binary_quantize
        from littlebit.scaling import initialize_scaling_vectors
    except (ImportError, RuntimeError):
        LOGGER.exception(
            "A required inference package is unavailable; "
            "rebuild the project container."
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

    try:
        torch.manual_seed(SVD_SEED)
        torch.cuda.manual_seed_all(SVD_SEED)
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
            local_U, local_V = low_rank_svd(weight, rank=RANK)
            exact_singular_values = torch.linalg.svdvals(weight)
            exact_approximation = local_U @ local_V

            torch.manual_seed(SVD_SEED)
            torch.cuda.manual_seed_all(SVD_SEED)
            official_U, official_V, randomized_singular_values = (
                official_style_decomposition(weight, RANK, torch)
            )
            randomized_approximation = official_U @ official_V

            exact_error = relative_frobenius_error(
                weight,
                exact_approximation,
                torch,
            )
            randomized_error = relative_frobenius_error(
                weight,
                randomized_approximation,
                torch,
            )
            exact_energy = (
                exact_singular_values[:RANK].square().sum()
                / exact_singular_values.square().sum()
            ).item() * 100
            randomized_energy = (
                randomized_singular_values.square().sum()
                / torch.linalg.vector_norm(weight).square()
            ).item() * 100

            torch.manual_seed(LOCAL_SCALE_SEED)
            torch.cuda.manual_seed_all(LOCAL_SCALE_SEED)
            local_U_scales = local_scales(
                local_U,
                local_V,
                initialize_scaling_vectors,
            )

            torch.manual_seed(OFFICIAL_SCALE_SEED)
            torch.cuda.manual_seed_all(OFFICIAL_SCALE_SEED)
            official_U_scales = official_scales(
                official_U,
                official_V,
                torch,
            )

            local_Uq = binary_quantize(local_U)
            local_Vq = binary_quantize(local_V)
            official_Uq = binary_quantize(official_U)
            official_Vq = binary_quantize(official_V)
            local_scaled_weight = effective_weight(
                local_Uq,
                local_Vq,
                local_U_scales,
                torch,
            )
            official_scaled_weight = effective_weight(
                official_Uq,
                official_Vq,
                official_U_scales,
                torch,
            )
            scaled_initialization_difference = comparison_metrics(
                local_scaled_weight,
                official_scaled_weight,
                torch,
            )

            # Isolate forward parity with shared binary factors and shared
            # scale values, mapped to each implementation's v1 orientation.
            u1_row, u2_row, v1_row, v2_row = local_U_scales
            local_forward_scales = (
                u1_row,
                u2_row,
                v1_row.T.contiguous(),
                v2_row,
            )
            shared_binary_U = binary_quantize(local_U)
            shared_binary_V = binary_quantize(local_V)
            identity = torch.eye(weight.shape[1], device=device, dtype=torch.float32)
            local_forward_weight = littlebit_forward(
                identity,
                shared_binary_U,
                shared_binary_V,
                *local_forward_scales,
            ).T
            official_forward_weight = effective_weight(
                shared_binary_U,
                shared_binary_V,
                local_U_scales,
                torch,
            )
            forward_weight_difference = comparison_metrics(
                local_forward_weight,
                official_forward_weight,
                torch,
            )

            generator = torch.Generator(device="cpu").manual_seed(ACTIVATION_SEED)
            activations = torch.randn(
                (4, weight.shape[1]),
                generator=generator,
                dtype=torch.float32,
            ).to(device)
            local_output = littlebit_forward(
                activations,
                shared_binary_U,
                shared_binary_V,
                *local_forward_scales,
            )
            official_output = activations @ official_forward_weight.T
            if projection.bias is not None:
                bias = projection.bias.detach().to(device=device, dtype=torch.float32)
                local_output = local_output + bias
                official_output = official_output + bias
            forward_output_difference = comparison_metrics(
                local_output,
                official_output,
                torch,
            )
            torch.cuda.synchronize(device)

        result = {
            "configuration": {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "projection_path": PROJECTION_PATH,
                "rank": RANK,
                "weight_dtype": str(weight.dtype),
                "compute_device": str(device),
                "seeds": {
                    "svd_lowrank": SVD_SEED,
                    "local_scale_initialization": LOCAL_SCALE_SEED,
                    "official_scale_initialization": OFFICIAL_SCALE_SEED,
                    "activation_batch": ACTIVATION_SEED,
                },
                "official_reference_commit": "42d658b0c79f76450b34b6a3547462c7cdc3e1a0",
                "local_decomposition_algorithm": "torch.linalg.svd",
                "official_style_decomposition_algorithm": "torch.svd_lowrank",
            },
            "decomposition": {
                "local_exact_svd": {
                    "relative_frobenius_error": exact_error,
                    "retained_singular_value_energy_percent": exact_energy,
                    "U_shape": list(local_U.shape),
                    "V_shape": list(local_V.shape),
                    "factor_parameter_count": local_U.numel() + local_V.numel(),
                },
                "official_style_randomized_svd": {
                    "relative_frobenius_error": randomized_error,
                    "retained_singular_value_energy_percent": randomized_energy,
                    "U_shape": list(official_U.shape),
                    "V_shape": list(official_V.shape),
                    "factor_parameter_count": official_U.numel() + official_V.numel(),
                },
            },
            "scale_initialization": {
                "local_shapes": {
                    "u1_column": list(local_U_scales[0].T.shape),
                    "u2": list(local_U_scales[1].shape),
                    "v1_column": list(local_U_scales[2].T.shape),
                    "v2": list(local_U_scales[3].shape),
                },
                "official_shapes": {
                    "u1": list(official_U_scales[0].shape),
                    "u2": list(official_U_scales[1].shape),
                    "v1": list(official_U_scales[2].shape),
                    "v2": list(official_U_scales[3].shape),
                },
                "orientation_mapping": {
                    "local_u1_column_to_official_row": "u1_column.T",
                    "local_v1_column_to_official_row": "v1_column.T",
                },
                "scaled_binary_weight_difference": scaled_initialization_difference,
            },
            "forward_parity_shared_factors": {
                "binary_U_shape": list(shared_binary_U.shape),
                "binary_V_shape": list(shared_binary_V.shape),
                "effective_weight_difference": forward_weight_difference,
                "activation_shape": list(activations.shape),
                "bias_included": projection.bias is not None,
                "output_difference": forward_output_difference,
            },
        }

        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULT_PATH.open("w", encoding="utf-8") as result_file:
            json.dump(result, result_file, indent=2)
            result_file.write("\n")

        LOGGER.info("Exact SVD error: %.8f", exact_error)
        LOGGER.info("Official-style randomized SVD error: %.8f", randomized_error)
        LOGGER.info(
            "Scaled initialization weight difference: %.8f",
            scaled_initialization_difference["relative_frobenius_difference"],
        )
        LOGGER.info(
            "Shared-factor forward output difference: %.8f",
            forward_output_difference["relative_frobenius_difference"],
        )
        LOGGER.info("Parity results written to %s", RESULT_PATH)
    except (AttributeError, OSError, RuntimeError, ValueError, ImportError):
        LOGGER.exception(
            "LittleBit parity experiment failed. Check model access, "
            "authentication, revision, and available GPU memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
