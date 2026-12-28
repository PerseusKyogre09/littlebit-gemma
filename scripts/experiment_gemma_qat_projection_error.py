#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

LOGGER = logging.getLogger("littlebit.experiment_gemma_qat_projection_error")

MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "test"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
PROJECTION_PATH = "model.model.layers.0.self_attn.q_proj"
RANK = 128
DEFAULT_SAMPLE_TOKENS = 512
CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-qproj-rank128-qat.pt"
)
RESULT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-qproj-rank128-precision-comparison.json"
)


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-tokens",
        type=int,
        default=DEFAULT_SAMPLE_TOKENS,
        help="Number of initial WikiText tokens used as the model input.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device; ROCm devices use PyTorch's 'cuda' interface.",
    )
    args = parser.parse_args()
    if args.sample_tokens < 1:
        parser.error("--sample-tokens must be positive.")
    return args


def output_metrics(original, compressed, torch):
    original = original.float().reshape(-1)
    compressed = compressed.float().reshape(-1)
    difference = original - compressed
    original_norm = torch.linalg.vector_norm(original)
    compressed_norm = torch.linalg.vector_norm(compressed)
    if original_norm.item() == 0 or compressed_norm.item() == 0:
        raise ValueError(
            "Cannot calculate relative error or cosine similarity when an "
            "output norm is zero"
        )
    return {
        "original_mean": original.mean().item(),
        "original_std": original.std(unbiased=False).item(),
        "original_rms": torch.sqrt(torch.mean(original.square())).item(),
        "compressed_mean": compressed.mean().item(),
        "compressed_std": compressed.std(unbiased=False).item(),
        "compressed_rms": torch.sqrt(torch.mean(compressed.square())).item(),
        "mean_squared_error": torch.mean(difference.square()).item(),
        "relative_frobenius_error": (
            torch.linalg.vector_norm(difference) / original_norm
        ).item(),
        "cosine_similarity": (
            torch.dot(original, compressed) / (original_norm * compressed_norm)
        ).item(),
        "maximum_absolute_difference": difference.abs().max().item(),
    }


def main() -> int:
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    args = parse_args()

    try:
        import torch
        import torch.nn.functional as functional
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from experiment_gemma_qat_perplexity import make_littlebit_projection
        from littlebit.forward import littlebit_forward
        from littlebit.quantization import binary_quantize
    except (ImportError, RuntimeError):
        LOGGER.exception(
            "A required inference package is unavailable; "
            "rebuild the project container."
        )
        return 1

    try:
        gpu_available = torch.cuda.is_available()
        if args.device == "cuda" and not gpu_available:
            LOGGER.error("GPU was required, but PyTorch cannot access one.")
            return 1
        if args.device == "auto":
            device = torch.device("cuda" if gpu_available else "cpu")
            if device.type == "cpu":
                LOGGER.warning("No GPU detected; running diagnostic on CPU.")
        else:
            device = torch.device(args.device)
    except RuntimeError:
        LOGGER.exception("PyTorch could not initialize the inference device.")
        return 1

    try:
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )
        expected_metadata = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "projection_path": "model.layers.0.self_attn.q_proj",
            "rank": RANK,
        }
        metadata = checkpoint.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("QAT checkpoint metadata is missing or invalid")
        for name, expected in expected_metadata.items():
            if metadata.get(name) != expected:
                raise ValueError(
                    f"Checkpoint metadata {name!r} mismatch: expected "
                    f"{expected!r}, got {metadata.get(name)!r}"
                )

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            torch_dtype=(
                torch.bfloat16 if device.type == "cuda" else torch.float32
            ),
            attn_implementation="eager",
        )
        model.to(device)
        model.eval()

        projection = model.model.layers[0].self_attn.q_proj
        out_features, in_features = projection.weight.shape
        expected_shapes = {
            "U": (out_features, RANK),
            "V": (RANK, in_features),
            "u1": (1, out_features),
            "u2": (1, RANK),
            "v1": (RANK, 1),
            "v2": (1, in_features),
        }
        for name, shape in expected_shapes.items():
            tensor = checkpoint.get(name)
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"Checkpoint tensor {name!r} is missing")
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"Checkpoint tensor {name!r} has shape "
                    f"{tuple(tensor.shape)}, expected {shape}"
                )
            if not tensor.is_floating_point():
                raise ValueError(f"Checkpoint tensor {name!r} is not floating point")

        dataset = load_dataset(
            DATASET_ID,
            DATASET_CONFIG,
            split=DATASET_SPLIT,
            revision=DATASET_REVISION,
        )
        text = "\n\n".join(value for value in dataset["text"] if value)
        input_ids = tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"]
        sample = input_ids[:, : args.sample_tokens].to(device)
        if sample.shape[-1] == 0:
            raise ValueError("Tokenized dataset is empty")

        captured_inputs = []
        hook = projection.register_forward_pre_hook(
            lambda _module, inputs: captured_inputs.append(
                inputs[0].detach().clone()
            )
        )
        with torch.inference_mode():
            model(input_ids=sample)
        hook.remove()
        if not captured_inputs:
            raise RuntimeError("q_proj input hook did not capture a tensor")
        hidden_states = captured_inputs[0]

        with torch.inference_mode():
            original_output = functional.linear(
                hidden_states,
                projection.weight,
                projection.bias,
            ).float()

            U = checkpoint["U"].to(device=device, dtype=torch.float32)
            V = checkpoint["V"].to(device=device, dtype=torch.float32)
            Uq_fp32 = binary_quantize(U)
            Vq_fp32 = binary_quantize(V)
            u1_fp32 = checkpoint["u1"].to(device=device, dtype=torch.float32)
            u2_fp32 = checkpoint["u2"].to(device=device, dtype=torch.float32)
            v1_fp32 = checkpoint["v1"].to(device=device, dtype=torch.float32)
            v2_fp32 = checkpoint["v2"].to(device=device, dtype=torch.float32)
            compressed_fp32 = littlebit_forward(
                hidden_states.float().reshape(-1, hidden_states.shape[-1]),
                Uq_fp32,
                Vq_fp32,
                u1_fp32,
                u2_fp32,
                v1_fp32,
                v2_fp32,
            )
            if projection.bias is not None:
                compressed_fp32 = compressed_fp32 + projection.bias.float()
            compressed_fp32 = compressed_fp32.reshape(
                *hidden_states.shape[:-1],
                compressed_fp32.shape[-1],
            )

            compressed_projection = make_littlebit_projection(
                torch,
                checkpoint,
                device,
                projection.weight.dtype,
                projection.bias,
            )
            compressed_bf16 = compressed_projection(hidden_states).float()
            fp32_metrics = output_metrics(original_output, compressed_fp32, torch)
            bf16_metrics = output_metrics(original_output, compressed_bf16, torch)
            fp32_norm = torch.linalg.vector_norm(compressed_fp32.reshape(-1))
            if fp32_norm.item() == 0:
                raise ValueError(
                    "Cannot calculate FP32/BF16 relative difference when "
                    "the FP32 compressed output norm is zero"
                )
            fp32_bf16_relative_difference = (
                torch.linalg.vector_norm(
                    (compressed_fp32 - compressed_bf16).reshape(-1)
                )
                / fp32_norm
            ).item()

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for name, value in fp32_metrics.items():
            LOGGER.info("FP32 %s: %.8f", name, value)
        for name, value in bf16_metrics.items():
            LOGGER.info("BF16 %s: %.8f", name, value)
        LOGGER.info(
            "FP32/BF16 compressed relative Frobenius difference: %.8f",
            fp32_bf16_relative_difference,
        )
        LOGGER.info("Captured hidden-state shape: %s", tuple(hidden_states.shape))
        LOGGER.info("Sample token count: %d", sample.shape[-1])

        result = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "dataset_id": DATASET_ID,
            "dataset_config": DATASET_CONFIG,
            "dataset_split": DATASET_SPLIT,
            "dataset_revision": DATASET_REVISION,
            "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
            "checkpoint_path": str(CHECKPOINT_PATH),
            "projection_path": PROJECTION_PATH,
            "rank": RANK,
            "sample_token_count": sample.shape[-1],
            "sample_start_token": 0,
            "device": str(device),
            "precision": str(projection.weight.dtype),
            "captured_hidden_state_shape": list(hidden_states.shape),
            "output_shape": list(original_output.shape),
            "fp32_metrics": fp32_metrics,
            "bf16_metrics": bf16_metrics,
            "fp32_bf16_relative_frobenius_difference": fp32_bf16_relative_difference,
        }
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULT_PATH.open("w", encoding="utf-8") as result_file:
            json.dump(result, result_file, indent=2)
            result_file.write("\n")
        LOGGER.info("Comparison results written to %s", RESULT_PATH)
    except (OSError, RuntimeError, ValueError, ImportError, AttributeError):
        LOGGER.exception(
            "Projection comparison failed. Check model/checkpoint/dataset "
            "access, authentication, revisions, and available memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
