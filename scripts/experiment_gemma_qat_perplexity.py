#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

LOGGER = logging.getLogger("littlebit.experiment_gemma_qat_perplexity")

MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
PROJECTION_PATH = "model.layers.0.self_attn.q_proj"
CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-qproj-rank128-qat.pt"
)
RESULT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-270m-littlebit-qproj-rank128-wikitext2-ppl.json"
)
CONTROL_RESULT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-270m-bf16-wikitext2-control-ppl.json"
)
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "test"
BASELINE_REFERENCE_PPL = 44.964999


def make_littlebit_projection(torch, checkpoint, device, dtype, bias):
    from littlebit.forward import littlebit_forward
    from littlebit.quantization import binary_quantize

    class LittleBitProjection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name in ("U", "V"):
                self.register_buffer(name, checkpoint[name].to(device=device))
            for name in ("u1", "u2", "v1", "v2"):
                self.register_buffer(
                    name,
                    checkpoint[name].to(device=device, dtype=dtype),
                )
            self.register_buffer(
                "bias",
                None if bias is None else bias.detach().to(device=device, dtype=dtype),
            )

        def forward(self, x):
            input_shape = x.shape
            flattened_x = x.reshape(-1, input_shape[-1]).to(dtype=dtype)
            Uq = binary_quantize(self.U).to(dtype=dtype)
            Vq = binary_quantize(self.V).to(dtype=dtype)
            output = littlebit_forward(
                flattened_x,
                Uq,
                Vq,
                self.u1,
                self.u2,
                self.v1,
                self.v2,
            )
            if self.bias is not None:
                output = output + self.bias
            return output.reshape(*input_shape[:-1], output.shape[-1])

    return LittleBitProjection()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-revision",
        default="main",
        help="Dataset branch, tag, or commit.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device; ROCm devices use PyTorch's 'cuda' interface.",
    )
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument(
        "--original-model",
        action="store_true",
        help="Evaluate the unmodified BF16 model as a control.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_PATH,
        help="Path to the QAT checkpoint.",
    )
    parser.add_argument(
        "--result-path",
        type=Path,
        default=RESULT_PATH,
        help="Path for the QAT evaluation JSON result.",
    )
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive.")
    if args.context_length < 1:
        parser.error("--context-length must be positive.")
    if args.stride > args.context_length:
        parser.error("--stride must not exceed --context-length.")
    return args


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    args = parse_args()

    try:
        import torch
        from datasets import load_dataset
        from huggingface_hub import HfApi
        from transformers import AutoModelForCausalLM, AutoTokenizer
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
                LOGGER.warning("No GPU detected; running evaluation on CPU.")
        else:
            device = torch.device(args.device)
    except RuntimeError:
        LOGGER.exception("PyTorch could not initialize the requested device.")
        return 1

    if args.dataset_revision == "main":
        LOGGER.warning(
            "Dataset revision 'main' can change; use --dataset-revision "
            "with a commit hash to reproduce."
        )
    LOGGER.info("Baseline reference perplexity (not newly measured): %.6f", BASELINE_REFERENCE_PPL)
    LOGGER.info(
        "Loading model %s at revision %s on %s",
        MODEL_ID,
        MODEL_REVISION,
        device,
    )

    try:
        checkpoint = None
        metadata = None
        if not args.original_model:
            checkpoint = torch.load(
                args.checkpoint,
                map_location="cpu",
                weights_only=True,
            )
            expected_metadata = {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "projection_path": PROJECTION_PATH,
                "rank": 128,
            }
            metadata = checkpoint.get("metadata")
            if not isinstance(metadata, dict):
                raise ValueError("QAT checkpoint metadata is missing or invalid")
            for key, expected_value in expected_metadata.items():
                if metadata.get(key) != expected_value:
                    raise ValueError(
                        f"QAT checkpoint metadata {key!r} mismatch: expected "
                        f"{expected_value!r}, got {metadata.get(key)!r}"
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

        rank = None
        if not args.original_model:
            projection = model.model.layers[0].self_attn.q_proj
            original_weight = projection.weight
            out_features, in_features = original_weight.shape
            rank = metadata["rank"]
            expected_shapes = {
                "U": (out_features, rank),
                "V": (rank, in_features),
                "u1": (1, out_features),
                "u2": (1, rank),
                "v1": (rank, 1),
                "v2": (1, in_features),
            }
            for name, shape in expected_shapes.items():
                tensor = checkpoint.get(name)
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError(f"QAT checkpoint tensor {name!r} is missing")
                if tuple(tensor.shape) != shape:
                    raise ValueError(
                        f"QAT checkpoint tensor {name!r} has shape "
                        f"{tuple(tensor.shape)}, expected {shape}"
                    )
                if not tensor.is_floating_point():
                    raise ValueError(f"QAT checkpoint tensor {name!r} is not floating point")

            replacement = make_littlebit_projection(
                torch,
                checkpoint,
                device,
                original_weight.dtype,
                projection.bias,
            )
            model.model.layers[0].self_attn.q_proj = replacement

        dataset_info = HfApi().dataset_info(
            repo_id=DATASET_ID,
            revision=args.dataset_revision,
        )
        dataset_commit_sha = dataset_info.sha
        LOGGER.info(
            "Loading dataset %s (%s, %s) at revision %s",
            DATASET_ID,
            DATASET_CONFIG,
            DATASET_SPLIT,
            dataset_commit_sha,
        )
        dataset = load_dataset(
            DATASET_ID,
            DATASET_CONFIG,
            split=DATASET_SPLIT,
            revision=dataset_commit_sha,
        )
        text = "\n\n".join(
            value for value in dataset["text"] if value
        )
        input_ids = tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"]
        total_tokens = input_ids.shape[-1]
        if total_tokens < 2:
            LOGGER.error("Dataset produced fewer than two tokens to evaluate.")
            return 1

        max_length = getattr(
            model.config,
            "max_position_embeddings",
            getattr(
                getattr(model.config, "text_config", None),
                "max_position_embeddings",
                getattr(model.config, "max_sequence_length", None),
            ),
        )
        if max_length is None:
            LOGGER.error("Could not determine the model's maximum context length.")
            return 1
        if args.context_length > max_length:
            LOGGER.error(
                "Requested context length %d exceeds the model maximum %d.",
                args.context_length,
                max_length,
            )
            return 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        nll_sum = 0.0
        evaluated_tokens = 0
        previous_end = 0
        evaluation_start = time.perf_counter()

        with torch.inference_mode():
            for begin in range(0, total_tokens, args.stride):
                end = min(begin + args.context_length, total_tokens)
                target_length = end - previous_end
                window_ids = input_ids[:, begin:end].to(device)
                labels = window_ids.clone()
                if target_length < labels.shape[-1]:
                    labels[:, :-target_length] = -100
                outputs = model(input_ids=window_ids, labels=labels)
                target_count = int((labels[:, 1:] != -100).sum().item())
                nll_sum += outputs.loss.item() * target_count
                evaluated_tokens += target_count
                previous_end = end
                if end == total_tokens:
                    break

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        evaluation_seconds = time.perf_counter() - evaluation_start
        if evaluated_tokens == 0:
            LOGGER.error("No target tokens were evaluated.")
            return 1

        mean_nll = nll_sum / evaluated_tokens
        perplexity = math.exp(mean_nll)
        tokens_per_second = evaluated_tokens / evaluation_seconds
        peak_gpu_memory = None
        if device.type == "cuda":
            peak_gpu_memory = {
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            }

        resolved_model_revision = (
            getattr(model.config, "_commit_hash", None) or MODEL_REVISION
        )
        dataset_fingerprint = getattr(dataset, "_fingerprint", None)
        LOGGER.info("Model revision: %s", resolved_model_revision)
        LOGGER.info("Dataset commit SHA: %s", dataset_commit_sha)
        LOGGER.info("Dataset fingerprint: %s", dataset_fingerprint)
        if args.original_model:
            LOGGER.info("Evaluation mode: original BF16 model control")
        else:
            LOGGER.info("Modified projection: %s", PROJECTION_PATH)
            LOGGER.info("Checkpoint: %s (rank %d)", args.checkpoint, rank)
        LOGGER.info("Effective context length: %d", args.context_length)
        LOGGER.info("Evaluated token count: %s", f"{evaluated_tokens:,}")
        LOGGER.info("Mean NLL: %.6f", mean_nll)
        LOGGER.info("Perplexity: %.6f", perplexity)
        LOGGER.info("Evaluation time: %.3f seconds", evaluation_seconds)
        LOGGER.info("Evaluation tokens per second: %.2f", tokens_per_second)
        LOGGER.info(
            "Baseline reference perplexity (not newly measured): %.6f",
            BASELINE_REFERENCE_PPL,
        )

        result = {
            "configuration": {
                "model_id": MODEL_ID,
                "model_revision": resolved_model_revision,
                "requested_model_revision": MODEL_REVISION,
                "dataset_id": DATASET_ID,
                "dataset_config": DATASET_CONFIG,
                "dataset_split": DATASET_SPLIT,
                "dataset_revision": dataset_commit_sha,
                "requested_dataset_revision": args.dataset_revision,
                "dataset_fingerprint": dataset_fingerprint,
                "device": str(device),
                "precision": str(next(model.parameters()).dtype),
                "stride": args.stride,
                "context_length": args.context_length,
                "evaluation_mode": (
                    "original_model" if args.original_model else "qat_projection"
                ),
                "original_model": args.original_model,
                "modified_projection": None if args.original_model else PROJECTION_PATH,
                "checkpoint_path": None if args.original_model else str(args.checkpoint),
                "rank": rank,
            },
            "mean_nll": mean_nll,
            "perplexity": perplexity,
            "baseline_reference_perplexity": BASELINE_REFERENCE_PPL,
            "evaluated_token_count": evaluated_tokens,
            "evaluation_time_seconds": evaluation_seconds,
            "tokens_per_second": tokens_per_second,
            "peak_gpu_memory": peak_gpu_memory,
        }
        result_path = (
            CONTROL_RESULT_PATH if args.original_model else args.result_path
        )
        result_path.parent.mkdir(parents=True, exist_ok=True)
        with result_path.open("w", encoding="utf-8") as result_file:
            json.dump(result, result_file, indent=2)
            result_file.write("\n")
        LOGGER.info("Evaluation results written to %s", result_path)
    except (OSError, RuntimeError, ValueError, ImportError, AttributeError):
        LOGGER.exception(
            "QAT perplexity evaluation failed. Check model/checkpoint/dataset "
            "access, authentication, revisions, and available memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
