#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

LOGGER = logging.getLogger("littlebit.perplexity")

DEFAULT_MODEL = "google/gemma-3-270m-it"
DEFAULT_DATASET = "Salesforce/wikitext"
DEFAULT_DATASET_CONFIG = "wikitext-2-raw-v1"
DEFAULT_DATASET_SPLIT = "test"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL,
        help="Hugging Face model ID.",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Model branch, tag, or commit (use a commit hash for reproducibility).",
    )
    parser.add_argument(
        "--dataset-revision",
        default="main",
        help="Dataset branch, tag, or commit (use a commit hash for reproducibility).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device; ROCm devices use PyTorch's 'cuda' interface.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=512,
        help="Number of new target tokens scored in each sliding window.",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=2048,
        help="Maximum tokens in each evaluation window.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for writing evaluation results as JSON.",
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

    if args.revision == "main":
        LOGGER.warning(
            "Model revision 'main' can change; use --revision with "
            "a commit hash to reproduce."
        )
    if args.dataset_revision == "main":
        LOGGER.warning(
            "Dataset revision 'main' can change; use --dataset-revision "
            "with a commit hash to reproduce."
        )

    LOGGER.info(
        "Loading model %s at revision %s on %s",
        args.model_id,
        args.revision,
        device,
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_id,
            revision=args.revision,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            revision=args.revision,
            torch_dtype=(
                torch.bfloat16 if device.type == "cuda" else torch.float32
            ),
            attn_implementation="eager",
        )
        model.to(device)
        model.eval()

        dataset_info = HfApi().dataset_info(
            repo_id=DEFAULT_DATASET,
            revision=args.dataset_revision,
        )
        dataset_commit_sha = dataset_info.sha
        LOGGER.info(
            "Loading dataset %s (%s, %s) at revision %s",
            DEFAULT_DATASET,
            DEFAULT_DATASET_CONFIG,
            DEFAULT_DATASET_SPLIT,
            dataset_commit_sha,
        )
        dataset = load_dataset(
            DEFAULT_DATASET,
            DEFAULT_DATASET_CONFIG,
            split=DEFAULT_DATASET_SPLIT,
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

        model_revision = getattr(model.config, "_commit_hash", None) or args.revision
        dataset_fingerprint = getattr(dataset, "_fingerprint", None)

        LOGGER.info("Model revision: %s", model_revision)
        LOGGER.info("Dataset commit SHA: %s", dataset_commit_sha)
        LOGGER.info("Dataset fingerprint: %s", dataset_fingerprint)
        LOGGER.info("Effective context length: %d", args.context_length)
        LOGGER.info("Evaluated token count: %s", f"{evaluated_tokens:,}")
        LOGGER.info("Mean NLL: %.6f", mean_nll)
        LOGGER.info("Perplexity: %.6f", perplexity)
        LOGGER.info("Evaluation time: %.3f seconds", evaluation_seconds)
        LOGGER.info("Evaluation tokens per second: %.2f", tokens_per_second)
        if peak_gpu_memory is not None:
            LOGGER.info(
                "Peak GPU memory: %.2f MiB allocated / %.2f MiB reserved",
                peak_gpu_memory["peak_allocated_bytes"] / (1024 ** 2),
                peak_gpu_memory["peak_reserved_bytes"] / (1024 ** 2),
            )
        else:
            LOGGER.info("Peak GPU memory: not applicable (CPU inference).")

        if args.output is not None:
            result = {
                "configuration": {
                    "model_id": args.model_id,
                    "model_revision": model_revision,
                    "requested_model_revision": args.revision,
                    "dataset_id": DEFAULT_DATASET,
                    "dataset_config": DEFAULT_DATASET_CONFIG,
                    "dataset_split": DEFAULT_DATASET_SPLIT,
                    "dataset_revision": dataset_commit_sha,
                    "requested_dataset_revision": args.dataset_revision,
                    "dataset_fingerprint": dataset_fingerprint,
                    "device": str(device),
                    "precision": str(next(model.parameters()).dtype),
                    "stride": args.stride,
                    "context_length": args.context_length,
                },
                "mean_nll": mean_nll,
                "perplexity": perplexity,
                "evaluated_token_count": evaluated_tokens,
                "evaluation_time_seconds": evaluation_seconds,
                "tokens_per_second": tokens_per_second,
                "peak_gpu_memory": peak_gpu_memory,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w", encoding="utf-8") as result_file:
                json.dump(result, result_file, indent=2)
                result_file.write("\n")
            LOGGER.info("Evaluation results written to %s", args.output)

    except (OSError, RuntimeError, ValueError, ImportError):
        LOGGER.exception(
            "Perplexity evaluation failed. Check model/dataset access, "
            "Hugging Face authentication, revisions, and available memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
