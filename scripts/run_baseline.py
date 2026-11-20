
#!/usr/bin/env python3
"""Run a deterministic Gemma 3 270M text-generation baseline."""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path

LOGGER = logging.getLogger("littlebit.baseline")

DEFAULT_MODEL = "google/gemma-3-270m-it"
DEFAULT_PROMPT = (
    "Explain why reproducible experiments matter in one sentence."
)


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
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Input prompt.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum generated tokens (must be positive).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device; ROCm devices use PyTorch's 'cuda' interface.",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Number of untimed warm-up generations.",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=3,
        help="Number of timed benchmark generations.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for writing benchmark results as JSON.",
    )

    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")

    if not args.prompt.strip():
        parser.error("--prompt must not be empty.")

    if args.warmup_runs < 0:
        parser.error("--warmup-runs must not be negative.")

    if args.benchmark_runs < 1:
        parser.error("--benchmark-runs must be positive.")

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
        from transformers import AutoModelForCausalLM, AutoTokenizer

    except (ImportError, RuntimeError):
        LOGGER.exception(
            "A required inference package is unavailable; "
            "rebuild the project container."
        )
        return 1

    # Select inference device.
    try:
        gpu_available = torch.cuda.is_available()

        if args.device == "cuda" and not gpu_available:
            LOGGER.error(
                "GPU was required, but PyTorch cannot access one."
            )
            return 1

        if args.device == "auto":
            device = torch.device(
                "cuda" if gpu_available else "cpu"
            )

            if device.type == "cpu":
                LOGGER.warning(
                    "No GPU detected; running this baseline on CPU."
                )
        else:
            device = torch.device(args.device)

    except RuntimeError:
        LOGGER.exception(
            "PyTorch could not initialize the requested device."
        )
        return 1

    if args.revision == "main":
        LOGGER.warning(
            "Revision 'main' can change; use --revision with "
            "a commit hash to reproduce."
        )

    LOGGER.info(
        "Loading model %s at revision %s on %s",
        args.model_id,
        args.revision,
        device,
    )

    try:
        # Load tokenizer.
        load_start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_id,
            revision=args.revision,
        )
        tokenizer_load_seconds = time.perf_counter() - load_start

        # Load model.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        load_start = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            revision=args.revision,
            torch_dtype=(
                torch.bfloat16
                if device.type == "cuda"
                else torch.float32
            ),
            attn_implementation="eager",
        )

        model.to(device)
        model.eval()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        model_load_seconds = time.perf_counter() - load_start

        # Reset GPU memory statistics after loading.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        # Prepare Gemma Instruct chat prompt.
        messages = [
            {
                "role": "user",
                "content": args.prompt,
            }
        ]

        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        encoded = {
            name: tensor.to(device)
            for name, tensor in encoded.items()
        }

        LOGGER.info(
            "Input token count: %d",
            encoded["input_ids"].shape[-1],
        )

        # Run warm-ups without including them in benchmark measurements.
        with torch.inference_mode():
            for _ in range(args.warmup_runs):
                model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                )

            generation_times = []
            benchmark_outputs = []
            for _ in range(args.benchmark_runs):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                generation_start = time.perf_counter()
                generated = model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                generation_times.append(
                    time.perf_counter() - generation_start
                )
                benchmark_outputs.append(generated)

        # Use the final measured output for the existing diagnostics.
        generated = benchmark_outputs[-1]

        # Separate generated tokens from the input prompt.
        input_length = encoded["input_ids"].shape[-1]
        new_tokens = generated[0, input_length:]
        generated_token_count = new_tokens.numel()
        median_generation_seconds = statistics.median(generation_times)
        generation_throughputs = [
            generated_token_count / elapsed
            for elapsed in generation_times
            if elapsed > 0
        ]
        median_tokens_per_second = (
            statistics.median(generation_throughputs)
            if generation_throughputs
            else 0.0
        )

        # Diagnostic token inspection.
        LOGGER.info(
            "Generated token count: %d",
            new_tokens.numel(),
        )

        LOGGER.info(
            "Generated token IDs: %s",
            new_tokens.tolist(),
        )

        LOGGER.info(
            "Generated token strings: %s",
            tokenizer.convert_ids_to_tokens(
                new_tokens.tolist()
            ),
        )

        LOGGER.info(
            "Special token IDs: %s",
            tokenizer.all_special_ids,
        )

        LOGGER.info(
            "EOS token ID: %s",
            tokenizer.eos_token_id,
        )

        LOGGER.info(
            "PAD token ID: %s",
            tokenizer.pad_token_id,
        )

        # Decode without skipping special tokens for diagnostics.
        raw_output = tokenizer.decode(
            new_tokens,
            skip_special_tokens=False,
        )

        LOGGER.info(
            "Raw decoded output: %r",
            raw_output,
        )

        # Normal decoded output.
        output = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        )

        # Model statistics.
        parameter_count = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        trainable_count = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        weight_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
        )

        dtype_distribution = {}

        for parameter in model.parameters():
            dtype = str(parameter.dtype)

            dtype_distribution[dtype] = (
                dtype_distribution.get(dtype, 0)
                + parameter.numel()
            )

        # Report baseline.
        LOGGER.info("Model: %s", args.model_id)
        LOGGER.info("Revision: %s", args.revision)
        LOGGER.info("Device: %s", device)
        LOGGER.info("Tokenizer load time: %.3f seconds", tokenizer_load_seconds)
        LOGGER.info("Model load time: %.3f seconds", model_load_seconds)
        LOGGER.info("Warm-up runs: %d", args.warmup_runs)
        LOGGER.info("Benchmark runs: %d", args.benchmark_runs)
        LOGGER.info("Generation times (seconds): %s", generation_times)
        LOGGER.info(
            "Median generation time: %.3f seconds",
            median_generation_seconds,
        )
        LOGGER.info(
            "Median generated tokens per second: %.2f",
            median_tokens_per_second,
        )

        LOGGER.info(
            "Total parameters: %s",
            f"{parameter_count:,}",
        )

        LOGGER.info(
            "Trainable parameters: %s",
            f"{trainable_count:,}",
        )

        LOGGER.info(
            "Parameter storage: %.2f MiB",
            weight_bytes / (1024 ** 2),
        )

        LOGGER.info(
            "Parameter dtype distribution: %s",
            dtype_distribution,
        )

        LOGGER.info(
            "Generated text:\n%s",
            output if output.strip() else "<empty output>",
        )

        # GPU memory statistics.
        gpu_memory = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)

            allocated = torch.cuda.max_memory_allocated(device)
            reserved = torch.cuda.max_memory_reserved(device)
            gpu_memory = {
                "peak_allocated_bytes": allocated,
                "peak_reserved_bytes": reserved,
            }

            LOGGER.info(
                "GPU peak memory: %.2f MiB allocated / "
                "%.2f MiB reserved",
                allocated / (1024 ** 2),
                reserved / (1024 ** 2),
            )
        else:
            LOGGER.info(
                "GPU memory: not applicable (CPU inference)."
            )

        if args.output is not None:
            result = {
                "configuration": {
                    "model_id": args.model_id,
                    "revision": args.revision,
                    "prompt": args.prompt,
                    "device": str(device),
                    "max_new_tokens": args.max_new_tokens,
                    "benchmark_runs": args.benchmark_runs,
                },
                "model_revision": args.revision,
                "precision": str(next(model.parameters()).dtype),
                "parameter_count": parameter_count,
                "parameter_storage_bytes": weight_bytes,
                "gpu_memory": gpu_memory,
                "warmup_runs": args.warmup_runs,
                "generation_times_seconds": generation_times,
                "median_generation_time_seconds": median_generation_seconds,
                "median_generated_tokens_per_second": median_tokens_per_second,
                "generated_text": output,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w", encoding="utf-8") as result_file:
                json.dump(result, result_file, indent=2)
                result_file.write("\n")
            LOGGER.info("Benchmark results written to %s", args.output)

    except (OSError, RuntimeError, ValueError, ImportError):
        LOGGER.exception(
            "Baseline failed. Check model access, Hugging Face "
            "authentication, revision, and available system/GPU memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
