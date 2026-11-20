#!/usr/bin/env python3
"""Inspect linear-layer parameter coverage in a Gemma 3 model."""

from __future__ import annotations

import argparse
import logging
import sys

LOGGER = logging.getLogger("littlebit.inspect")

DEFAULT_MODEL = "google/gemma-3-270m-it"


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
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Model loading device; ROCm devices use PyTorch's 'cuda' interface.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load only from the existing Hugging Face cache; do not download.",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )

    args = parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM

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
                LOGGER.warning("No GPU detected; loading the model on CPU.")
        else:
            device = torch.device(args.device)
    except RuntimeError:
        LOGGER.exception("PyTorch could not initialize the requested device.")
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
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            revision=args.revision,
            torch_dtype=(
                torch.bfloat16 if device.type == "cuda" else torch.float32
            ),
            attn_implementation="eager",
            local_files_only=args.local_files_only,
        )
        model.to(device)
        model.eval()

        total_parameters = sum(
            parameter.numel() for parameter in model.parameters()
        )
        linear_layers = []
        linear_parameter_count = 0

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                parameter_count = sum(
                    parameter.numel() for parameter in module.parameters()
                )
                linear_parameter_count += parameter_count
                linear_layers.append(
                    {
                        "name": name or "<root>",
                        "input_dim": module.in_features,
                        "output_dim": module.out_features,
                        "weight_shape": tuple(module.weight.shape),
                        "parameter_count": parameter_count,
                        "parameter_dtype": str(module.weight.dtype),
                    }
                )

        LOGGER.info("Model: %s", args.model_id)
        LOGGER.info("Revision: %s", args.revision)
        LOGGER.info("Device: %s", device)
        LOGGER.info("Total parameters: %s", f"{total_parameters:,}")
        LOGGER.info("Linear layers found: %d", len(linear_layers))
        LOGGER.info(
            "Parameters in linear layers: %s (%.2f%%)",
            f"{linear_parameter_count:,}",
            100.0 * linear_parameter_count / total_parameters
            if total_parameters
            else 0.0,
        )
        LOGGER.info(
            "Parameters outside linear layers: %s (%.2f%%)",
            f"{total_parameters - linear_parameter_count:,}",
            100.0 * (total_parameters - linear_parameter_count) / total_parameters
            if total_parameters
            else 0.0,
        )

        LOGGER.info("Linear-layer details:")
        for layer in linear_layers:
            percentage = (
                100.0 * layer["parameter_count"] / total_parameters
                if total_parameters
                else 0.0
            )
            LOGGER.info(
                "  %s: in=%d out=%d weight=%s parameters=%s "
                "(%.4f%% of model) dtype=%s",
                layer["name"],
                layer["input_dim"],
                layer["output_dim"],
                layer["weight_shape"],
                f"{layer['parameter_count']:,}",
                percentage,
                layer["parameter_dtype"],
            )

        groups = {}
        for layer in linear_layers:
            prefix = layer["name"].split(".", 1)[0]
            group = groups.setdefault(prefix, {"layers": 0, "parameters": 0})
            group["layers"] += 1
            group["parameters"] += layer["parameter_count"]

        LOGGER.info("Linear-layer summary by major module prefix:")
        for prefix, group in sorted(groups.items()):
            percentage = (
                100.0 * group["parameters"] / total_parameters
                if total_parameters
                else 0.0
            )
            LOGGER.info(
                "  %s: %d layers, %s parameters (%.2f%% of model)",
                prefix,
                group["layers"],
                f"{group['parameters']:,}",
                percentage,
            )

    except (OSError, RuntimeError, ValueError, ImportError):
        LOGGER.exception(
            "Model inspection failed. Check model access, Hugging Face "
            "authentication, revision, and available system/GPU memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
