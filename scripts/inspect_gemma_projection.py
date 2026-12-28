#!/usr/bin/env python3
from __future__ import annotations

import logging
import sys

LOGGER = logging.getLogger("littlebit.inspect_projection")

MODEL_ID = "google/gemma-3-270m-it"
REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )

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
        if not gpu_available:
            LOGGER.error("No GPU is visible to PyTorch; CUDA is required.")
            return 1
        device = torch.device("cuda")
    except RuntimeError:
        LOGGER.exception("PyTorch could not initialize the inference device.")
        return 1

    LOGGER.info(
        "Loading model %s at revision %s on %s",
        MODEL_ID,
        REVISION,
        device,
    )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        model.to(device)
        model.eval()

        print(f"Model type: {type(model).__name__}")
        print(f"Architectures: {model.config.architectures}")
        print("Direct children:")
        for name, child in model.named_children():
            print(f"  {name}: {type(child).__name__}")

        q_proj_modules = []
        print("Modules containing q_proj:")
        for path, module in model.named_modules():
            if "q_proj" in path:
                print(f"  {path}: {type(module).__name__}")
                q_proj_modules.append((path, module))

        print("Modules containing .layers.0:")
        for path, module in model.named_modules():
            if ".layers.0" in path:
                print(f"  {path}: {type(module).__name__}")

        if q_proj_modules:
            projection_path, projection = q_proj_modules[0]
            print(f"First q_proj path: {projection_path}")
            if hasattr(projection, "weight"):
                print(f"Weight shape: {tuple(projection.weight.shape)}")
                print(f"Weight dtype: {projection.weight.dtype}")
                print(f"Weight device: {projection.weight.device}")
    except (OSError, RuntimeError, ValueError, ImportError):
        LOGGER.exception(
            "Projection inspection failed. Check model access, "
            "authentication, revision, and available memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
