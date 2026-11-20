#!/usr/bin/env python3
"""Validate the ROCm PyTorch runtime and core GPU operations."""

from __future__ import annotations

import logging
import sys


LOGGER = logging.getLogger("littlebit.environment")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )

    try:
        import torch
    except ImportError:
        LOGGER.exception("PyTorch is unavailable; use the provided ROCm container.")
        return 1

    LOGGER.info("PyTorch version: %s", torch.__version__)
    LOGGER.info("PyTorch HIP runtime: %s", torch.version.hip or "not detected")

    if torch.version.hip is None:
        LOGGER.error("This PyTorch build does not report a ROCm/HIP runtime.")
        return 1
    try:
        gpu_available = torch.cuda.is_available()
    except RuntimeError:
        LOGGER.exception("PyTorch could not initialize the GPU runtime.")
        return 1
    if not gpu_available:
        LOGGER.error("No GPU is visible to PyTorch; check host ROCm and device access.")
        return 1

    try:
        device = torch.device("cuda:0")
        properties = torch.cuda.get_device_properties(device)
        LOGGER.info(
            "GPU: %s (%.2f GiB)",
            properties.name,
            properties.total_memory / (1024**3),
        )

        left = torch.randn((64, 64), device=device)
        right = torch.randn((64, 64), device=device)
        product = left @ right
        if product.shape != (64, 64) or not torch.isfinite(product).all().item():
            LOGGER.error("Matrix multiplication returned an invalid result.")
            return 1
        LOGGER.info("GPU matrix multiplication: passed")

        differentiable = torch.randn((32, 32), device=device, requires_grad=True)
        loss = (differentiable @ differentiable.T).mean()
        loss.backward()
        if differentiable.grad is None or not torch.isfinite(differentiable.grad).all().item():
            LOGGER.error("Autograd did not produce finite gradients.")
            return 1
        LOGGER.info("GPU autograd: passed")

        matrix = torch.randn((32, 32), device=device)
        left_vectors, singular_values, right_vectors = torch.linalg.svd(
            matrix, full_matrices=False
        )
        reconstructed = (left_vectors * singular_values.unsqueeze(0)) @ right_vectors
        if not torch.allclose(matrix, reconstructed, rtol=1e-4, atol=1e-5):
            LOGGER.error("SVD reconstruction did not meet the numerical tolerance.")
            return 1
        LOGGER.info("GPU SVD: passed")

        torch.cuda.synchronize(device)
        LOGGER.info(
            "GPU memory after checks: %.2f MiB allocated / %.2f MiB reserved",
            torch.cuda.memory_allocated(device) / (1024**2),
            torch.cuda.memory_reserved(device) / (1024**2),
        )
    except (RuntimeError, ValueError, NotImplementedError):
        LOGGER.exception("GPU validation failed.")
        return 1

    LOGGER.info("ROCm environment validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
