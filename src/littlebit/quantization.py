import torch


def binary_quantize(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_floating_point():
        raise TypeError("tensor must have a floating-point dtype")
    return torch.where(tensor < 0, -torch.ones_like(tensor), torch.ones_like(tensor))
