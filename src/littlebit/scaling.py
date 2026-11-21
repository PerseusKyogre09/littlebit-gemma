import torch

from littlebit.decomposition import rank_one_magnitude_decomposition


def initialize_scaling_vectors(
    U: torch.Tensor,
    V: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if U.ndim != 2 or V.ndim != 2:
        raise ValueError("U and V must both be 2D tensors")
    if not U.is_floating_point() or not V.is_floating_point():
        raise TypeError("U and V must have floating-point dtypes")
    if U.shape[1] != V.shape[0]:
        raise ValueError("U and V must have the same latent dimension")

    u1, u2 = rank_one_magnitude_decomposition(torch.abs(U))
    v1, v2 = rank_one_magnitude_decomposition(torch.abs(V))
    return u1, u2, v1, v2
