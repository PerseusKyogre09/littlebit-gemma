import torch


def littlebit_forward(
    x: torch.Tensor,
    Uq: torch.Tensor,
    Vq: torch.Tensor,
    u1: torch.Tensor,
    u2: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
) -> torch.Tensor:
    tensors = (x, Uq, Vq, u1, u2, v1, v2)
    if any(tensor.ndim != 2 for tensor in tensors):
        raise ValueError("all inputs must be 2D tensors")

    batch_size, in_features = x.shape
    out_features, rank = Uq.shape
    if Vq.shape != (rank, in_features):
        raise ValueError("Vq must have shape (rank, in_features)")
    if u1.shape != (1, out_features):
        raise ValueError("u1 must have shape (1, out_features)")
    if u2.shape != (1, rank):
        raise ValueError("u2 must have shape (1, rank)")
    if v1.shape != (rank, 1):
        raise ValueError("v1 must have shape (rank, 1)")
    if v2.shape != (1, in_features):
        raise ValueError("v2 must have shape (1, in_features)")

    if any(tensor.device != x.device for tensor in tensors):
        raise ValueError("all inputs must be on the same device")
    if any(not tensor.is_floating_point() for tensor in tensors):
        raise TypeError("all inputs must have floating-point dtypes")
    if any(tensor.dtype != x.dtype for tensor in tensors):
        raise TypeError("all inputs must have the same dtype")

    return ((((x * v2) @ Vq.T) * (v1.T * u2)) @ Uq.T) * u1
