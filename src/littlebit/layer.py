import torch
from torch import nn

from littlebit.forward import littlebit_forward
from littlebit.quantization import binary_quantize


class LittleBitLinear(nn.Module):
    def __init__(
        self,
        U: torch.Tensor,
        V: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
        v1: torch.Tensor,
        v2: torch.Tensor,
    ) -> None:
        super().__init__()
        tensors = (U, V, u1, u2, v1, v2)
        if any(tensor.ndim != 2 for tensor in tensors):
            raise ValueError("all factors and scaling vectors must be 2D")
        if any(not tensor.is_floating_point() for tensor in tensors):
            raise TypeError("all factors and scaling vectors must be floating-point")

        out_features, rank = U.shape
        if V.shape[0] != rank:
            raise ValueError("V must have shape (rank, in_features)")
        in_features = V.shape[1]
        expected_shapes = (
            (U, (out_features, rank), "U"),
            (V, (rank, in_features), "V"),
            (u1, (1, out_features), "u1"),
            (u2, (1, rank), "u2"),
            (v1, (rank, 1), "v1"),
            (v2, (1, in_features), "v2"),
        )
        for tensor, shape, name in expected_shapes:
            if tensor.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if any(tensor.device != U.device for tensor in tensors):
            raise ValueError("all factors and scaling vectors must share a device")
        if any(tensor.dtype != U.dtype for tensor in tensors):
            raise TypeError("all factors and scaling vectors must share a dtype")

        for name, tensor in zip(("U", "V", "u1", "u2", "v1", "v2"), tensors):
            self.register_buffer(name, tensor.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Uq = binary_quantize(self.U)
        Vq = binary_quantize(self.V)
        return littlebit_forward(
            x,
            Uq,
            Vq,
            self.u1,
            self.u2,
            self.v1,
            self.v2,
        )
