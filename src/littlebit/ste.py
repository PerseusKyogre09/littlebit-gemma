import torch

from littlebit.quantization import binary_quantize


class STEBinary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(tensor)
        return binary_quantize(tensor)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (tensor,) = ctx.saved_tensors
        # Use the identity derivative within (-1, 1) and zero outside it.
        grad_input = grad_output.clone()
        grad_input.masked_fill_((tensor <= -1) | (tensor >= 1), 0)
        return grad_input


class SmoothSign(torch.autograd.Function):
    """Use the binary forward output with a smooth tanh surrogate gradient.

    Unlike STEBinary's clipped identity gradient, this derivative is largest
    near zero and decays smoothly as the input moves away from zero.
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, alpha: float = 100):
        ctx.save_for_backward(tensor)
        ctx.alpha = alpha
        return binary_quantize(tensor)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (tensor,) = ctx.saved_tensors
        alpha = ctx.alpha
        tanh_value = torch.tanh(alpha * tensor)
        grad_input = grad_output * alpha * (1 - tanh_value.square())
        return grad_input, None
