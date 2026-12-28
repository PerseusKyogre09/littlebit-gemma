from __future__ import annotations

import torch

from littlebit.quantization import binary_quantize


def _validate_latent_factors(U: torch.Tensor, V: torch.Tensor) -> torch.dtype:
    if U.ndim != 2 or V.ndim != 2:
        raise ValueError("U and V must both be 2D tensors")
    if 0 in U.shape or 0 in V.shape:
        raise ValueError("U and V dimensions must be non-empty")
    if U.shape[1] != V.shape[0]:
        raise ValueError("U and V must have the same latent dimension")
    if U.device != V.device:
        raise ValueError("U and V must be on the same device")
    if not U.is_floating_point() or not V.is_floating_point():
        raise TypeError("U and V must have floating-point dtypes")
    if U.dtype != V.dtype:
        raise TypeError("U and V must have the same dtype")
    if not torch.isfinite(U).all() or not torch.isfinite(V).all():
        raise ValueError("U and V must contain only finite values")

    if U.dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if U.dtype in (torch.float32, torch.float64):
        return U.dtype
    raise TypeError("U and V must have a supported floating-point dtype")


def _random_orthogonal_matrix(
    dim: int,
    dtype: torch.dtype,
    device: torch.device,
    seed: int | None,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)
    else:
        generator.seed()

    gaussian = torch.randn((dim, dim), generator=generator, dtype=dtype)
    q, r = torch.linalg.qr(gaussian)
    diag_sign = torch.sign(torch.diag(r))
    diag_sign = torch.where(
        diag_sign == 0,
        torch.ones_like(diag_sign),
        diag_sign,
    )
    orthogonal = q * diag_sign.unsqueeze(0)
    return orthogonal.to(device=device)


def compute_joint_itq_rotation(
    U: torch.Tensor,
    V: torch.Tensor,
    n_iter: int = 20,
    seed: int | None = None,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict]:
    """Compute a shared orthogonal rotation R via Joint-ITQ on [U; V.T].

    Minimizes ||B - X @ R||_F^2 over R in O(r) and B in {-1, +1}^((m+n) x r)
    by alternating binary projection and Orthogonal Procrustes updates.
    """
    compute_dtype = _validate_latent_factors(U, V)
    if not isinstance(n_iter, int) or isinstance(n_iter, bool) or n_iter < 1:
        raise ValueError("n_iter must be a positive integer")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise TypeError("seed must be an integer or None")

    rank = U.shape[1]
    device = U.device

    with torch.no_grad():
        X = torch.cat(
            [
                U.detach().to(dtype=compute_dtype),
                V.detach().to(dtype=compute_dtype).T,
            ],
            dim=0,
        )
        R = _random_orthogonal_matrix(rank, compute_dtype, device, seed)
        objective_history: list[float] = []

        for _ in range(n_iter):
            Z = X @ R
            B = binary_quantize(Z)
            svd_u, _, svd_vh = torch.linalg.svd(X.T @ B, full_matrices=False)
            R = svd_u @ svd_vh
            objective = torch.linalg.norm(B - X @ R, ord="fro").square().item()
            objective_history.append(objective)

        eye = torch.eye(rank, dtype=compute_dtype, device=device)
        orthogonality_error = torch.linalg.norm(R.T @ R - eye, ord="fro").item()

    if return_diagnostics:
        diagnostics = {
            "n_iter": n_iter,
            "seed": seed,
            "initial_objective": objective_history[0],
            "final_objective": objective_history[-1],
            "objective_history": objective_history,
            "orthogonality_error": orthogonality_error,
        }
        return R, diagnostics
    return R


def apply_latent_rotation(
    U: torch.Tensor,
    V: torch.Tensor,
    R: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply shared orthogonal rotation R: U_rot = U @ R, V_rot = R.T @ V."""
    _validate_latent_factors(U, V)
    if R.ndim != 2:
        raise ValueError("R must be a 2D tensor")
    rank = U.shape[1]
    if R.shape != (rank, rank):
        raise ValueError(f"R must have shape ({rank}, {rank})")
    if R.device != U.device:
        raise ValueError("R must be on the same device as U and V")
    if not R.is_floating_point():
        raise TypeError("R must have a floating-point dtype")
    if not torch.isfinite(R).all():
        raise ValueError("R must contain only finite values")

    R_cast = R.to(dtype=U.dtype)
    return U @ R_cast, R_cast.T @ V
