import torch


def low_rank_svd(
    weight: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.ndim != 2:
        raise ValueError("weight must be a 2D tensor")
    if not isinstance(rank, int) or isinstance(rank, bool):
        raise TypeError("rank must be an integer")
    if rank < 1 or rank > min(weight.shape):
        raise ValueError("rank must be between 1 and min(weight.shape)")

    # Promote low-precision inputs so the SVD is computed with stable precision.
    if weight.dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
    elif weight.dtype in (torch.float32, torch.float64):
        compute_dtype = weight.dtype
    else:
        raise TypeError("weight must have a floating-point dtype")

    U, singular_values, Vh = torch.linalg.svd(
        weight.to(dtype=compute_dtype),
        full_matrices=False,
    )
    singular_roots = torch.sqrt(singular_values[:rank])

    # Splitting each singular value's square root gives balanced factors
    # whose product is the rank-r truncated SVD approximation.
    left = U[:, :rank] * singular_roots.unsqueeze(0)
    right = singular_roots.unsqueeze(1) * Vh[:rank, :]

    return left, right


def rank_one_magnitude_decomposition(
    matrix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if matrix.ndim != 2:
        raise ValueError("matrix must be a 2D tensor")
    if 0 in matrix.shape:
        raise ValueError("matrix dimensions must be non-empty")
    if matrix.dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
    elif matrix.dtype in (torch.float32, torch.float64):
        compute_dtype = matrix.dtype
    else:
        raise TypeError("matrix must have a floating-point dtype")
    if torch.any(matrix < 0):
        raise ValueError("matrix must contain nonnegative values")

    U, singular_values, Vh = torch.linalg.svd(
        matrix.to(dtype=compute_dtype),
        full_matrices=False,
    )
    singular_root = torch.sqrt(singular_values[0])
    left = U[:, :1] * singular_root
    right = singular_root * Vh[:1, :]

    return left, right
