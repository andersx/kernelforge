"""CUDA-accelerated FCHL18 scalar kernels.

Current scope:
- fp32 and fp64
- rectangular energy-only kernel_gaussian
- symmetric energy-only kernel_gaussian_symm (upper triangle + mirror)
- symmetric RFP kernel_gaussian_symm_rfp (TRANSR='N', UPLO='U')
- Jacobian kernel_gaussian_jacobian (dK/dR of the query molecules)
- Jacobian-T kernel_gaussian_jacobian_t (transposed store layout)
- Gradient kernel_gaussian_gradient (single-query, CPU G layout)
- Hessian kernel_gaussian_hessian (d2K/dR_A dR_B)
- Symmetric Hessian kernel_gaussian_hessian_symm / _symm_rfp
- Full combined kernel_gaussian_full / _symm / _symm_rfp
- operates on precomputed FCHL18 representations already resident on GPU"""

import torch

def _get_three_body_weight_mode() -> int:
    """Return the current three-body radial weight mode (0, 1, or 2)."""

def _set_three_body_weight_mode(mode: int) -> None:
    """Set the host-side FCHL18 three-body radial weight mode.

    Modes
    -----
    0 : product power ``(r_ij * r_ik * r_jk)^(-p)`` (legacy / qml)
    1 : bond-normalized product ``(r'_ij * r'_ik * r'_jk)^(-p)`` with ``r' = r / r0``
    2 : bond-normalized exp-sum ``exp(-α * (r'_ij + r'_ik + r'_jk))``
        (``three_body_power`` is used as α)

    Applies to subsequent CUDA FCHL18 kernel / Jacobian / Hessian / full calls.
    """

def kernel(
    X1: torch.Tensor,
    N1: torch.Tensor,
    NN1: torch.Tensor,
    X2: torch.Tensor,
    N2: torch.Tensor,
    NN2: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """FCHL18 kernel between two sets.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X1, N1, NN1 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    X2, N2, NN2 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    K : torch.Tensor, shape (n1, n2)
    """

def kernel_full(
    X1: torch.Tensor,
    N1: torch.Tensor,
    NN1: torch.Tensor,
    R1: torch.Tensor,
    Z1: torch.Tensor,
    X2: torch.Tensor,
    N2: torch.Tensor,
    NN2: torch.Tensor,
    R2: torch.Tensor,
    Z2: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Combined energy + force FCHL18 kernel ``[[K, J_t], [J, H]]``.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X1, N1, NN1 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R1 : torch.Tensor, shape (n1, max_size1, 3)
    Z1 : torch.Tensor, shape (n1, max_size1), int32
    X2, N2, NN2 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R2 : torch.Tensor, shape (n2, max_size2, 3)
    Z2 : torch.Tensor, shape (n2, max_size2), int32
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    K : torch.Tensor, shape (n1 + 3 sum(N1), n2 + 3 sum(N2))
    """

def kernel_full_matvec(
    X1: torch.Tensor,
    N1: torch.Tensor,
    NN1: torch.Tensor,
    R1: torch.Tensor,
    Z1: torch.Tensor,
    X2: torch.Tensor,
    N2: torch.Tensor,
    NN2: torch.Tensor,
    R2: torch.Tensor,
    Z2: torch.Tensor,
    alpha_E: torch.Tensor,
    alpha_F: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    compute_energy: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Energies and forces from the combined kernel without forming it.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X1, N1, NN1 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R1 : torch.Tensor, shape (n1, max_size1, 3)
    Z1 : torch.Tensor, shape (n1, max_size1), int32
    X2, N2, NN2 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R2 : torch.Tensor, shape (n2, max_size2, 3)
    Z2 : torch.Tensor, shape (n2, max_size2), int32
    alpha_E : torch.Tensor, shape (n2,)
    alpha_F : torch.Tensor, shape (3 sum(N2),)
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    E : torch.Tensor, shape (n1,)
    F : torch.Tensor, shape (3 sum(N1),)
    """

def kernel_full_symm(
    X: torch.Tensor,
    N: torch.Tensor,
    NN: torch.Tensor,
    R: torch.Tensor,
    Z: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Symmetric combined energy + force FCHL18 kernel.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X, N, NN : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R : torch.Tensor, shape (n, max_size, 3)
    Z : torch.Tensor, shape (n, max_size), int32
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    K : torch.Tensor
    """

def kernel_full_symm_rfp(
    X: torch.Tensor,
    N: torch.Tensor,
    NN: torch.Tensor,
    R: torch.Tensor,
    Z: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Symmetric combined energy + force FCHL18 kernel in RFP storage.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X, N, NN : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R : torch.Tensor, shape (n, max_size, 3)
    Z : torch.Tensor, shape (n, max_size), int32
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    K_rfp : torch.Tensor
    """

def kernel_gradient(
    X1: torch.Tensor,
    N1: torch.Tensor,
    NN1: torch.Tensor,
    R1: torch.Tensor,
    Z1: torch.Tensor,
    X2: torch.Tensor,
    N2: torch.Tensor,
    NN2: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Gradient for ONE query molecule (n1 == 1) against a set.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X1, N1, NN1 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R1 : torch.Tensor, shape (n1, max_size1, 3)
    Z1 : torch.Tensor, shape (n1, max_size1), int32
    X2, N2, NN2 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    G : torch.Tensor, shape (n_atoms, 3, n2)
    """

def kernel_hessian(
    X1: torch.Tensor,
    N1: torch.Tensor,
    NN1: torch.Tensor,
    R1: torch.Tensor,
    Z1: torch.Tensor,
    X2: torch.Tensor,
    N2: torch.Tensor,
    NN2: torch.Tensor,
    R2: torch.Tensor,
    Z2: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Force-force FCHL18 kernel between two sets.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X1, N1, NN1 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R1 : torch.Tensor, shape (n1, max_size1, 3)
    Z1 : torch.Tensor, shape (n1, max_size1), int32
    X2, N2, NN2 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R2 : torch.Tensor, shape (n2, max_size2, 3)
    Z2 : torch.Tensor, shape (n2, max_size2), int32
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    H : torch.Tensor, shape (3 sum(N1), 3 sum(N2))
    """

def kernel_hessian_matvec(
    X1: torch.Tensor,
    N1: torch.Tensor,
    NN1: torch.Tensor,
    R1: torch.Tensor,
    Z1: torch.Tensor,
    X2: torch.Tensor,
    N2: torch.Tensor,
    NN2: torch.Tensor,
    R2: torch.Tensor,
    Z2: torch.Tensor,
    alpha_F: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Forces ``H(set1, set2) @ alpha_F`` without forming the Hessian kernel.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X1, N1, NN1 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R1 : torch.Tensor, shape (n1, max_size1, 3)
    Z1 : torch.Tensor, shape (n1, max_size1), int32
    X2, N2, NN2 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R2 : torch.Tensor, shape (n2, max_size2, 3)
    Z2 : torch.Tensor, shape (n2, max_size2), int32
    alpha_F : torch.Tensor, shape (3 sum(N2),)
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    F : torch.Tensor, shape (3 sum(N1),)
    """

def kernel_hessian_symm(
    X: torch.Tensor,
    N: torch.Tensor,
    NN: torch.Tensor,
    R: torch.Tensor,
    Z: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Symmetric force-force FCHL18 kernel.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X, N, NN : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R : torch.Tensor, shape (n, max_size, 3)
    Z : torch.Tensor, shape (n, max_size), int32
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    H : torch.Tensor, shape (D, D), D = 3 sum(N)
    """

def kernel_hessian_symm_rfp(
    X: torch.Tensor,
    N: torch.Tensor,
    NN: torch.Tensor,
    R: torch.Tensor,
    Z: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Symmetric force-force FCHL18 kernel in RFP storage.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X, N, NN : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R : torch.Tensor, shape (n, max_size, 3)
    Z : torch.Tensor, shape (n, max_size), int32
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    H_rfp : torch.Tensor, shape (D (D + 1) / 2,)
    """

def kernel_jacobian(
    X1: torch.Tensor,
    N1: torch.Tensor,
    NN1: torch.Tensor,
    R1: torch.Tensor,
    Z1: torch.Tensor,
    X2: torch.Tensor,
    N2: torch.Tensor,
    NN2: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Kernel derivative with respect to the coordinates of set 1.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X1, N1, NN1 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R1 : torch.Tensor, shape (n1, max_size1, 3)
    Z1 : torch.Tensor, shape (n1, max_size1), int32
    X2, N2, NN2 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    K : torch.Tensor, shape (3 sum(N1), n2)
    """

def kernel_jacobian_t(
    X1: torch.Tensor,
    N1: torch.Tensor,
    NN1: torch.Tensor,
    X2: torch.Tensor,
    N2: torch.Tensor,
    NN2: torch.Tensor,
    R2: torch.Tensor,
    Z2: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Kernel derivative with respect to the coordinates of set 2.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X1, N1, NN1 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    X2, N2, NN2 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R2 : torch.Tensor, shape (n2, max_size2, 3)
    Z2 : torch.Tensor, shape (n2, max_size2), int32
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    K : torch.Tensor, shape (n1, 3 sum(N2))
    """

def kernel_jacobian_t_matvec(
    X1: torch.Tensor,
    N1: torch.Tensor,
    NN1: torch.Tensor,
    X2: torch.Tensor,
    N2: torch.Tensor,
    NN2: torch.Tensor,
    R2: torch.Tensor,
    Z2: torch.Tensor,
    alpha_F: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Energies ``J_t(set1, set2) @ alpha_F`` without forming the Jacobian kernel.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X1, N1, NN1 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    X2, N2, NN2 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    R2 : torch.Tensor, shape (n2, max_size2, 3)
    Z2 : torch.Tensor, shape (n2, max_size2), int32
    alpha_F : torch.Tensor, shape (3 sum(N2),)
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    E : torch.Tensor, shape (n1,)
    """

def kernel_matvec(
    X1: torch.Tensor,
    N1: torch.Tensor,
    NN1: torch.Tensor,
    X2: torch.Tensor,
    N2: torch.Tensor,
    NN2: torch.Tensor,
    alpha: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Energies ``K(set1, set2) @ alpha`` without forming the kernel.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X1, N1, NN1 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    X2, N2, NN2 : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    alpha : torch.Tensor, shape (n2,)
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    E : torch.Tensor, shape (n1,)
    """

def kernel_symm(
    X: torch.Tensor,
    N: torch.Tensor,
    NN: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Symmetric FCHL18 kernel of one set.

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X, N, NN : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    K : torch.Tensor, shape (n, n)
    """

def kernel_symm_rfp(
    X: torch.Tensor,
    N: torch.Tensor,
    NN: torch.Tensor,
    *,
    sigma: float,
    two_body_scaling: float = 2.8284271247461903,
    two_body_width: float = 0.2,
    two_body_power: float = 4.0,
    three_body_scaling: float = 1.6,
    three_body_width: float = 3.141592653589793,
    three_body_power: float = 2.0,
    cut_start: float = 1.0,
    cut_distance: float = 5.0,
    fourier_order: int = 1,
    use_atm: bool = True,
    use_alchemy: bool = False,
    alchemy_period_width: float = 1.6,
    alchemy_group_width: float = 1.6,
) -> torch.Tensor:
    """Symmetric FCHL18 kernel in RFP storage (TRANSR='N', UPLO='U').

    All tensors on one CUDA device; float32 or float64 (one dtype throughout).

    Parameters
    ----------
    X, N, NN : torch.Tensor
        Representations from ``kernelforge.cuda.representations.fchl18.generate``.
    sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
    use_alchemy, alchemy_period_width, alchemy_group_width
        As in kernelforge.kernels.fchl18 (same defaults).

    Returns
    -------
    K_rfp : torch.Tensor, shape (n (n + 1) / 2,)
    """
