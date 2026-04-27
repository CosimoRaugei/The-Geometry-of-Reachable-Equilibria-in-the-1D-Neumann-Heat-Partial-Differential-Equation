"""
Numerical projection routines using the trapezoidal rule.

All integrals are over [0, 1] on a uniform grid.
"""

import numpy as np
from numpy.typing import NDArray
from typing import Callable


def _trapz_weights(x_grid: NDArray[np.float64]) -> NDArray[np.float64]:
    """Trapezoidal quadrature weights for a (possibly non-uniform) grid."""
    w = np.zeros_like(x_grid)
    dx = np.diff(x_grid)
    w[:-1] += 0.5 * dx
    w[1:] += 0.5 * dx
    return w


def project_function_to_basis(
    f_values: NDArray[np.float64],
    x_grid: NDArray[np.float64],
    E: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Project a function (given on x_grid) onto the truncated basis.

    c_k = int_0^1 f(x) e_k(x) dx  ≈  sum_j w_j f(x_j) e_k(x_j)

    Parameters
    ----------
    f_values : array of shape (M,)
    x_grid   : array of shape (M,)
    E        : basis matrix of shape (M, N)

    Returns
    -------
    c : array of shape (N,)
    """
    w = _trapz_weights(x_grid)
    # c = E^T (w * f)
    return E.T @ (w * f_values)


def project_callable_to_basis(
    f_callable: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    x_grid: NDArray[np.float64],
    E: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Same as project_function_to_basis but accepts a callable f(x)."""
    return project_function_to_basis(f_callable(x_grid), x_grid, E)


def assemble_B_matrix(
    x_grid: NDArray[np.float64],
    E: NDArray[np.float64],
    Phi: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Assemble the input matrix B of shape (N, m).

    B[k, i] = int_0^1 phi_i(x) e_k(x) dx

    Parameters
    ----------
    x_grid : array of shape (M,)
    E      : basis matrix of shape (M, N)
    Phi    : control-shape matrix of shape (M, m)

    Returns
    -------
    B : array of shape (N, m)
    """
    w = _trapz_weights(x_grid)
    N = E.shape[1]
    m = Phi.shape[1]
    B = np.empty((N, m))
    for i in range(m):
        # B[:, i] = E^T (w * Phi[:, i])
        B[:, i] = E.T @ (w * Phi[:, i])
    return B


def assemble_W_matrix(
    x_grid: NDArray[np.float64],
    E: NDArray[np.float64],
    psi_values: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """
    Assemble the state-weighting matrix W of shape (N, N).

    W[k, l] = int_0^1 psi(x) e_k(x) e_l(x) dx

    If psi is None (uniform weight 1), and the basis is orthonormal,
    then W = I.  We still compute it numerically to stay general.

    Parameters
    ----------
    x_grid     : array of shape (M,)
    E          : basis matrix of shape (M, N)
    psi_values : array of shape (M,) or None

    Returns
    -------
    W : array of shape (N, N), symmetric positive semi-definite
    """
    w = _trapz_weights(x_grid)
    if psi_values is None:
        # W_kl = int e_k e_l dx  ≈ E^T diag(w) E  (should be ≈ I for ON basis)
        return E.T @ (w[:, None] * E)
    else:
        # W_kl = int psi e_k e_l dx  ≈ E^T diag(w * psi) E
        return E.T @ ((w * psi_values)[:, None] * E)
