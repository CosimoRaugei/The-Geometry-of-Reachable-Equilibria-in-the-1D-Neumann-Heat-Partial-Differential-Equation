"""
Neumann Laplacian eigenbasis on [0, 1].

Eigenfunctions of -d^2/dx^2 with homogeneous Neumann BC:
    e_0(x) = 1
    e_k(x) = sqrt(2) cos(k pi x),   k >= 1

These are orthonormal in L^2(0,1).

Associated eigenvalues:
    lambda_0 = 0
    lambda_k = (k pi)^2,   k >= 1
"""

import numpy as np
from numpy.typing import NDArray


def neumann_eigenvalue(k: int) -> float:
    """Return the k-th eigenvalue of -Delta with Neumann BC on [0,1]."""
    return (k * np.pi) ** 2


def neumann_basis_function(k: int, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Evaluate the k-th Neumann eigenfunction on the array x.

    Parameters
    ----------
    k : int
        Mode index (k >= 0).
    x : array of shape (M,)
        Spatial evaluation points in [0, 1].

    Returns
    -------
    e_k : array of shape (M,)
        Values of e_k(x).
    """
    if k == 0:
        return np.ones_like(x)
    return np.sqrt(2.0) * np.cos(k * np.pi * x)


def eigenvalue_vector(N: int) -> NDArray[np.float64]:
    """Return array of the first N eigenvalues [lambda_0, ..., lambda_{N-1}]."""
    return np.array([neumann_eigenvalue(k) for k in range(N)])


def evaluate_basis_matrix(x_grid: NDArray[np.float64], N: int) -> NDArray[np.float64]:
    """
    Build the basis evaluation matrix E of shape (M, N).

    E[j, k] = e_k(x_grid[j])

    Parameters
    ----------
    x_grid : array of shape (M,)
        Spatial grid points.
    N : int
        Number of modes to include (k = 0, ..., N-1).

    Returns
    -------
    E : array of shape (M, N)
    """
    M = len(x_grid)
    E = np.empty((M, N))
    for k in range(N):
        E[:, k] = neumann_basis_function(k, x_grid)
    return E
