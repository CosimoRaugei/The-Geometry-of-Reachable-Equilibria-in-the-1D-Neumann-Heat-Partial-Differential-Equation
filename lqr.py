"""
Continuous-time infinite-horizon LQR via the algebraic Riccati equation.

Problem:
    minimise  J = int_0^inf [ z^T W z + u^T Q u ] dt
    subject to  z_dot = A z + B u

Solution:
    u = -K z,   K = Q^{-1} B^T P
where P solves the continuous algebraic Riccati equation (CARE):
    A^T P + P A - P B Q^{-1} B^T P + W = 0
"""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_continuous_are, solve


def solve_lqr(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    W: NDArray[np.float64],
    Q: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Solve the continuous-time LQR problem.

    Parameters
    ----------
    A : (N, N) system matrix
    B : (N, m) input matrix
    W : (N, N) state cost matrix  (positive semi-definite)
    Q : (m, m) control cost matrix (positive definite)

    Returns
    -------
    P : (N, N) solution of the CARE
    K : (m, N) feedback gain,  u = -K z
    """
    N = A.shape[0]
    m = B.shape[1]
    assert A.shape == (N, N), f"A shape mismatch: {A.shape}"
    assert B.shape == (N, m), f"B shape mismatch: {B.shape}"
    assert W.shape == (N, N), f"W shape mismatch: {W.shape}"
    assert Q.shape == (m, m), f"Q shape mismatch: {Q.shape}"

    # scipy convention:  A^T X + X A - X B R^{-1} B^T X + Q = 0
    # Our convention:    A^T P + P A - P B Q^{-1} B^T P + W = 0
    # So we pass (A, B, Q_scipy=W, R_scipy=Q).
    P = solve_continuous_are(A, B, W, Q)

    # K = Q^{-1} B^T P   (avoid explicit inverse by solving Q K = B^T P)
    K = solve(Q, B.T @ P)

    return P, K
