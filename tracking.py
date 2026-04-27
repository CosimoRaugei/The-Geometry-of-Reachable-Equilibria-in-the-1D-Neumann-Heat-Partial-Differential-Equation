"""
Reference-tracking helpers for the 1D heat-equation LQR model.

The key idea is to replace an unreachable modal target r_vec by the closest
reachable equilibrium pair (x_eq, u_eq) satisfying

    A x_eq + B u_eq = 0.

The infinite-horizon LQR is then posed in deviation variables

    z = x - x_eq,    v = u - u_eq,

which yields finite cost even when the steady heating u_eq is nonzero.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _nullspace(matrix: NDArray[np.float64], rcond: float | None = None) -> NDArray[np.float64]:
    """Return an orthonormal basis for the nullspace of ``matrix``."""
    _, s, vh = np.linalg.svd(matrix, full_matrices=True)
    if rcond is None:
        rcond = np.finfo(s.dtype).eps * max(matrix.shape)
    rank = np.sum(s > rcond * s[0]) if s.size else 0
    return vh[rank:].T.copy()


def _sqrt_psd(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Symmetric square root of a positive semidefinite matrix."""
    sym = 0.5 * (matrix + matrix.T)
    evals, evecs = np.linalg.eigh(sym)
    evals = np.clip(evals, 0.0, None)
    return evecs @ np.diag(np.sqrt(evals)) @ evecs.T


def project_target_to_equilibrium(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    r_vec: NDArray[np.float64],
    W: NDArray[np.float64],
    Q: NDArray[np.float64] | None = None,
    rcond: float | None = None,
) -> dict:
    """
    Compute the closest reachable equilibrium pair ``(x_eq, u_eq)``.

    The modal state is chosen by

        min  1/2 ||x - r_vec||_W^2
        s.t. A x + B u = 0,

    and the returned equilibrium control is the minimum-Q-norm control among
    all controls that realize ``x_eq``.
    """
    N = A.shape[0]
    m = B.shape[1]

    if A.shape != (N, N):
        raise ValueError(f"A shape mismatch: {A.shape}")
    if B.shape != (N, m):
        raise ValueError(f"B shape mismatch: {B.shape}")
    if W.shape != (N, N):
        raise ValueError(f"W shape mismatch: {W.shape}")
    if Q is not None and Q.shape != (m, m):
        raise ValueError(f"Q shape mismatch: {Q.shape}")

    constraint = np.hstack([A, B])
    null_basis = _nullspace(constraint, rcond=rcond)
    if null_basis.size == 0:
        raise ValueError("The equilibrium set { (x, u) : A x + B u = 0 } is empty.")

    W_sqrt = _sqrt_psd(W)
    objective_map = np.hstack([W_sqrt, np.zeros((N, m))])

    coeffs, _, _, _ = np.linalg.lstsq(
        objective_map @ null_basis,
        W_sqrt @ r_vec,
        rcond=rcond,
    )
    equilibrium_pair = null_basis @ coeffs

    x_eq = equilibrium_pair[:N]
    rhs = -A @ x_eq

    if Q is None:
        u_eq, _, _, _ = np.linalg.lstsq(B, rhs, rcond=rcond)
    else:
        Q_sqrt = _sqrt_psd(Q)
        identity_m = np.eye(m)
        Q_sqrt_inv = np.linalg.solve(Q_sqrt, identity_m)
        y, _, _, _ = np.linalg.lstsq(B @ Q_sqrt_inv, rhs, rcond=rcond)
        u_eq = Q_sqrt_inv @ y

    error_vec = x_eq - r_vec
    target_norm = float(np.sqrt(r_vec @ W @ r_vec))
    error_norm = float(np.sqrt(error_vec @ W @ error_vec))
    rel_error = error_norm / target_norm if target_norm > 0.0 else 0.0

    return {
        "x_eq": x_eq,
        "u_eq": u_eq,
        "equilibrium_residual": A @ x_eq + B @ u_eq,
        "target_error_vec": error_vec,
        "target_error_norm": error_norm,
        "target_rel_error": rel_error,
    }


def simulate_equilibrium_tracking(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    K: NDArray[np.float64],
    a0: NDArray[np.float64],
    x_eq: NDArray[np.float64],
    u_eq: NDArray[np.float64],
    dt: float,
    n_steps: int,
    Q: NDArray[np.float64] | None = None,
    W: NDArray[np.float64] | None = None,
) -> dict:
    """
    Simulate the shifted closed loop

        u = u_eq - K (a - x_eq).
    """
    N = A.shape[0]
    m = B.shape[1]

    a_hist = np.empty((n_steps + 1, N))
    u_hist = np.empty((n_steps, m))
    time_grid = np.linspace(0.0, n_steps * dt, n_steps + 1)

    compute_cost = (Q is not None) and (W is not None)
    cost_hist = np.empty(n_steps) if compute_cost else None

    a = a0.copy()
    a_hist[0] = a

    for n in range(n_steps):
        z = a - x_eq
        v = -K @ z
        u = u_eq + v
        u_hist[n] = u

        if compute_cost:
            cost_hist[n] = z @ W @ z + v @ Q @ v

        a = a + dt * (A @ a + B @ u)
        a_hist[n + 1] = a

    return {
        "a_hist": a_hist,
        "u_hist": u_hist,
        "cost_hist": cost_hist,
        "time_grid": time_grid,
    }
