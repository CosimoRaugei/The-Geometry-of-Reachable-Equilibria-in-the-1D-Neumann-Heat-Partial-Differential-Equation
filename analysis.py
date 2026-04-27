"""
Analysis helpers for steady-state tracking limits in the 1D heat demo.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _nullspace(matrix: NDArray[np.float64], rcond: float | None = None) -> NDArray[np.float64]:
    """Return an orthonormal basis for the nullspace of ``matrix``."""
    _, svals, vh = np.linalg.svd(matrix, full_matrices=True)
    if rcond is None:
        rcond = np.finfo(svals.dtype).eps * max(matrix.shape)
    rank = np.sum(svals > rcond * svals[0]) if svals.size else 0
    return vh[rank:].T.copy()


def best_steady_state_for_target(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    r_vec: NDArray[np.float64],
    rcond: float | None = None,
) -> dict[str, NDArray[np.float64] | float]:
    """
    Compute the equilibrium closest to ``r_vec`` in modal ``L2`` norm.

    The equilibrium set is defined by ``A @ a + B @ u = 0``.
    """
    n_state = A.shape[0]
    constraint = np.hstack([A, B])
    basis = _nullspace(constraint, rcond=rcond)

    if basis.size == 0:
        a_star = np.zeros(n_state)
        u_star = np.zeros(B.shape[1])
    else:
        state_basis = basis[:n_state, :]
        coeffs, _, _, _ = np.linalg.lstsq(state_basis, r_vec, rcond=rcond)
        equilibrium = basis @ coeffs
        a_star = equilibrium[:n_state]
        u_star = equilibrium[n_state:]

    residual = A @ a_star + B @ u_star
    modal_error = np.linalg.norm(a_star - r_vec)
    return {
        "a_star": a_star,
        "u_star": u_star,
        "equilibrium_residual": np.linalg.norm(residual),
        "modal_error": modal_error,
    }


def closed_loop_equilibrium(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    K: NDArray[np.float64],
    r_vec: NDArray[np.float64],
) -> dict[str, NDArray[np.float64] | float]:
    """
    Compute the steady state of the notebook's LQR law with least-squares feedforward.
    """
    u_ff, _, _, _ = np.linalg.lstsq(B, -A @ r_vec, rcond=None)
    mismatch = A @ r_vec + B @ u_ff
    z_ss = -np.linalg.solve(A - B @ K, mismatch)
    a_ss = r_vec + z_ss
    u_ss = -K @ z_ss + u_ff

    return {
        "a_ss": a_ss,
        "u_ss": u_ss,
        "feedforward_mismatch": np.linalg.norm(mismatch),
        "modal_error": np.linalg.norm(z_ss),
    }


def l2_error_on_grid(
    x_grid: NDArray[np.float64],
    values: NDArray[np.float64],
    reference: NDArray[np.float64],
) -> float:
    """Approximate ``||values - reference||_{L2(0,1)}`` on ``x_grid``."""
    return float(np.sqrt(np.trapezoid((values - reference) ** 2, x_grid)))
