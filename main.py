"""
Full pipeline: build model, solve LQR, simulate closed loop, plot results.

Run from the repository root:
    python -m heat_lqr_1d.main
"""

import numpy as np
import matplotlib.pyplot as plt

from .basis import evaluate_basis_matrix, eigenvalue_vector
from .controls import build_control_family
from .projection import (
    project_callable_to_basis,
    assemble_B_matrix,
    assemble_W_matrix,
)
from .lqr import solve_lqr
from .simulate import simulate_closed_loop
from .reconstruction import reconstruct_temperature, reconstruct_trajectory
from .plots import (
    plot_control_shapes,
    plot_target_and_initial,
    plot_state_snapshots,
    plot_modal_coefficients,
    plot_controls,
    plot_tracking_error,
    plot_cumulative_cost,
)
from .config import DEFAULT_CONFIG, make_target_callable, make_T0_callable


def run(cfg: dict | None = None) -> dict:
    """
    Execute the full LQR pipeline and return all computed objects.

    Parameters
    ----------
    cfg : dict or None
        Configuration dictionary.  If None, uses DEFAULT_CONFIG.

    Returns
    -------
    results : dict with all matrices, gains, trajectories, and figures.
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    N = cfg["N_modes"]
    M = cfg["x_grid_size"]
    dt = cfg["dt"]
    Tfinal = cfg["Tfinal"]
    n_steps = int(round(Tfinal / dt))

    # ---- spatial grid ----
    x_grid = np.linspace(0.0, 1.0, M)

    # ---- basis matrix E (M x N) ----
    E = evaluate_basis_matrix(x_grid, N)

    # ---- eigenvalues and system matrix A = -diag(lambda_k) ----
    lam = eigenvalue_vector(N)
    A = np.diag(-lam)

    # ---- control shapes Phi (M x m) and input matrix B (N x m) ----
    Phi = build_control_family(x_grid, cfg["control_specs"])
    m = Phi.shape[1]
    B = assemble_B_matrix(x_grid, E, Phi)

    # ---- target and initial condition ----
    r_callable = make_target_callable(cfg)
    T0_callable = make_T0_callable(cfg)

    r_values = r_callable(x_grid)           # physical-space target
    T0_values = T0_callable(x_grid)         # physical-space initial condition

    r_vec = project_callable_to_basis(r_callable, x_grid, E)
    a0 = project_callable_to_basis(T0_callable, x_grid, E)

    # ---- cost matrices ----
    psi_values = cfg["psi"]
    if psi_values is not None and callable(psi_values):
        psi_values = psi_values(x_grid)

    W = assemble_W_matrix(x_grid, E, psi_values)
    Q = cfg["Q_scalar"] * np.eye(m)

    # ---- diagnostics: matrix dimensions ----
    print("=" * 60)
    print("HEAT EQUATION LQR — PROBLEM DIMENSIONS")
    print("=" * 60)
    print(f"  N (modes)       = {N}")
    print(f"  m (controls)    = {m}")
    print(f"  M (grid points) = {M}")
    print(f"  A : {A.shape}")
    print(f"  B : {B.shape}")
    print(f"  W : {W.shape}")
    print(f"  Q : {Q.shape}")

    # ---- solve LQR ----
    P, K = solve_lqr(A, B, W, Q)
    print(f"  K : {K.shape}")

    # ---- closed-loop eigenvalues ----
    A_cl = A - B @ K
    cl_eigs = np.linalg.eigvals(A_cl)
    print(f"\nClosed-loop eigenvalues (real parts):")
    for i, ev in enumerate(sorted(cl_eigs.real)):
        print(f"  mode {i:2d}: Re(lambda) = {ev:+.6f}")

    # ---- initial / final error ----
    err0 = np.linalg.norm(a0 - r_vec)
    print(f"\n||a0 - r_vec|| = {err0:.6f}")

    # ---- simulate ----
    result = simulate_closed_loop(A, B, K, a0, r_vec, dt, n_steps, Q=Q, W=W)
    a_hist = result["a_hist"]
    u_hist = result["u_hist"]
    cost_hist = result["cost_hist"]
    time_grid = result["time_grid"]

    errT = np.linalg.norm(a_hist[-1] - r_vec)
    print(f"||a_T - r_vec|| = {errT:.6f}")

    total_cost = np.sum(cost_hist) * dt if cost_hist is not None else None
    if total_cost is not None:
        print(f"\nApproximate total cost J ≈ {total_cost:.6f}")
    print("=" * 60)

    # ---- reconstruct temperature field ----
    T_hist = reconstruct_trajectory(a_hist, E)

    # ---- plots ----
    figs = {}

    figs["control_shapes"] = plot_control_shapes(x_grid, Phi)

    figs["initial_target"] = plot_target_and_initial(x_grid, T0_values, r_values)

    # Snapshot indices: t = 0, 0.05, 0.1, 0.2, 0.5, 1.0, Tfinal
    snapshot_times = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, Tfinal]
    snapshot_indices = [min(int(round(t / dt)), n_steps) for t in snapshot_times]
    figs["snapshots"] = plot_state_snapshots(
        x_grid, T_hist, time_grid, snapshot_indices, r_values=r_values
    )

    figs["modes"] = plot_modal_coefficients(time_grid, a_hist, n_modes_plot=6)

    figs["controls"] = plot_controls(time_grid[:-1], u_hist)

    figs["tracking_error"] = plot_tracking_error(time_grid, T_hist, r_values)

    if cost_hist is not None:
        figs["cumulative_cost"] = plot_cumulative_cost(time_grid, cost_hist, dt)

    plt.show()

    return {
        "x_grid": x_grid,
        "E": E,
        "A": A,
        "B": B,
        "W": W,
        "Q": Q,
        "P": P,
        "K": K,
        "Phi": Phi,
        "a0": a0,
        "r_vec": r_vec,
        "a_hist": a_hist,
        "u_hist": u_hist,
        "cost_hist": cost_hist,
        "time_grid": time_grid,
        "T_hist": T_hist,
        "figs": figs,
    }


if __name__ == "__main__":
    run()
