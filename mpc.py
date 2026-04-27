"""
Model Predictive Control for the 1D heat equation modal system.

Formulation — incremental-control condensed QP
-----------------------------------------------
Work in error coordinates  z = a − r_vec  with autonomous dynamics

    z_{k+1} = A_d z_k + B_d Δu_k,   Δu_k = u_k − u_ff

where u_ff (feedforward) satisfies  B_d u_ff = (I − A_d) r_vec.

The receding-horizon QP solved at each sampling instant is

    min_{ΔU}  sum_{k=1}^{H-1} z_k^T W z_k + z_H^T P_f z_H
            + sum_{k=0}^{H-1} Δu_k^T Q Δu_k

    s.t.  z_{k+1} = A_d z_k + B_d Δu_k
          Δu_min ≤ Δu_k ≤ Δu_max

with ΔU = [Δu_0; ...; Δu_{H-1}] as the sole decision variable.
The applied control is  u_k = Δu_k + u_ff  (receding horizon: apply k=0 only).

Key properties of this formulation:
  • Free response decays to 0 for stable modes → correct incentive.
  • Stage cost  z^T W z + Δu^T Q Δu  matches the DARE / CARE convention.
  • With P_f = P_d (DARE solution), MPC reproduces discrete LQR as H → ∞.
  • Hessian H_qp is constant → factored once (Cholesky) and reused every step.

API (plain functions):
    A_d, B_d      = build_discrete_matrices(A, B, dt_mpc)
    P_d, K_d      = solve_discrete_lqr(A_d, B_d, W, Q)
    solver        = build_mpc_solver(A_d, B_d, W, Q, P_f, N_horizon, u_min, u_max)
    result        = simulate_mpc(solver, a0, r_vec, dt_mpc, n_steps, W, Q)
"""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import block_diag, cho_factor, cho_solve, solve_discrete_are, solve
from scipy.optimize import minimize, Bounds


# ---------------------------------------------------------------------------
# Discretisation
# ---------------------------------------------------------------------------

def build_discrete_matrices(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Exact zero-order-hold (ZOH) discretisation for a *diagonal* A matrix.

    For diagonal  A = diag(λ_k):
        A_d[k,k] = exp(λ_k · dt)
        B_d[k,:] = (exp(λ_k · dt) − 1) / λ_k  ·  B[k,:]
                   (limit = dt when λ_k = 0)

    Parameters
    ----------
    A   : (N, N) diagonal system matrix (entries ≤ 0 for stable heat modes)
    B   : (N, m) input matrix
    dt  : float  sampling period

    Returns
    -------
    A_d : (N, N) discrete state-transition matrix
    B_d : (N, m) discrete input matrix
    """
    lam = np.diag(A)
    exp_lam_dt = np.exp(lam * dt)
    A_d = np.diag(exp_lam_dt)

    # (exp(lam*dt) − 1) / lam, with l'Hôpital limit dt when lam → 0.
    # Use safe_lam to avoid 0/0 before np.where selects the correct branch.
    safe_lam = np.where(np.abs(lam) < 1e-12, 1.0, lam)
    scale = np.where(np.abs(lam) < 1e-12, dt, (exp_lam_dt - 1.0) / safe_lam)
    B_d = np.diag(scale) @ B

    return A_d, B_d


# ---------------------------------------------------------------------------
# Discrete-time LQR (DARE)
# ---------------------------------------------------------------------------

def solve_discrete_lqr(
    A_d: NDArray[np.float64],
    B_d: NDArray[np.float64],
    W: NDArray[np.float64],
    Q: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Solve the infinite-horizon discrete-time LQR via the DARE.

    Minimises  J = sum_{k=0}^∞ [ z_k^T W z_k + Δu_k^T Q Δu_k ]
    subject to  z_{k+1} = A_d z_k + B_d Δu_k

    Returns
    -------
    P_d : (N, N) DARE solution (optimal value function: V*(z) = z^T P_d z)
    K_d : (m, N) discrete LQR gain,  Δu = −K_d z
    """
    P_d = solve_discrete_are(A_d, B_d, W, Q)
    # K_d = (Q + B_d^T P_d B_d)^{-1} B_d^T P_d A_d
    M = Q + B_d.T @ P_d @ B_d
    K_d = solve(M, B_d.T @ P_d @ A_d)
    return P_d, K_d


# ---------------------------------------------------------------------------
# Prediction matrices (built once, reused every step)
# ---------------------------------------------------------------------------

def _build_prediction_matrices(
    A_d: NDArray[np.float64],
    B_d: NDArray[np.float64],
    N_horizon: int,
) -> tuple[list, NDArray[np.float64]]:
    """
    Precompute powers of A_d and the forced-response Toeplitz matrix S_u.

    Returns
    -------
    Ad_powers : list of H+1 arrays,  Ad_powers[k] = A_d^k
    S_u       : (H·N, H·m) block-lower-triangular,
                S_u[k-1 block, j block] = A_d^{k-1-j} B_d  for j < k
    """
    N, m = B_d.shape
    H = N_horizon

    Ad_powers = [np.eye(N)]
    for _ in range(H):
        Ad_powers.append(A_d @ Ad_powers[-1])

    S_u = np.zeros((H * N, H * m))
    for k in range(1, H + 1):
        for j in range(k):
            power = k - 1 - j
            r_idx = (k - 1) * N
            c_idx = j * m
            S_u[r_idx:r_idx + N, c_idx:c_idx + m] = Ad_powers[power] @ B_d

    return Ad_powers, S_u


# ---------------------------------------------------------------------------
# Solver construction (precomputes all constant QP matrices)
# ---------------------------------------------------------------------------

def build_mpc_solver(
    A_d: NDArray[np.float64],
    B_d: NDArray[np.float64],
    W: NDArray[np.float64],
    Q: NDArray[np.float64],
    P_f: NDArray[np.float64],
    N_horizon: int,
    u_min: NDArray[np.float64] | None = None,
    u_max: NDArray[np.float64] | None = None,
) -> dict:
    """
    Precompute all static MPC matrices for the incremental-control formulation.

    The QP Hessian H_qp = S_u^T W_blk S_u + R_blk is constant (independent
    of state / reference) and is Cholesky-factored once when there are no
    box constraints.

    Parameters
    ----------
    A_d       : (N, N) ZOH state-transition matrix
    B_d       : (N, m) ZOH input matrix
    W         : (N, N) state cost matrix (PSD)
    Q         : (m, m) incremental-control cost matrix (PD)
    P_f       : (N, N) terminal cost matrix; use DARE P_d for optimality
    N_horizon : int    prediction horizon (MPC steps)
    u_min     : (m,) lower bound on the *total* control u, or None
    u_max     : (m,) upper bound on the *total* control u, or None

    Returns
    -------
    solver dict with precomputed fields
    """
    N = A_d.shape[0]
    m = B_d.shape[1]
    H = N_horizon

    Ad_powers, S_u = _build_prediction_matrices(A_d, B_d, H)

    # Block-diagonal cost matrices (H-1 copies of W + P_f at terminal)
    W_blk = block_diag(*([W] * (H - 1) + [P_f]))   # (H·N, H·N)
    R_blk = block_diag(*([Q] * H))                  # (H·m, H·m)

    # QP Hessian (constant)
    H_qp = S_u.T @ W_blk @ S_u + R_blk             # (H·m, H·m)

    # Precompute S_u^T W_blk for fast g_qp computation each step
    SW = S_u.T @ W_blk                              # (H·m, H·N)

    # Feedforward precomputation: u_ff = B_d^+ (I - A_d) r_vec
    # Store B_d pseudoinverse and (I - A_d) so u_ff can be computed on the fly.
    IminusAd = np.eye(N) - A_d                      # (N, N)
    B_d_pinv = np.linalg.pinv(B_d)                  # (m, N)

    has_bounds = (u_min is not None) or (u_max is not None)

    solver = dict(
        A_d=A_d, B_d=B_d,
        Ad_powers=Ad_powers, S_u=S_u,
        SW=SW,
        H_qp=H_qp,
        IminusAd=IminusAd, B_d_pinv=B_d_pinv,
        N_horizon=H, N=N, m=m,
        u_min=u_min, u_max=u_max,
        has_bounds=has_bounds,
    )

    if not has_bounds:
        solver['H_qp_cho'] = cho_factor(H_qp)

    return solver


# ---------------------------------------------------------------------------
# Single-step QP solve
# ---------------------------------------------------------------------------

def solve_mpc_step(
    solver: dict,
    a: NDArray[np.float64],
    r_vec: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Solve the incremental-control MPC QP for the current state.

    Works in error coordinates  z = a − r_vec  so that the free response
    A_d^k z → 0 for stable modes (correct incentive for the DARE terminal cost).

    Parameters
    ----------
    solver : dict returned by build_mpc_solver
    a      : (N,) current modal state
    r_vec  : (N,) target modal coefficients

    Returns
    -------
    u : (m,) optimal applied control  u = Δu_0 + u_ff
    """
    H = solver['N_horizon']
    m = solver['m']
    Ad_powers = solver['Ad_powers']
    SW = solver['SW']

    # Error at current step
    z0 = a - r_vec

    # Free-response in error coordinates: s_z[k] = A_d^k z0  (decays to 0)
    s_z = np.concatenate([Ad_powers[k] @ z0 for k in range(1, H + 1)])

    # Linear term of the QP  (depends on current z0)
    g_qp = SW @ s_z

    if not solver['has_bounds']:
        DeltaU_opt = cho_solve(solver['H_qp_cho'], -g_qp)
    else:
        u_min = solver['u_min']
        u_max = solver['u_max']
        # Compute feedforward for bound shifting: Δu ∈ [u_min - u_ff, u_max - u_ff]
        u_ff = solver['B_d_pinv'] @ (solver['IminusAd'] @ r_vec)
        lb = (np.tile(u_min, H) - np.tile(u_ff, H)) if u_min is not None else np.full(H * m, -np.inf)
        ub = (np.tile(u_max, H) - np.tile(u_ff, H)) if u_max is not None else np.full(H * m,  np.inf)
        H_qp = solver['H_qp']
        result = minimize(
            fun=lambda dU: float(dU @ H_qp @ dU) + 2.0 * float(g_qp @ dU),
            x0=np.zeros(H * m),
            jac=lambda dU: 2.0 * H_qp @ dU + 2.0 * g_qp,
            method='L-BFGS-B',
            bounds=Bounds(lb, ub),
            options={'ftol': 1e-12, 'gtol': 1e-10},
        )
        DeltaU_opt = result.x

    # Feedforward: u_ff satisfies  B_d u_ff = (I - A_d) r_vec
    u_ff = solver['B_d_pinv'] @ (solver['IminusAd'] @ r_vec)

    # Applied control = incremental optimum + feedforward
    return DeltaU_opt[:m] + u_ff


# ---------------------------------------------------------------------------
# Closed-loop MPC simulation
# ---------------------------------------------------------------------------

def simulate_mpc(
    solver: dict,
    a0: NDArray[np.float64],
    r_vec: NDArray[np.float64],
    dt_mpc: float,
    n_steps: int,
    W: NDArray[np.float64],
    Q: NDArray[np.float64],
    verbose: bool = False,
) -> dict:
    """
    Run the MPC closed-loop simulation (receding horizon).

    State is propagated with the exact ZOH model consistent with the QP.
    The logged stage cost uses the FULL control u (matching the LQR log
    convention in simulate_closed_loop / simulate_lqr_zoh).

    Parameters
    ----------
    solver  : dict from build_mpc_solver
    a0      : (N,) initial modal state
    r_vec   : (N,) target modal coefficients
    dt_mpc  : float  sampling period (for time grid)
    n_steps : int    total MPC steps
    W       : (N, N) state cost matrix
    Q       : (m, m) control cost matrix
    verbose : bool   print progress every 50 steps

    Returns
    -------
    dict with keys: a_hist, u_hist, cost_hist, time_grid
    """
    N = solver['N']
    m = solver['m']
    A_d = solver['A_d']
    B_d = solver['B_d']

    a_hist = np.empty((n_steps + 1, N))
    u_hist = np.empty((n_steps, m))
    cost_hist = np.empty(n_steps)
    time_grid = np.linspace(0.0, n_steps * dt_mpc, n_steps + 1)

    a = a0.copy()
    a_hist[0] = a

    for n in range(n_steps):
        if verbose and n % 50 == 0:
            print(f'  MPC step {n:4d}/{n_steps}', end='\r')

        u = solve_mpc_step(solver, a, r_vec)
        u_hist[n] = u

        z = a - r_vec
        cost_hist[n] = z @ W @ z + u @ Q @ u   # full-control cost (matches LQR convention)

        a = A_d @ a + B_d @ u
        a_hist[n + 1] = a

    if verbose:
        print(f'  MPC done ({n_steps} steps)        ')

    return {
        'a_hist': a_hist,
        'u_hist': u_hist,
        'cost_hist': cost_hist,
        'time_grid': time_grid,
    }
