"""
Time integration of the closed-loop system via forward Euler.

Dynamics:    a_dot = A a + B u
Feedback:    u = -K (a - r_vec) + u_ff

where u_ff solves B u_ff = -A r_vec (least-squares) to compensate for the
fact that r_vec is generally not an equilibrium of the uncontrolled PDE.

Euler step:  a_{n+1} = a_n + dt * (A a_n + B u_n)
"""

import numpy as np
from numpy.typing import NDArray


def simulate_closed_loop(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    K: NDArray[np.float64],
    a0: NDArray[np.float64],
    r_vec: NDArray[np.float64],
    dt: float,
    n_steps: int,
    Q: NDArray[np.float64] | None = None,
    W: NDArray[np.float64] | None = None,
    beta: float = 0.0,
) -> dict:
    """
    Simulate the closed-loop system with forward Euler.

    Parameters
    ----------
    A      : (N, N) modal system matrix
    B      : (N, m) input matrix
    K      : (m, N) feedback gain
    a0     : (N,)   initial modal coefficients
    r_vec  : (N,)   target modal coefficients
    dt     : float  time step
    n_steps: int    number of time steps
    Q      : (m, m) control cost matrix (optional, for cost computation)
    W      : (N, N) state cost matrix   (optional, for cost computation)
    beta   : float  discount rate for the stage cost (exp(-beta*t) weighting)

    Returns
    -------
    dict with keys:
        a_hist    : (n_steps+1, N) modal state trajectory
        u_hist    : (n_steps, m)   control trajectory
        cost_hist : (n_steps,)     stage cost at each step (if Q, W given)
        time_grid : (n_steps+1,)   time values
    """
    N = A.shape[0]
    m = B.shape[1]

    a_hist = np.empty((n_steps + 1, N))
    u_hist = np.empty((n_steps, m))
    time_grid = np.linspace(0.0, n_steps * dt, n_steps + 1)

    compute_cost = (Q is not None) and (W is not None)
    cost_hist = np.empty(n_steps) if compute_cost else None

    # Feedforward: compensate for the fact that r_vec is not an equilibrium.
    # At steady state we need A @ r_vec + B @ u_ff = 0, so solve in least-squares sense.
    u_ff, _, _, _ = np.linalg.lstsq(B, -A @ r_vec, rcond=None)

    a = a0.copy()
    a_hist[0] = a

    for n in range(n_steps):
        # Error and feedback + feedforward
        z = a - r_vec
        u = -K @ z + u_ff

        u_hist[n] = u

        # Discounted stage cost: exp(-beta*t) * [(a-r)^T W (a-r) + u^T Q u]
        if compute_cost:
            t_n = n * dt
            cost_hist[n] = np.exp(-beta * t_n) * (z @ W @ z + u @ Q @ u)

        # Forward Euler
        a = a + dt * (A @ a + B @ u)
        a_hist[n + 1] = a

    return {
        "a_hist": a_hist,
        "u_hist": u_hist,
        "cost_hist": cost_hist,
        "time_grid": time_grid,
    }


def simulate_lqr_zoh(
    A_d: NDArray[np.float64],
    B_d: NDArray[np.float64],
    K: NDArray[np.float64],
    a0: NDArray[np.float64],
    r_vec: NDArray[np.float64],
    dt_mpc: float,
    n_steps: int,
    Q: NDArray[np.float64] | None = None,
    W: NDArray[np.float64] | None = None,
) -> dict:
    """
    LQR closed-loop simulation using the ZOH-discrete model.

    Uses the same discretisation as the MPC solver so that comparisons
    between LQR and MPC are made on equal footing (same dt, same model).

    Feedback law:   u = -K (a - r) + u_ff
    Feedforward:    B_d u_ff = (I - A_d) r_vec   (least-squares)
    Propagation:    a_{n+1} = A_d a_n + B_d u_n

    Parameters
    ----------
    A_d    : (N, N) ZOH state-transition matrix
    B_d    : (N, m) ZOH input matrix
    K      : (m, N) LQR feedback gain
    a0     : (N,)   initial modal coefficients
    r_vec  : (N,)   target modal coefficients
    dt_mpc : float  sampling period (for time grid only)
    n_steps: int    number of steps
    Q      : (m, m) control cost (optional, for cost logging)
    W      : (N, N) state cost   (optional, for cost logging)

    Returns
    -------
    dict with keys: a_hist, u_hist, cost_hist, time_grid
    """
    N = A_d.shape[0]
    m = B_d.shape[1]

    a_hist = np.empty((n_steps + 1, N))
    u_hist = np.empty((n_steps, m))
    time_grid = np.linspace(0.0, n_steps * dt_mpc, n_steps + 1)

    compute_cost = (Q is not None) and (W is not None)
    cost_hist = np.empty(n_steps) if compute_cost else None

    # Feedforward: steady state requires A_d r + B_d u_ff = r
    # => B_d u_ff = (I - A_d) r_vec
    u_ff, _, _, _ = np.linalg.lstsq(B_d, (np.eye(N) - A_d) @ r_vec, rcond=None)

    a = a0.copy()
    a_hist[0] = a

    for n in range(n_steps):
        z = a - r_vec
        u = -K @ z + u_ff
        u_hist[n] = u

        if compute_cost:
            cost_hist[n] = z @ W @ z + u @ Q @ u

        a = A_d @ a + B_d @ u
        a_hist[n + 1] = a

    return {
        "a_hist": a_hist,
        "u_hist": u_hist,
        "cost_hist": cost_hist,
        "time_grid": time_grid,
    }
