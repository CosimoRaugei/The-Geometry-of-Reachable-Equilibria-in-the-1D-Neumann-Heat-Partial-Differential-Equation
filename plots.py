"""
Matplotlib visualisation routines.  Plain matplotlib only, no seaborn.
"""

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

try:
    from IPython.display import HTML
except ImportError:
    HTML = None


def plot_control_shapes(
    x_grid: NDArray[np.float64],
    Phi: NDArray[np.float64],
    title: str = "Control source shapes",
) -> plt.Figure:
    """Plot each column of Phi as a spatial function."""
    fig, ax = plt.subplots(figsize=(7, 3))
    m = Phi.shape[1]
    for i in range(m):
        ax.plot(x_grid, Phi[:, i], label=f"$\\phi_{{{i+1}}}$")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$\\phi_i(x)$")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_target_and_initial(
    x_grid: NDArray[np.float64],
    T0: NDArray[np.float64],
    r: NDArray[np.float64],
    title: str = "Initial and target profiles",
) -> plt.Figure:
    """Plot the initial temperature and the target profile."""
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(x_grid, T0, label="$T_0(x)$", linewidth=2)
    ax.plot(x_grid, r, "--", label="$r(x)$ (target)", linewidth=2)
    ax.set_xlabel("$x$")
    ax.set_ylabel("Temperature")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_reference_comparison(
    x_grid: NDArray[np.float64],
    r_values: NDArray[np.float64],
    r_eq_values: NDArray[np.float64],
    title: str = "Desired target and best achievable steady target",
) -> plt.Figure:
    """Compare the desired target with the closest reachable equilibrium target."""
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(x_grid, r_values, "--", linewidth=2, label="desired target $r(x)$")
    ax.plot(x_grid, r_eq_values, linewidth=2, label="reachable equilibrium $r_*(x)$")
    ax.set_xlabel("$x$")
    ax.set_ylabel("Temperature")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_state_snapshots(
    x_grid: NDArray[np.float64],
    T_hist: NDArray[np.float64],
    time_grid: NDArray[np.float64],
    snapshot_indices: list[int],
    r_values: NDArray[np.float64] | None = None,
    title: str = "Temperature snapshots",
) -> plt.Figure:
    """Plot temperature profiles at selected time indices."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for idx in snapshot_indices:
        t = time_grid[idx]
        ax.plot(x_grid, T_hist[idx], label=f"$t = {t:.3f}$")
    if r_values is not None:
        ax.plot(x_grid, r_values, "k--", linewidth=2, label="target $r(x)$")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$T(x, t)$")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_modal_coefficients(
    time_grid: NDArray[np.float64],
    a_hist: NDArray[np.float64],
    n_modes_plot: int = 6,
    title: str = "Modal coefficients",
) -> plt.Figure:
    """Plot the first few modal coefficients over time."""
    fig, ax = plt.subplots(figsize=(7, 4))
    N = min(n_modes_plot, a_hist.shape[1])
    for k in range(N):
        ax.plot(time_grid, a_hist[:, k], label=f"$a_{{{k}}}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$a_k(t)$")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_controls(
    time_grid: NDArray[np.float64],
    u_hist: NDArray[np.float64],
    title: str = "Control inputs",
) -> plt.Figure:
    """Plot control signals over time."""
    fig, ax = plt.subplots(figsize=(7, 3))
    m = u_hist.shape[1]
    for i in range(m):
        ax.plot(time_grid, u_hist[:, i], label=f"$u_{{{i+1}}}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$u_i(t)$")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_tracking_error_pair(
    time_grid: NDArray[np.float64],
    T_hist: NDArray[np.float64],
    r_values: NDArray[np.float64],
    r_eq_values: NDArray[np.float64],
    title: str = "Tracking errors to the physical and reachable targets",
) -> plt.Figure:
    """Overlay L2 errors to the original target and the reachable equilibrium."""
    M = T_hist.shape[1]
    dx = 1.0 / (M - 1)

    diff_target = T_hist - r_values[None, :]
    diff_eq = T_hist - r_eq_values[None, :]
    err_target = np.sqrt(np.trapezoid(diff_target ** 2, dx=dx, axis=1))
    err_eq = np.sqrt(np.trapezoid(diff_eq ** 2, dx=dx, axis=1))

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(time_grid, err_target, linewidth=2, label="$\\|T-r\\|_{L^2}$")
    ax.plot(time_grid, err_eq, linewidth=2, label="$\\|T-r_*\\|_{L^2}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("error")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_tracking_error(
    time_grid: NDArray[np.float64],
    T_hist: NDArray[np.float64],
    r_values: NDArray[np.float64],
    title: str = "Tracking error $\\|T(\\cdot,t) - r\\|_{L^2}$",
) -> plt.Figure:
    """Plot the L^2 tracking error over time (approximate via grid)."""
    n_steps_plus_1 = T_hist.shape[0]
    M = T_hist.shape[1]
    dx = 1.0 / (M - 1)
    errors = np.empty(n_steps_plus_1)
    for n in range(n_steps_plus_1):
        diff = T_hist[n] - r_values
        errors[n] = np.sqrt(np.trapezoid(diff**2, dx=dx))
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(time_grid, errors, linewidth=2)
    ax.set_xlabel("$t$")
    ax.set_ylabel("$\\|T - r\\|_{L^2}$")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cumulative_cost(
    time_grid: NDArray[np.float64],
    cost_hist: NDArray[np.float64],
    dt: float,
    title: str = "Cumulative cost",
) -> plt.Figure:
    """Plot the running integral of the stage cost."""
    cumulative = np.cumsum(cost_hist) * dt
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(time_grid[:-1], cumulative, linewidth=2)
    ax.set_xlabel("$t$")
    ax.set_ylabel("$\\int_0^t \\ell(\\tau)\\,d\\tau$")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_tracking_error_comparison(
    time_grid: NDArray[np.float64],
    T_hist_lqr: NDArray[np.float64],
    T_hist_mpc: NDArray[np.float64],
    r_values: NDArray[np.float64],
    title: str = "Tracking error comparison",
) -> plt.Figure:
    """Overlay L^2 tracking errors for LQR and MPC (same time grid)."""
    M = T_hist_lqr.shape[1]
    dx = 1.0 / (M - 1)

    def _l2_error(T_hist):
        diff = T_hist - r_values[None, :]
        return np.sqrt(np.trapezoid(diff ** 2, dx=dx, axis=1))

    err_lqr = _l2_error(T_hist_lqr)
    err_mpc = _l2_error(T_hist_mpc)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(time_grid, err_lqr, label="LQR", linewidth=2)
    ax.plot(time_grid, err_mpc, label="MPC", linewidth=2, linestyle="--")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$\\|T - r\\|_{L^2}$")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cumulative_cost_comparison(
    time_grid: NDArray[np.float64],
    cost_hist_lqr: NDArray[np.float64],
    cost_hist_mpc: NDArray[np.float64],
    dt: float,
    title: str = "Cumulative cost comparison",
) -> plt.Figure:
    """Overlay cumulative stage costs for LQR and MPC."""
    cum_lqr = np.cumsum(cost_hist_lqr) * dt
    cum_mpc = np.cumsum(cost_hist_mpc) * dt

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(time_grid[:-1], cum_lqr, label="LQR", linewidth=2)
    ax.plot(time_grid[:-1], cum_mpc, label="MPC", linewidth=2, linestyle="--")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$\\int_0^t \\ell(\\tau)\\,d\\tau$")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_control_effort_comparison(
    time_grid: NDArray[np.float64],
    u_hist_lqr: NDArray[np.float64],
    u_hist_mpc: NDArray[np.float64],
    title: str = "Control effort comparison  $\\|u(t)\\|_2$",
) -> plt.Figure:
    """Plot the Euclidean norm of the control vector over time for LQR and MPC."""
    norm_lqr = np.linalg.norm(u_hist_lqr, axis=1)
    norm_mpc = np.linalg.norm(u_hist_mpc, axis=1)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(time_grid[:-1], norm_lqr, label="LQR", linewidth=2)
    ax.plot(time_grid[:-1], norm_mpc, label="MPC", linewidth=2, linestyle="--")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$\\|u(t)\\|_2$")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_snapshot_comparison(
    x_grid: NDArray[np.float64],
    T_hist_lqr: NDArray[np.float64],
    T_hist_mpc: NDArray[np.float64],
    time_grid: NDArray[np.float64],
    r_values: NDArray[np.float64],
    snapshot_times: list[float],
    dt: float,
    title: str = "Temperature snapshots: LQR vs MPC",
) -> plt.Figure:
    """Side-by-side temperature profiles at selected times for LQR and MPC."""
    n_snaps = len(snapshot_times)
    fig, axes = plt.subplots(1, n_snaps, figsize=(4 * n_snaps, 3.5), sharey=True)
    if n_snaps == 1:
        axes = [axes]

    for ax, t in zip(axes, snapshot_times):
        idx = min(int(round(t / dt)), len(time_grid) - 1)
        ax.plot(x_grid, T_hist_lqr[idx], label="LQR", linewidth=2)
        ax.plot(x_grid, T_hist_mpc[idx], label="MPC", linewidth=2, linestyle="--")
        ax.plot(x_grid, r_values, "k--", linewidth=1.5, alpha=0.5, label="target")
        ax.set_title(f"$t = {time_grid[idx]:.3f}$")
        ax.set_xlabel("$x$")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("$T(x, t)$")
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def animate_temperature(
    x_grid: NDArray[np.float64],
    T_hist: NDArray[np.float64],
    time_grid: NDArray[np.float64],
    r_values: NDArray[np.float64] | None = None,
    n_frames: int = 200,
    interval: int = 50,
    save_path: str | None = None,
) -> HTML:
    """
    Create an animated GIF / HTML5 video of the temperature evolution.

    Parameters
    ----------
    x_grid    : (M,)  spatial grid
    T_hist    : (n_steps+1, M) temperature history
    time_grid : (n_steps+1,) time values
    r_values  : (M,) target profile (optional, drawn as dashed line)
    n_frames  : number of frames to sample from the trajectory
    interval  : milliseconds between frames
    save_path : if given, save as GIF to this path (requires pillow)

    Returns
    -------
    IPython HTML object for inline display in Jupyter.
    """
    n_total = T_hist.shape[0]
    frame_indices = np.linspace(0, n_total - 1, n_frames, dtype=int)

    # Compute y-axis limits from the data
    T_min = T_hist[frame_indices].min()
    T_max = T_hist[frame_indices].max()
    if r_values is not None:
        T_min = min(T_min, r_values.min())
        T_max = max(T_max, r_values.max())
    margin = 0.1 * max(T_max - T_min, 0.01)

    fig, ax = plt.subplots(figsize=(7, 4))
    (line,) = ax.plot([], [], linewidth=2, color="C0")
    if r_values is not None:
        ax.plot(x_grid, r_values, "k--", linewidth=1.5, alpha=0.5, label="target $r(x)$")
    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.set_ylim(T_min - margin, T_max + margin)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$T(x, t)$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    title_text = ax.set_title("")
    fig.tight_layout()

    def _init():
        line.set_data([], [])
        return (line, title_text)

    def _update(frame):
        idx = frame_indices[frame]
        line.set_data(x_grid, T_hist[idx])
        title_text.set_text(f"$T(x, t)$ at $t = {time_grid[idx]:.4f}$")
        return (line, title_text)

    anim = FuncAnimation(
        fig, _update, init_func=_init, frames=n_frames, interval=interval, blit=True
    )

    if save_path is not None:
        anim.save(save_path, writer="pillow", fps=1000 // interval)

    plt.close(fig)
    if HTML is not None:
        return HTML(anim.to_jshtml())
    return anim
