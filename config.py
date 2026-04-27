"""
Default configuration for the heat-equation LQR experiment.

All parameters are collected in a single dictionary for easy modification.
"""

import numpy as np

DEFAULT_CONFIG = {
    # ---- spatial / modal discretisation ----
    "N_modes": 20,
    "x_grid_size": 1000,

    # ---- time integration ----
    "dt": 2e-4,  # must satisfy dt < 2 / max|eig(A_cl)| for forward Euler stability
    "Tfinal": 20.0,

    # ---- control sources ----
    
    
    "control_specs": [
        {"type": "gaussian", "center": 0.1, "sigma": 0.07},
        {"type": "gaussian", "center": 0.2, "sigma": 0.07},
        {"type": "gaussian", "center": 0.3, "sigma": 0.07},
        {"type": "gaussian", "center": 0.4, "sigma": 0.07},
        {"type": "gaussian", "center": 0.5, "sigma": 0.07},
        {"type": "gaussian", "center": 0.6, "sigma": 0.07},
        {"type": "gaussian", "center": 0.7, "sigma": 0.07},
        {"type": "gaussian", "center": 0.8, "sigma": 0.07},
        {"type": "gaussian", "center": 0.9, "sigma": 0.07},
    ],

    # ---- cost weights ----
    "Q_scalar": 1e-2,       # Q = Q_scalar * I_m
    "beta": 1.0,            # discount rate for stage cost: exp(-beta * t)
    "psi": None,             # spatial weight psi(x); None → identity W

    # ---- initial condition ----
    "T0_type": "zero",       # "zero" or "callable"
    "T0_callable": None,

    # ---- target profile ----
    "target_type": "gaussian_bump",
    "target_params": {
        "baseline": 0,
        "amplitude": 1,
        "center": 0.7,
        "sigma": 0.08,
    },
}


DEFAULT_MPC_CONFIG = {
    # ---- prediction horizon ----
    "N_horizon": 20,          # number of MPC steps per QP solve

    # ---- sampling ----
    "dt_mpc": 5e-3,           # MPC sampling period (larger than LQR dt)
    "T_compare": 2.0,         # shared time window for LQR vs MPC comparison

    # ---- control constraints ----
    # Symmetric bound per actuator component (applied as u in [-u_bound, u_bound]).
    # Set to None to disable constraints (unconstrained MPC = discrete LQR with DARE).
    # The unconstrained LQR uses ||u|| ≈ 300 at t=0; u_bound=20 shows constraint effects.
    "u_bound": 20.0,
}


def make_target_callable(cfg: dict):
    """Return a callable r(x) from the configuration."""
    if cfg["target_type"] == "gaussian_bump":
        p = cfg["target_params"]
        baseline = p["baseline"]
        amplitude = p["amplitude"]
        center = p["center"]
        sigma = p["sigma"]
        return lambda x: baseline + amplitude * np.exp(
            -((x - center) ** 2) / (2.0 * sigma**2)
        )
    raise ValueError(f"Unknown target type: {cfg['target_type']}")


def make_T0_callable(cfg: dict):
    """Return a callable T0(x) from the configuration."""
    if cfg["T0_type"] == "zero":
        return lambda x: np.zeros_like(x)
    if cfg["T0_type"] == "callable" and cfg["T0_callable"] is not None:
        return cfg["T0_callable"]
    raise ValueError(f"Unknown T0 type: {cfg['T0_type']}")
