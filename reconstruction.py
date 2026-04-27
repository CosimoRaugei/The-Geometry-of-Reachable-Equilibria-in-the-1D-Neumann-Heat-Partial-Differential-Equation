"""
Reconstruct the physical temperature field from modal coefficients.

    T(x, t) = sum_{k=0}^{N-1} a_k(t) e_k(x)  =  E @ a
"""

import numpy as np
from numpy.typing import NDArray


def reconstruct_temperature(
    a_vec: NDArray[np.float64],
    E: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Reconstruct T(x) from a single modal coefficient vector.

    Parameters
    ----------
    a_vec : (N,)
    E     : (M, N) basis matrix

    Returns
    -------
    T : (M,) temperature on the spatial grid
    """
    return E @ a_vec


def reconstruct_trajectory(
    a_hist: NDArray[np.float64],
    E: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Reconstruct the full spatio-temporal temperature field.

    Parameters
    ----------
    a_hist : (n_steps+1, N)
    E      : (M, N) basis matrix

    Returns
    -------
    T_hist : (n_steps+1, M) — T_hist[n, :] = T(x, t_n)
    """
    # T_hist = a_hist @ E^T  → shape (n_steps+1, M)
    return a_hist @ E.T
