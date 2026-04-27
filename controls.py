"""
Control source shapes for the distributed control u(x, t) = sum_i phi_i(x) u_i(t).

Supported shape types:
    - gaussian : exp(-((x - center)^2) / (2 sigma^2)), normalised to unit L^2 norm
    - tent     : piecewise linear hat centered at `center` with given `width`
    - box      : indicator-like bump on [center - width/2, center + width/2]
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray


def gaussian_source(
    x: NDArray[np.float64], center: float, sigma: float
) -> NDArray[np.float64]:
    """Unnormalised Gaussian bump centred at `center` with width `sigma`."""
    return np.exp(-((x - center) ** 2) / (2.0 * sigma**2))


def tent_source(
    x: NDArray[np.float64], center: float, width: float
) -> NDArray[np.float64]:
    """Piecewise-linear tent (hat) function centred at `center`, zero outside ± width/2."""
    half = width / 2.0
    vals = np.zeros_like(x)
    mask = np.abs(x - center) < half
    vals[mask] = 1.0 - np.abs(x[mask] - center) / half
    return vals


def box_source(
    x: NDArray[np.float64], center: float, width: float
) -> NDArray[np.float64]:
    """Box (indicator) function on [center - width/2, center + width/2]."""
    half = width / 2.0
    return np.where(np.abs(x - center) <= half, 1.0, 0.0)


# ---- registry for easy dispatch ------------------------------------------------

_SHAPE_BUILDERS = {
    "gaussian": lambda x, spec: gaussian_source(x, spec["center"], spec["sigma"]),
    "tent": lambda x, spec: tent_source(x, spec["center"], spec["width"]),
    "box": lambda x, spec: box_source(x, spec["center"], spec["width"]),
}


def build_control_family(
    x_grid: NDArray[np.float64],
    control_specs: list[dict[str, Any]],
) -> NDArray[np.float64]:
    """
    Assemble the control-shape matrix Phi of shape (M, m).

    Parameters
    ----------
    x_grid : array of shape (M,)
    control_specs : list of dicts, each with at least a ``"type"`` key
        and the parameters for that shape (e.g. ``center``, ``sigma``).

    Returns
    -------
    Phi : array of shape (M, m)
        Phi[:, i] = phi_i(x_grid)
    """
    m = len(control_specs)
    M = len(x_grid)
    Phi = np.empty((M, m))
    for i, spec in enumerate(control_specs):
        builder = _SHAPE_BUILDERS[spec["type"]]
        Phi[:, i] = builder(x_grid, spec)
    return Phi
