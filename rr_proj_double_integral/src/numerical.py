"""Numerical double integration methods, uniform grids, and Monte Carlo estimators."""

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy import integrate
import sympy as sp

from rr_proj_double_integral.src._numeric import to_float_function
from rr_proj_double_integral.src.domain import IntegrationDomain
from rr_proj_double_integral.src.exceptions import IntegrationConvergenceError
from rr_proj_double_integral.src.validators import (
    parse_sympy_expr,
    require_finite_tolerance,
    validate_positive_int,
)

# Upper bound on the number of grid nodes evaluated at once (keeps memory use small).
_GRID_CHUNK_ELEMENTS = 1_000_000


@dataclass(frozen=True)
class NumericalResult:
    """Result container for numerical double integral approximations."""

    method: str
    value: float
    error_estimate: float | None
    elapsed_seconds: float
    details: dict[str, Any]


def _ensure_finite(value: float, method: str) -> float:
    """Raise IntegrationConvergenceError if a numerical result is nan or infinite."""
    if not np.isfinite(value):
        raise IntegrationConvergenceError(
            f"{method} produced a non-finite result ({value}); "
            "the integrand may be undefined or singular somewhere in D."
        )
    return value


@require_finite_tolerance
def integrate_scipy_dblquad(
    integrand: Any,
    domain: IntegrationDomain,
    tol: float = 1e-8,
) -> NumericalResult:
    """Evaluate double integral using SciPy adaptive quadrature (dblquad)."""
    f_expr = parse_sympy_expr(integrand, domain.symbol_map, "integrand")
    f_num = sp.lambdify((domain.x_symbol, domain.y_symbol), f_expr, "numpy")
    lower_fn = sp.lambdify(domain.outer_var, domain.inner_min, "numpy")
    upper_fn = sp.lambdify(domain.outer_var, domain.inner_max, "numpy")
    outer_low, outer_high = domain.outer_limits

    def integrand_xy(inner_val: float, outer_val: float) -> float:
        x_val, y_val = domain.to_xy(outer_val, inner_val)
        return float(f_num(x_val, y_val))

    start = time.perf_counter()
    try:
        with np.errstate(all="ignore"):
            val, err = integrate.dblquad(
                integrand_xy,
                outer_low,
                outer_high,
                lambda u: float(lower_fn(u)),
                lambda u: float(upper_fn(u)),
                epsabs=tol,
                epsrel=tol,
            )
    except Exception as exc:
        raise IntegrationConvergenceError(f"SciPy dblquad failed: {exc}") from exc

    elapsed = time.perf_counter() - start
    return NumericalResult(
        method="scipy_dblquad",
        value=_ensure_finite(float(val), "SciPy dblquad"),
        error_estimate=float(err),
        elapsed_seconds=elapsed,
        details={"tol": tol},
    )


def integrate_numerical_grid(
    integrand: Any,
    domain: IntegrationDomain,
    n_outer: int = 200,
    n_inner: int = 200,
) -> NumericalResult:
    """Approximate double integral on a structured grid using the midpoint rule."""
    n_outer = validate_positive_int(n_outer, "n_outer")
    n_inner = validate_positive_int(n_inner, "n_inner")

    f_expr = parse_sympy_expr(integrand, domain.symbol_map, "integrand")
    f_num = to_float_function(f_expr, (domain.x_symbol, domain.y_symbol))

    start = time.perf_counter()
    outer_low, outer_high = domain.outer_limits
    h_outer = (outer_high - outer_low) / n_outer
    u_centers = outer_low + (np.arange(n_outer) + 0.5) * h_outer

    inner_low, inner_high = domain.inner_limits(u_centers)
    h_inner = (inner_high - inner_low) / n_inner
    offsets = np.arange(n_inner) + 0.5

    rows_per_chunk = max(1, _GRID_CHUNK_ELEMENTS // n_inner)
    total = 0.0
    for first in range(0, n_outer, rows_per_chunk):
        rows = slice(first, first + rows_per_chunk)
        v_centers = inner_low[rows, None] + offsets[None, :] * h_inner[rows, None]
        x_val, y_val = domain.to_xy(u_centers[rows, None], v_centers)
        vals = f_num(x_val, y_val)
        total += float(np.sum(vals * h_inner[rows, None]))
    total *= h_outer

    elapsed = time.perf_counter() - start
    return NumericalResult(
        method="midpoint_grid",
        value=_ensure_finite(total, "Midpoint grid"),
        error_estimate=None,
        elapsed_seconds=elapsed,
        details={"n_outer": n_outer, "n_inner": n_inner},
    )


def integrate_monte_carlo(
    integrand: Any,
    domain: IntegrationDomain,
    samples: int = 50_000,
    seed: int | None = 42,
) -> NumericalResult:
    """Estimate double integral via hit-or-reject Monte Carlo sampling over bounding box."""
    samples = validate_positive_int(samples, "samples")

    f_expr = parse_sympy_expr(integrand, domain.symbol_map, "integrand")
    f_num = to_float_function(f_expr, (domain.x_symbol, domain.y_symbol))

    start = time.perf_counter()
    x_min, x_max, y_min, y_max = domain.bounding_box()
    box_area = (x_max - x_min) * (y_max - y_min)

    rng = np.random.default_rng(seed)
    xs = rng.uniform(x_min, x_max, size=samples)
    ys = rng.uniform(y_min, y_max, size=samples)

    outer_vals, inner_vals = domain.to_outer_inner(xs, ys)
    lower, upper = domain.inner_limits(outer_vals)
    mask = (inner_vals >= lower) & (inner_vals <= upper)

    contributions = np.zeros(samples, dtype=float)
    if np.any(mask):
        contributions[mask] = f_num(xs[mask], ys[mask]) * box_area

    estimate = _ensure_finite(float(np.mean(contributions)), "Monte Carlo")
    std_err = float(np.std(contributions, ddof=1) / np.sqrt(samples)) if samples > 1 else 0.0
    elapsed = time.perf_counter() - start

    return NumericalResult(
        method="monte_carlo",
        value=estimate,
        error_estimate=std_err,
        elapsed_seconds=elapsed,
        details={"samples": samples, "accepted_points": int(np.sum(mask)), "box_area": box_area},
    )
