"""Unit tests for numerical double integration methods."""

import numpy as np
import pytest
import sympy as sp

from rr_proj_double_integral.src.analytical import integrate_analytical
from rr_proj_double_integral.src.domain import IntegrationDomain
from rr_proj_double_integral.src.exceptions import InputValidationError, IntegrationConvergenceError
from rr_proj_double_integral.src.numerical import (
    NumericalResult,
    integrate_monte_carlo,
    integrate_numerical_grid,
    integrate_scipy_dblquad,
)


def test_numerical_quadrature_and_grid() -> None:
    """Verify SciPy quadrature and midpoint grid agree with exact integral."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=2, y_min=0, y_max=3)
    # Integral of 2*x + y over [0, 2] x [0, 3] = [4 * 3] + [2 * 4.5] = 12 + 9 = 21
    quad_res = integrate_scipy_dblquad("2*x + y", domain, tol=1e-9)
    grid_res = integrate_numerical_grid("2*x + y", domain, n_outer=150, n_inner=150)

    assert quad_res.value == pytest.approx(21.0, rel=1e-7)
    assert grid_res.value == pytest.approx(21.0, rel=1e-3)


def test_numerical_monte_carlo() -> None:
    """Verify Monte Carlo approximation over a triangular Type I domain."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max="x")
    # Integral of 1 over triangle 0<=x<=1, 0<=y<=x is area = 0.5
    mc_res = integrate_monte_carlo("1", domain, samples=80_000, seed=123)
    assert mc_res.value == pytest.approx(0.5, abs=0.02)


def test_grid_with_constant_lower_bound_regression() -> None:
    """Regression: a constant limit (y_min = 0) made the grid method crash with IndexError."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=2, y_min="0", y_max="x**2")
    result = integrate_numerical_grid("x*y + 1", domain, n_outer=250, n_inner=250)
    assert result.value == pytest.approx(8.0, rel=1e-3)


@pytest.mark.parametrize(
    ("integrand", "exact"),
    [("1", 2.0), ("x", 2.0), ("y", 3.0)],
)
def test_grid_integrand_independent_of_a_variable_regression(integrand: str, exact: float) -> None:
    """Regression: f = 1 or f = x used to give a result divided by n_inner, with no error.

    Domain: 0 <= x <= 2, x <= y <= x + 1 (area 2); the exact values are known by hand.
    """
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=2, y_min="x", y_max="x + 1")
    assert integrate_analytical(integrand, domain).numeric_value == pytest.approx(exact)
    result = integrate_numerical_grid(integrand, domain, n_outer=100, n_inner=100)
    assert result.value == pytest.approx(exact, rel=1e-6)


def test_grid_vectorized_chunks_match_single_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Processing the grid in many small chunks gives the same value as one block."""
    from rr_proj_double_integral.src import numerical

    domain = IntegrationDomain.from_type_i(x_min=0, x_max=2, y_min="x", y_max="x + 1")
    whole = integrate_numerical_grid("x*y + 1", domain, n_outer=64, n_inner=64).value
    monkeypatch.setattr(numerical, "_GRID_CHUNK_ELEMENTS", 64 * 3)
    chunked = integrate_numerical_grid("x*y + 1", domain, n_outer=64, n_inner=64).value
    assert chunked == pytest.approx(whole, rel=1e-12)


def test_all_methods_type_ii_against_exact() -> None:
    """Every method agrees with the exact value on a Type II triangle (exact value 2)."""
    domain = IntegrationDomain.from_type_ii(y_min=0, y_max=2, x_min="y", x_max=2)
    exact = integrate_analytical("x*y", domain).numeric_value
    assert exact == pytest.approx(2.0)

    quad = integrate_scipy_dblquad("x*y", domain, tol=1e-10)
    grid = integrate_numerical_grid("x*y", domain, n_outer=200, n_inner=200)
    mc = integrate_monte_carlo("x*y", domain, samples=200_000, seed=7)

    assert quad.value == pytest.approx(exact, rel=1e-8)
    assert grid.value == pytest.approx(exact, rel=1e-3)
    assert mc.error_estimate is not None and mc.error_estimate > 0
    assert abs(mc.value - exact) < 5 * mc.error_estimate


def test_result_containers_and_details() -> None:
    """Each method reports its name, timing and parameters."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max="x")
    quad = integrate_scipy_dblquad("x", domain)
    grid = integrate_numerical_grid("x", domain, n_outer=10, n_inner=20)
    mc = integrate_monte_carlo("x", domain, samples=1000)

    assert [r.method for r in (quad, grid, mc)] == ["scipy_dblquad", "midpoint_grid", "monte_carlo"]
    assert all(isinstance(r, NumericalResult) and r.elapsed_seconds >= 0 for r in (quad, grid, mc))
    assert quad.details == {"tol": 1e-8}
    assert grid.details == {"n_outer": 10, "n_inner": 20} and grid.error_estimate is None
    assert mc.details["samples"] == 1000 and 0 < mc.details["accepted_points"] < 1000


def test_monte_carlo_is_reproducible_with_seed() -> None:
    """The same seed gives the same estimate."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max="x")
    first = integrate_monte_carlo("x + y", domain, samples=5000, seed=1).value
    second = integrate_monte_carlo("x + y", domain, samples=5000, seed=1).value
    assert first == second


def test_custom_symbols_regression() -> None:
    """Regression: numerical methods hard-coded Symbol('x'), so custom symbols failed."""
    t, s = sp.Symbol("t", real=True), sp.Symbol("s", real=True)
    domain = IntegrationDomain.from_type_i(0, 1, 0, "t**2", x_symbol=t, y_symbol=s)
    exact = 1 / 12
    assert integrate_scipy_dblquad("t*s", domain).value == pytest.approx(exact)
    assert integrate_numerical_grid("t*s", domain, 200, 200).value == pytest.approx(exact, rel=1e-3)
    assert integrate_monte_carlo("t*s", domain, 200_000).value == pytest.approx(exact, abs=5e-3)


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
def test_non_finite_results_raise() -> None:
    """Regression: sqrt(y) on y in [-1, 1] silently gave nan; now it is an error."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=-1, y_max=1)
    with pytest.raises(IntegrationConvergenceError):
        integrate_monte_carlo("sqrt(y)", domain)
    with pytest.raises(IntegrationConvergenceError):
        integrate_numerical_grid("sqrt(y)", domain)
    with pytest.raises(IntegrationConvergenceError):
        integrate_scipy_dblquad("sqrt(y)", domain)


@pytest.mark.parametrize("bad", [-1, 0, float("nan"), float("inf"), None])
def test_dblquad_rejects_bad_tolerance_in_any_position(bad: object) -> None:
    """Regression: a positional tol used to skip validation."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max=1)
    with pytest.raises(InputValidationError):
        integrate_scipy_dblquad("x", domain, bad)  # type: ignore[arg-type]
    with pytest.raises(InputValidationError):
        integrate_scipy_dblquad("x", domain, tol=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0, -5, 2.5, True, "10", None])
def test_grid_and_monte_carlo_validate_counts(bad: object) -> None:
    """Counts must be positive integers."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max=1)
    with pytest.raises(InputValidationError):
        integrate_numerical_grid("x", domain, n_outer=bad)  # type: ignore[arg-type]
    with pytest.raises(InputValidationError):
        integrate_numerical_grid("x", domain, n_inner=bad)  # type: ignore[arg-type]
    with pytest.raises(InputValidationError):
        integrate_monte_carlo("x", domain, samples=bad)  # type: ignore[arg-type]


def test_numpy_integer_counts_are_accepted() -> None:
    """NumPy integers are valid counts."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max=1)
    result = integrate_numerical_grid("x", domain, n_outer=np.int64(50), n_inner=np.int32(50))
    assert result.value == pytest.approx(0.5)


def test_unknown_symbol_in_integrand() -> None:
    """The integrand may only contain the domain's x and y symbols."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max=1)
    with pytest.raises(InputValidationError, match="Unknown symbols"):
        integrate_numerical_grid("x + z", domain)
