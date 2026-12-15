"""Unit tests for the comparison table."""

import numpy as np
import pandas as pd

from rr_proj_double_integral.src.analytical import integrate_analytical
from rr_proj_double_integral.src.analytics import build_comparison_table
from rr_proj_double_integral.src.domain import IntegrationDomain
from rr_proj_double_integral.src.numerical import (
    NumericalResult,
    integrate_monte_carlo,
    integrate_numerical_grid,
    integrate_scipy_dblquad,
)

COLUMNS = ["method", "exact_value", "approx_value", "abs_error", "rel_error", "reported_error", "elapsed_sec"]


def _fake(value: float) -> NumericalResult:
    return NumericalResult(method="fake", value=value, error_estimate=None, elapsed_seconds=0.0, details={})


def test_comparison_table_structure_and_values() -> None:
    """One row per method; errors are computed against the exact value."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=2, y_min=0, y_max="x**2")
    exact = integrate_analytical("x*y + 1", domain)
    results = [
        integrate_scipy_dblquad("x*y + 1", domain),
        integrate_numerical_grid("x*y + 1", domain),
        integrate_monte_carlo("x*y + 1", domain, samples=20_000),
    ]
    table = build_comparison_table(exact, results)

    assert list(table.columns) == COLUMNS
    assert list(table["method"]) == ["scipy_dblquad", "midpoint_grid", "monte_carlo"]
    assert (table["exact_value"] == 8.0).all()
    assert np.allclose(table["abs_error"], (table["approx_value"] - 8.0).abs())
    assert np.allclose(table["rel_error"], table["abs_error"] / 8.0)
    assert table.loc[0, "abs_error"] < 1e-8
    assert pd.isna(table.loc[1, "reported_error"])  # the grid method has no error estimate


def test_comparison_table_empty() -> None:
    """No numerical results give an empty table with all columns."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max=1)
    table = build_comparison_table(integrate_analytical("x", domain), [])
    assert table.empty
    assert list(table.columns) == COLUMNS


def test_relative_error_when_exact_value_is_zero() -> None:
    """With an exact value of 0 the relative error is 0 for a perfect hit and inf otherwise."""
    domain = IntegrationDomain.from_type_i(x_min=-1, x_max=1, y_min=0, y_max=1)
    exact = integrate_analytical("x", domain)
    assert exact.numeric_value == 0.0

    table = build_comparison_table(exact, [_fake(0.0), _fake(0.5)])
    assert table.loc[0, "rel_error"] == 0.0
    assert np.isinf(table.loc[1, "rel_error"])
