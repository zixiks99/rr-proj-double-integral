"""Unit tests for symbolic double integration."""

import pytest
import sympy as sp

from rr_proj_double_integral.src.analytical import AnalyticalResult, integrate_analytical
from rr_proj_double_integral.src.domain import IntegrationDomain
from rr_proj_double_integral.src.exceptions import IntegrationConvergenceError


def test_analytical_type_i_variable_bounds() -> None:
    """Test double integral of x*y over 0 <= x <= 1, 0 <= y <= x."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max="x")
    result = integrate_analytical("x * y", domain)
    assert sp.simplify(result.exact_value - sp.Rational(1, 8)) == 0
    assert result.numeric_value == pytest.approx(0.125)


def test_analytical_type_ii_variable_bounds() -> None:
    """Test double integral of 1 over 0 <= y <= 2, y <= x <= 2."""
    domain = IntegrationDomain.from_type_ii(y_min=0, y_max=2, x_min="y", x_max=2)
    result = integrate_analytical("1", domain)
    assert sp.simplify(result.exact_value - 2) == 0
    assert result.numeric_value == pytest.approx(2.0)


def test_analytical_constant_lower_bound_and_intermediate_results() -> None:
    """The result also carries the antiderivative and the inner integral."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=2, y_min=0, y_max="x**2")
    result = integrate_analytical("x*y + 1", domain)
    x, y = domain.x_symbol, domain.y_symbol

    assert isinstance(result, AnalyticalResult)
    assert result.exact_value == 8
    assert result.numeric_value == pytest.approx(8.0)
    assert sp.simplify(result.inner_antiderivative - (x * y**2 / 2 + y)) == 0
    assert sp.simplify(result.inner_integral - (x**5 / 2 + x**2)) == 0


def test_analytical_transcendental_integrand() -> None:
    """Integral of sin(x)*cos(y) over [0, pi] x [0, pi/2] equals 2."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max="pi", y_min=0, y_max="pi/2")
    result = integrate_analytical("sin(x)*cos(y)", domain)
    assert result.exact_value == 2
    assert result.numeric_value == pytest.approx(2.0)


def test_analytical_custom_symbols() -> None:
    """Regression: custom x_symbol / y_symbol are honoured."""
    t, s = sp.Symbol("t", real=True), sp.Symbol("s", real=True)
    domain = IntegrationDomain.from_type_i(0, 1, 0, "t**2", x_symbol=t, y_symbol=s)
    result = integrate_analytical("t*s", domain)
    assert result.exact_value == sp.Rational(1, 12)


def test_analytical_divergent_integral_is_reported() -> None:
    """The integral of 1/x over the unit square diverges."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max=1)
    with pytest.raises(IntegrationConvergenceError):
        integrate_analytical("1/x", domain)
