"""Unit tests for IntegrationDomain creation, validation, and point checks."""

import numpy as np
import pytest
import sympy as sp

from rr_proj_double_integral.src.domain import DomainType, IntegrationDomain
from rr_proj_double_integral.src.exceptions import DomainDefinitionError, InputValidationError


def test_domain_contains_and_bbox() -> None:
    """Check containment and bounding box for a Type I parabolic domain."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=2, y_min=0, y_max="x**2")
    assert domain.domain_type == DomainType.TYPE_I
    assert domain.contains_point(1.0, 0.5) is True
    assert domain.contains_point(1.0, 2.0) is False

    x_min, x_max, y_min, y_max = domain.bounding_box(samples=100)
    assert (x_min, x_max) == pytest.approx((0.0, 2.0))
    assert y_min == pytest.approx(0.0)
    assert y_max == pytest.approx(4.0)


def test_domain_invalid_outer_bounds() -> None:
    """Ensure reversed or equal outer limits raise DomainDefinitionError."""
    with pytest.raises(DomainDefinitionError):
        IntegrationDomain.from_type_i(x_min=3, x_max=1, y_min=0, y_max=2)
    with pytest.raises(DomainDefinitionError):
        IntegrationDomain.from_type_i(x_min=1, x_max=1, y_min=0, y_max=2)


def test_outer_bounds_must_not_depend_on_variables() -> None:
    """Outer limits must be constants."""
    with pytest.raises(DomainDefinitionError):
        IntegrationDomain.from_type_i(x_min="x", x_max=1, y_min=0, y_max=1)


def test_inner_bounds_must_not_contain_inner_variable() -> None:
    """A Type I y-limit may depend on x only, never on y."""
    with pytest.raises(InputValidationError):
        IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max="y + 1")


def test_reversed_inner_bounds_are_rejected() -> None:
    """y_min(x) > y_max(x) is an ill-defined region and must be reported."""
    with pytest.raises(DomainDefinitionError, match="exceeds"):
        IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min="x", y_max=0)


def test_touching_inner_bounds_are_allowed() -> None:
    """The limits may coincide at an endpoint (a triangle)."""
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max="x")
    assert domain.contains_point(0.5, 0.25) is True


def test_non_finite_inner_bounds_are_rejected() -> None:
    """A limit that blows up on the outer interval (1/x at x = 0) is rejected."""
    with pytest.raises(DomainDefinitionError, match="finite"):
        IntegrationDomain.from_type_i(x_min=0, x_max=1, y_min=0, y_max="1/x")


def test_same_symbol_for_x_and_y_is_rejected() -> None:
    """The two coordinates need distinct symbols."""
    t = sp.Symbol("t", real=True)
    with pytest.raises(DomainDefinitionError):
        IntegrationDomain.from_type_i(0, 1, 0, 1, x_symbol=t, y_symbol=t)


def test_type_ii_domain_contains_and_bbox() -> None:
    """Type II: 0 <= y <= 2, y <= x <= 2 (a triangle)."""
    domain = IntegrationDomain.from_type_ii(y_min=0, y_max=2, x_min="y", x_max=2)
    assert domain.domain_type == DomainType.TYPE_II
    assert domain.contains_point(1.5, 1.0) is True
    assert domain.contains_point(0.5, 1.0) is False
    assert domain.bounding_box() == pytest.approx((0.0, 2.0, 0.0, 2.0))


def test_plain_sympy_symbols_are_accepted() -> None:
    """Regression: sympy.symbols('x') (without real=True) used to raise 'Unknown symbols'."""
    x = sp.symbols("x")
    domain = IntegrationDomain.from_type_i(0, 1, 0, x)
    assert domain.contains_point(0.5, 0.25) is True
    assert domain.inner_max.free_symbols == {domain.outer_var}


def test_custom_symbols_are_used_everywhere() -> None:
    """Regression: the x_symbol / y_symbol arguments used to be ignored by other modules."""
    t = sp.Symbol("t", real=True)
    s = sp.Symbol("s", real=True)
    domain = IntegrationDomain.from_type_i(0, 1, 0, "t**2", x_symbol=t, y_symbol=s)
    assert domain.x_symbol == t and domain.y_symbol == s
    assert domain.symbol_map == {"t": t, "s": s}
    assert domain.contains_point(0.5, 0.2) is True
    assert domain.contains_point(0.5, 0.3) is False


def test_inner_limits_broadcast_constant_bounds() -> None:
    """Regression: constant limits must still give arrays of the input shape."""
    domain = IntegrationDomain.from_type_i(0, 2, 0, 3)
    lower, upper = domain.inner_limits(np.linspace(0, 2, 5))
    assert lower.shape == upper.shape == (5,)
    assert np.all(lower == 0.0) and np.all(upper == 3.0)


def test_bounding_box_finds_extremum_between_grid_points() -> None:
    """The box must reach the true maximum of sin(x) at pi/2, not just the best grid value."""
    domain = IntegrationDomain.from_type_i(0, 3, 0, "sin(x)")
    _, _, y_min, y_max = domain.bounding_box(samples=20)
    assert y_min == pytest.approx(0.0)
    assert y_max >= 1.0 - 1e-12
    assert y_max == pytest.approx(1.0, abs=1e-9)


def test_to_xy_roundtrip() -> None:
    """to_xy and to_outer_inner are inverse operations for both domain types."""
    type_i = IntegrationDomain.from_type_i(0, 1, 0, 1)
    type_ii = IntegrationDomain.from_type_ii(0, 1, 0, 1)
    assert type_i.to_xy(1.0, 2.0) == (1.0, 2.0)
    assert type_ii.to_xy(1.0, 2.0) == (2.0, 1.0)
    for domain in (type_i, type_ii):
        assert domain.to_outer_inner(*domain.to_xy(3.0, 4.0)) == (3.0, 4.0)
