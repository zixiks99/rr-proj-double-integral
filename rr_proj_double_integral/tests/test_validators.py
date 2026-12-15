"""Unit tests for validation helpers and decorators."""

import numpy as np
import pytest
import sympy as sp

from rr_proj_double_integral.src.exceptions import InputValidationError
from rr_proj_double_integral.src.validators import (
    parse_sympy_expr,
    require_finite_tolerance,
    validate_positive_int,
    validate_symbol_name,
)


@pytest.mark.parametrize("value", [1, 5, np.int64(7)])
def test_validate_positive_int_accepts(value: object) -> None:
    """Python and NumPy integers pass and come back as plain int."""
    result = validate_positive_int(value)
    assert result == value
    assert type(result) is int


@pytest.mark.parametrize("value", [0, -3, 2.0, "5", True, None])
def test_validate_positive_int_rejects(value: object) -> None:
    """Zero, negatives, floats, strings, booleans and None are rejected."""
    with pytest.raises(InputValidationError):
        validate_positive_int(value)


def test_validate_positive_int_minimum() -> None:
    """The ``minimum`` argument raises the lower bound."""
    assert validate_positive_int(2, "n", minimum=2) == 2
    with pytest.raises(InputValidationError, match=">= 2"):
        validate_positive_int(1, "n", minimum=2)


def test_validate_symbol_name() -> None:
    """Only valid identifiers are accepted."""
    assert validate_symbol_name("x1") == "x1"
    for bad in ("1x", "", "a b", 3):
        with pytest.raises(InputValidationError):
            validate_symbol_name(bad)


def test_parse_sympy_expr_matches_symbols_by_name() -> None:
    """A plain Symbol('x') is mapped onto the allowed real Symbol('x')."""
    x_real = sp.Symbol("x", real=True)
    parsed = parse_sympy_expr(sp.Symbol("x") ** 2, {"x": x_real}, "f")
    assert parsed.free_symbols == {x_real}


def test_parse_sympy_expr_inputs() -> None:
    """Strings, numbers and SymPy objects are accepted; junk is rejected."""
    x = sp.Symbol("x", real=True)
    assert parse_sympy_expr("x + 1", {"x": x}) == x + 1
    assert parse_sympy_expr(3, {"x": x}) == 3
    assert parse_sympy_expr(np.float64(0.5), {"x": x}) == sp.Float(0.5)
    for bad in ("", "   ", "x +", "x > 1", None, [1], True):
        with pytest.raises(InputValidationError):
            parse_sympy_expr(bad, {"x": x})


def test_parse_sympy_expr_unknown_symbol_and_infinity() -> None:
    """Unknown symbols and non-finite constants are rejected."""
    x = sp.Symbol("x", real=True)
    with pytest.raises(InputValidationError, match="Unknown symbols"):
        parse_sympy_expr("x + z", {"x": x})
    for bad in ("oo", "zoo", "nan", float("inf"), float("nan")):
        with pytest.raises(InputValidationError):
            parse_sympy_expr(bad, {"x": x})


@require_finite_tolerance
def _solver(value: int, tol: float = 1e-6) -> float:
    return value * tol


def test_tolerance_decorator_checks_keyword_and_positional() -> None:
    """Regression: a positional ``tol`` used to bypass validation."""
    assert _solver(1) == pytest.approx(1e-6)
    assert _solver(1, 1e-3) == pytest.approx(1e-3)
    assert _solver(1, tol=2) == 2
    for bad in (-1, 0, float("inf"), float("nan"), None, "1e-3", True):
        with pytest.raises(InputValidationError):
            _solver(1, bad)
        with pytest.raises(InputValidationError):
            _solver(1, tol=bad)


def test_tolerance_decorator_keeps_metadata_and_call_errors() -> None:
    """The wrapper preserves the name and still reports wrong calls as TypeError."""
    assert _solver.__name__ == "_solver"
    with pytest.raises(TypeError):
        _solver()  # type: ignore[call-arg]
