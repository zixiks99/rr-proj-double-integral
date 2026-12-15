"""Input validation helpers and decorators for symbolic and numerical routines."""

import inspect
import math
import numbers
from collections.abc import Callable
from functools import wraps
from typing import Any

import sympy as sp

from rr_proj_double_integral.src.exceptions import InputValidationError


def validate_positive_int(value: Any, name: str = "samples", minimum: int = 1) -> int:
    """Validate that value is an integer >= minimum (excluding booleans) and return it as ``int``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        if minimum == 1:
            raise InputValidationError(f"'{name}' must be a positive integer, got {value!r}.")
        raise InputValidationError(f"'{name}' must be an integer >= {minimum}, got {value!r}.")
    return int(value)


def validate_symbol_name(name: Any) -> str:
    """Validate that a variable name is a non-empty valid identifier."""
    if not isinstance(name, str) or not name.isidentifier():
        raise InputValidationError(f"Invalid symbol name: {name!r}.")
    return name


def parse_sympy_expr(expr: Any, symbols_map: dict[str, sp.Symbol], label: str = "expression") -> sp.Expr:
    """Convert an expression, number or string into a SymPy expression using allowed symbols.

    Symbols are matched **by name**: a plain ``sympy.Symbol("x")`` (or ``sympy.symbols("x")``)
    is accepted and replaced by the allowed symbol called ``x`` even if their assumptions
    differ (the package uses ``real=True`` symbols by default).

    Note:
        Strings are parsed with ``sympy.sympify``, which relies on ``eval``. Do not pass
        untrusted text to this function.
    """
    if isinstance(expr, bool):
        raise InputValidationError(f"Unsupported type for {label}: bool.")
    if isinstance(expr, sp.Basic):
        parsed = expr
    elif isinstance(expr, numbers.Real):
        parsed = sp.sympify(expr)
    elif isinstance(expr, str):
        stripped = expr.strip()
        if not stripped:
            raise InputValidationError(f"Empty {label} is not allowed.")
        try:
            parsed = sp.sympify(stripped, locals=symbols_map)
        except Exception as exc:
            raise InputValidationError(f"Failed to parse {label} {expr!r}: {exc}") from exc
    else:
        raise InputValidationError(f"Unsupported type for {label}: {type(expr).__name__}.")

    if not isinstance(parsed, sp.Expr):
        raise InputValidationError(f"{label} must be a scalar expression, got {type(parsed).__name__}.")

    by_name = {symbol.name: symbol for symbol in symbols_map.values()}
    replacements = {
        symbol: by_name[symbol.name]
        for symbol in parsed.free_symbols
        if symbol.name in by_name and symbol != by_name[symbol.name]
    }
    if replacements:
        parsed = parsed.xreplace(replacements)

    allowed = set(symbols_map.values())
    unknown = parsed.free_symbols - allowed
    if unknown:
        names = ", ".join(sorted(str(s) for s in unknown))
        raise InputValidationError(f"Unknown symbols in {label}: {names}.")

    if parsed.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise InputValidationError(f"{label} contains non-finite symbolic constants.")

    return parsed


def require_finite_tolerance(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator ensuring the ``tol`` argument (positional or keyword) is a positive finite number."""
    signature = inspect.signature(func)

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        if "tol" in bound.arguments:
            tol = bound.arguments["tol"]
            if (
                isinstance(tol, bool)
                or not isinstance(tol, numbers.Real)
                or not math.isfinite(tol)
                or tol <= 0
            ):
                raise InputValidationError(f"'tol' must be a positive finite number, got {tol!r}.")
        return func(*args, **kwargs)

    return wrapper
