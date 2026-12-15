"""Symbolic (exact) evaluation of double integrals with SymPy."""

from dataclasses import dataclass
from typing import Any

import sympy as sp

from rr_proj_double_integral.src.domain import IntegrationDomain
from rr_proj_double_integral.src.exceptions import DoubleIntegralError, IntegrationConvergenceError
from rr_proj_double_integral.src.validators import parse_sympy_expr


@dataclass(frozen=True)
class AnalyticalResult:
    """Result container for the symbolic evaluation of a double integral.

    Attributes:
        integrand: parsed integrand f(x, y).
        domain: integration domain D.
        inner_antiderivative: antiderivative of f with respect to the inner variable.
        inner_integral: the inner definite integral, a function of the outer variable.
        exact_value: exact value of the double integral (SymPy expression).
        numeric_value: ``exact_value`` as a Python float.
    """

    integrand: sp.Expr
    domain: IntegrationDomain
    inner_antiderivative: sp.Expr
    inner_integral: sp.Expr
    exact_value: sp.Expr
    numeric_value: float


def integrate_analytical(integrand: Any, domain: IntegrationDomain) -> AnalyticalResult:
    """Evaluate the double integral of ``integrand`` over ``domain`` symbolically.

    Raises:
        IntegrationConvergenceError: if SymPy fails, returns no closed form, or the
            integral diverges / is not real.
    """
    f_expr = parse_sympy_expr(integrand, domain.symbol_map, "integrand")
    inner_var, outer_var = domain.inner_var, domain.outer_var

    try:
        antiderivative = sp.integrate(f_expr, inner_var)
        inner_integral = sp.simplify(sp.integrate(f_expr, (inner_var, domain.inner_min, domain.inner_max)))
        exact = sp.simplify(sp.integrate(inner_integral, (outer_var, domain.outer_min, domain.outer_max)))
    except DoubleIntegralError:
        raise
    except Exception as exc:
        raise IntegrationConvergenceError(f"SymPy failed to integrate the expression: {exc}") from exc

    if inner_integral.has(sp.Integral) or exact.has(sp.Integral):
        raise IntegrationConvergenceError("SymPy could not find a closed form for this double integral.")
    if exact.has(sp.oo, -sp.oo, sp.zoo, sp.nan):
        raise IntegrationConvergenceError(f"The double integral is divergent or undefined (SymPy returned {exact}).")

    try:
        numeric = float(exact.evalf())
    except (TypeError, ValueError) as exc:
        raise IntegrationConvergenceError(f"The exact value {exact} is not a real number.") from exc

    return AnalyticalResult(
        integrand=f_expr,
        domain=domain,
        inner_antiderivative=antiderivative,
        inner_integral=inner_integral,
        exact_value=exact,
        numeric_value=numeric,
    )
