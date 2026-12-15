"""Representation and geometric checks for planar integration regions D."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from scipy import optimize
import sympy as sp

from rr_proj_double_integral.src._numeric import to_float_function
from rr_proj_double_integral.src.exceptions import DomainDefinitionError
from rr_proj_double_integral.src.validators import parse_sympy_expr, validate_positive_int


class DomainType(str, Enum):
    """Supported planar integration region types."""

    TYPE_I = "type_i"    # a <= x <= b, g1(x) <= y <= g2(x)
    TYPE_II = "type_ii"  # c <= y <= d, h1(y) <= x <= h2(y)


@dataclass(frozen=True)
class IntegrationDomain:
    """Planar domain D defined either as Type I or Type II.

    The *outer* variable runs over the constant interval ``[outer_min, outer_max]``;
    the *inner* variable runs between two limits that may depend on the outer variable
    only. For a Type I domain ``outer_var = x`` and ``inner_var = y``; for Type II
    it is the other way round.
    """

    domain_type: DomainType
    outer_var: sp.Symbol
    inner_var: sp.Symbol
    outer_min: sp.Expr
    outer_max: sp.Expr
    inner_min: sp.Expr
    inner_max: sp.Expr

    # ------------------------------------------------------------------ factories
    @classmethod
    def from_type_i(
        cls,
        x_min: Any,
        x_max: Any,
        y_min: Any,
        y_max: Any,
        x_symbol: sp.Symbol | None = None,
        y_symbol: sp.Symbol | None = None,
    ) -> "IntegrationDomain":
        """Create a Type I domain: x_min <= x <= x_max, y_min(x) <= y <= y_max(x)."""
        x = x_symbol if x_symbol is not None else sp.Symbol("x", real=True)
        y = y_symbol if y_symbol is not None else sp.Symbol("y", real=True)
        outer_map = {x.name: x}

        a = parse_sympy_expr(x_min, outer_map, "x_min")
        b = parse_sympy_expr(x_max, outer_map, "x_max")
        g1 = parse_sympy_expr(y_min, outer_map, "y_min")
        g2 = parse_sympy_expr(y_max, outer_map, "y_max")

        domain = cls(
            domain_type=DomainType.TYPE_I,
            outer_var=x,
            inner_var=y,
            outer_min=a,
            outer_max=b,
            inner_min=g1,
            inner_max=g2,
        )
        domain.validate()
        return domain

    @classmethod
    def from_type_ii(
        cls,
        y_min: Any,
        y_max: Any,
        x_min: Any,
        x_max: Any,
        x_symbol: sp.Symbol | None = None,
        y_symbol: sp.Symbol | None = None,
    ) -> "IntegrationDomain":
        """Create a Type II domain: y_min <= y <= y_max, x_min(y) <= x <= x_max(y)."""
        x = x_symbol if x_symbol is not None else sp.Symbol("x", real=True)
        y = y_symbol if y_symbol is not None else sp.Symbol("y", real=True)
        outer_map = {y.name: y}

        c = parse_sympy_expr(y_min, outer_map, "y_min")
        d = parse_sympy_expr(y_max, outer_map, "y_max")
        h1 = parse_sympy_expr(x_min, outer_map, "x_min")
        h2 = parse_sympy_expr(x_max, outer_map, "x_max")

        domain = cls(
            domain_type=DomainType.TYPE_II,
            outer_var=y,
            inner_var=x,
            outer_min=c,
            outer_max=d,
            inner_min=h1,
            inner_max=h2,
        )
        domain.validate()
        return domain

    # ------------------------------------------------------- symbols and geometry
    @property
    def x_symbol(self) -> sp.Symbol:
        """The symbol that stands for the x coordinate."""
        return self.outer_var if self.domain_type == DomainType.TYPE_I else self.inner_var

    @property
    def y_symbol(self) -> sp.Symbol:
        """The symbol that stands for the y coordinate."""
        return self.inner_var if self.domain_type == DomainType.TYPE_I else self.outer_var

    @property
    def symbol_map(self) -> dict[str, sp.Symbol]:
        """Allowed symbols of an integrand f(x, y), keyed by name."""
        return {self.x_symbol.name: self.x_symbol, self.y_symbol.name: self.y_symbol}

    def to_xy(self, outer: Any, inner: Any) -> tuple[Any, Any]:
        """Convert (outer, inner) coordinates to Cartesian (x, y)."""
        return (outer, inner) if self.domain_type == DomainType.TYPE_I else (inner, outer)

    def to_outer_inner(self, x_val: Any, y_val: Any) -> tuple[Any, Any]:
        """Convert Cartesian (x, y) to (outer, inner) coordinates."""
        return (x_val, y_val) if self.domain_type == DomainType.TYPE_I else (y_val, x_val)

    @property
    def outer_limits(self) -> tuple[float, float]:
        """Numeric limits (low, high) of the outer variable."""
        return float(self.outer_min.evalf()), float(self.outer_max.evalf())

    def _bound_functions(self) -> tuple[Callable[..., np.ndarray], Callable[..., np.ndarray]]:
        """Vectorized functions of the outer variable for the lower and upper inner limits."""
        return (
            to_float_function(self.inner_min, (self.outer_var,)),
            to_float_function(self.inner_max, (self.outer_var,)),
        )

    def inner_limits(self, outer_values: Any) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the inner limits at ``outer_values``.

        Both results are float arrays with the shape of ``outer_values``, even when a
        limit is a constant.
        """
        lower_fn, upper_fn = self._bound_functions()
        outer = np.asarray(outer_values, dtype=float)
        return lower_fn(outer), upper_fn(outer)

    # ----------------------------------------------------------------- validation
    def validate(self, samples: int = 200) -> None:
        """Verify that outer bounds are numeric and ordered and inner bounds are sane.

        Inner bounds must depend on the outer variable only, be finite on the whole
        outer interval and satisfy ``inner_min <= inner_max`` there (checked on a grid
        of ``samples`` points).
        """
        samples = validate_positive_int(samples, "samples", minimum=2)
        if self.outer_var.name == self.inner_var.name:
            raise DomainDefinitionError("The x and y symbols must have different names.")
        if self.outer_min.free_symbols or self.outer_max.free_symbols:
            raise DomainDefinitionError("Outer integration limits must not depend on variables.")
        stray = (self.inner_min.free_symbols | self.inner_max.free_symbols) - {self.outer_var}
        if stray:
            names = ", ".join(sorted(str(s) for s in stray))
            raise DomainDefinitionError(f"Inner limits may depend only on '{self.outer_var}', found: {names}.")
        try:
            low, high = self.outer_limits
        except Exception as exc:
            raise DomainDefinitionError(f"Unable to evaluate outer limits numerically: {exc}") from exc

        if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
            raise DomainDefinitionError(f"Outer limits must satisfy low < high, got [{low}, {high}].")

        grid = np.linspace(low, high, samples)
        lower, upper = self.inner_limits(grid)
        if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
            raise DomainDefinitionError(
                f"Inner limits must be finite on the whole interval [{low}, {high}] of '{self.outer_var}'."
            )
        scale = max(1.0, float(np.max(np.abs(np.concatenate([lower, upper])))))
        reversed_mask = lower > upper + 1e-12 * scale
        if np.any(reversed_mask):
            k = int(np.argmax(reversed_mask))
            raise DomainDefinitionError(
                f"Lower inner limit exceeds the upper one at {self.outer_var} = {grid[k]:.6g} "
                f"({lower[k]:.6g} > {upper[k]:.6g})."
            )

    # ------------------------------------------------------------------- queries
    def contains_point(self, x_val: float, y_val: float, tol: float = 1e-12) -> bool:
        """Check whether a point (x_val, y_val) lies inside or on the boundary of D."""
        outer_val, inner_val = self.to_outer_inner(x_val, y_val)
        low, high = self.outer_limits
        if not (low - tol <= outer_val <= high + tol):
            return False
        lower, upper = self.inner_limits(outer_val)
        lo, hi = min(float(lower), float(upper)), max(float(lower), float(upper))
        return bool(lo - tol <= inner_val <= hi + tol)

    @staticmethod
    def _refined_extremum(
        func: Callable[..., np.ndarray],
        grid: np.ndarray,
        values: np.ndarray,
        maximize: bool,
    ) -> float:
        """Refine the best grid value of ``func`` with a bounded 1D search around it."""
        index = int(np.nanargmax(values) if maximize else np.nanargmin(values))
        best = float(values[index])
        left = float(grid[max(index - 1, 0)])
        right = float(grid[min(index + 1, len(grid) - 1)])
        if right > left:
            sign = -1.0 if maximize else 1.0
            result = optimize.minimize_scalar(
                lambda t: sign * float(func(t)),
                bounds=(left, right),
                method="bounded",
                options={"xatol": 1e-12},
            )
            candidate = sign * float(result.fun)
            best = max(best, candidate) if maximize else min(best, candidate)
        return best

    def bounding_box(self, samples: int = 200) -> tuple[float, float, float, float]:
        """Return an axis-aligned box (x_min, x_max, y_min, y_max) around D.

        The extrema of the inner limits are located on a grid of ``samples`` points and
        then refined, so the box also covers extrema that fall between grid points.
        """
        samples = validate_positive_int(samples, "samples", minimum=2)
        low, high = self.outer_limits
        grid = np.linspace(low, high, samples)
        lower_fn, upper_fn = self._bound_functions()
        lower, upper = lower_fn(grid), upper_fn(grid)

        inner_low = min(
            self._refined_extremum(lower_fn, grid, lower, maximize=False),
            self._refined_extremum(upper_fn, grid, upper, maximize=False),
        )
        inner_high = max(
            self._refined_extremum(lower_fn, grid, lower, maximize=True),
            self._refined_extremum(upper_fn, grid, upper, maximize=True),
        )
        if self.domain_type == DomainType.TYPE_I:
            return (low, high, inner_low, inner_high)
        return (inner_low, inner_high, low, high)
