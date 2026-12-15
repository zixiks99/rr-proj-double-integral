"""Internal helpers for evaluating SymPy expressions with NumPy.

``sympy.lambdify`` returns a plain scalar when an expression does not depend on
the arguments (for example the constant limit ``0`` or the integrand ``1``).
Code that expects an array of the same shape as the inputs would then fail or,
even worse, silently produce a wrong result. The wrapper below always returns a
``float`` array broadcast to the common shape of the inputs.
"""

from collections.abc import Callable, Sequence

import numpy as np
import sympy as sp

from rr_proj_double_integral.src.exceptions import InputValidationError


def to_float_function(expr: sp.Expr, symbols: Sequence[sp.Symbol]) -> Callable[..., np.ndarray]:
    """Compile ``expr`` into a function returning float arrays of the broadcast input shape.

    Invalid operations (division by zero, square root of a negative number, ...)
    do not emit warnings; they yield ``nan`` / ``inf`` so that callers can check
    for non-finite values explicitly.
    """
    func = sp.lambdify(tuple(symbols), expr, "numpy")

    def evaluate(*args: object) -> np.ndarray:
        arrays = np.broadcast_arrays(*(np.asarray(arg, dtype=float) for arg in args))
        with np.errstate(all="ignore"):
            raw = np.asarray(func(*arrays))
        if np.iscomplexobj(raw):
            if np.any(raw.imag != 0):
                raise InputValidationError("Expression evaluates to a complex value; only real-valued expressions are supported.")
            raw = raw.real
        try:
            result = raw.astype(float)
        except (TypeError, ValueError) as exc:
            raise InputValidationError(f"Expression could not be evaluated to a real number: {exc}") from exc
        return np.array(np.broadcast_to(result, arrays[0].shape), dtype=float)

    return evaluate
