"""Comparative analysis and summary table generation using pandas."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from rr_proj_double_integral.src.analytical import AnalyticalResult
from rr_proj_double_integral.src.numerical import NumericalResult

_COLUMNS = [
    "method",
    "exact_value",
    "approx_value",
    "abs_error",
    "rel_error",
    "reported_error",
    "elapsed_sec",
]


def _collect_rows(
    analytical: AnalyticalResult,
    numerical_results: Sequence[NumericalResult],
) -> list[dict[str, object]]:
    """Build comparison dictionaries for each numerical method against exact value."""
    exact = analytical.numeric_value
    rows: list[dict[str, object]] = []

    for item in numerical_results:
        abs_err = abs(item.value - exact) if np.isfinite(exact) else np.nan
        if np.isfinite(exact) and abs(exact) > 0:
            rel_err: float | None = abs_err / abs(exact)
        elif np.isfinite(exact) and abs(exact) == 0:
            rel_err = 0.0 if abs_err == 0 else np.inf
        else:
            rel_err = None

        rows.append(
            {
                "method": item.method,
                "exact_value": exact,
                "approx_value": item.value,
                "abs_error": abs_err,
                "rel_error": rel_err,
                "reported_error": item.error_estimate,
                "elapsed_sec": item.elapsed_seconds,
            }
        )

    return rows


def build_comparison_table(
    analytical: AnalyticalResult,
    numerical_results: Sequence[NumericalResult],
) -> pd.DataFrame:
    """Create a summary DataFrame comparing exact and numerical double integral results."""
    rows = _collect_rows(analytical, numerical_results)
    if not rows:
        return pd.DataFrame(columns=_COLUMNS)
    return pd.DataFrame(rows, columns=_COLUMNS)
