"""Top-level public interface for the rr_proj_double_integral package."""

from rr_proj_double_integral.src.analytical import AnalyticalResult, integrate_analytical
from rr_proj_double_integral.src.analytics import build_comparison_table
from rr_proj_double_integral.src.domain import DomainType, IntegrationDomain
from rr_proj_double_integral.src.exceptions import (
    ConfigurationError,
    DomainDefinitionError,
    DoubleIntegralError,
    InputValidationError,
    IntegrationConvergenceError,
)
from rr_proj_double_integral.src.numerical import (
    NumericalResult,
    integrate_monte_carlo,
    integrate_numerical_grid,
    integrate_scipy_dblquad,
)
from rr_proj_double_integral.src.validators import validate_positive_int, validate_symbol_name
from rr_proj_double_integral.src.visualization import plot_domain_2d, plot_surface_3d

__version__ = "0.1.0"

__all__ = [
    "AnalyticalResult",
    "ConfigurationError",
    "DomainDefinitionError",
    "DomainType",
    "DoubleIntegralError",
    "InputValidationError",
    "IntegrationConvergenceError",
    "IntegrationDomain",
    "NumericalResult",
    "build_comparison_table",
    "integrate_analytical",
    "integrate_monte_carlo",
    "integrate_numerical_grid",
    "integrate_scipy_dblquad",
    "plot_domain_2d",
    "plot_surface_3d",
    "validate_positive_int",
    "validate_symbol_name",
]
