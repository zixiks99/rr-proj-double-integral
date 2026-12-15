"""Custom exceptions for the double integral calculation package."""


class DoubleIntegralError(Exception):
    """Base exception for all errors raised by rr_proj_double_integral."""


class ConfigurationError(DoubleIntegralError):
    """Raised when package or solver configuration parameters are invalid."""


class InputValidationError(DoubleIntegralError):
    """Raised when user-supplied expressions, bounds, or arguments fail validation."""


class DomainDefinitionError(DoubleIntegralError):
    """Raised when an integration region D has invalid or inconsistent bounds."""


class IntegrationConvergenceError(DoubleIntegralError):
    """Raised when a numerical or symbolic routine cannot produce a valid result."""
