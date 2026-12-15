"""Tests of the public package interface and of the example script."""

import importlib.util
from pathlib import Path

import rr_proj_double_integral as package
from rr_proj_double_integral.src.exceptions import (
    ConfigurationError,
    DomainDefinitionError,
    DoubleIntegralError,
    InputValidationError,
    IntegrationConvergenceError,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "demo_usage.py"


def test_public_api_is_importable_and_consistent() -> None:
    """Everything listed in __all__ exists and the version is set."""
    assert package.__version__
    assert len(package.__all__) == len(set(package.__all__))
    for name in package.__all__:
        assert hasattr(package, name), name


def test_all_exceptions_share_one_base_class() -> None:
    """Users can catch DoubleIntegralError to handle every package error."""
    for exc in (ConfigurationError, DomainDefinitionError, InputValidationError, IntegrationConvergenceError):
        assert issubclass(exc, DoubleIntegralError)


def test_exception_classes_are_single_objects() -> None:
    """The same exception class is reachable through every import path (no duplicate modules)."""
    assert package.DomainDefinitionError is DomainDefinitionError
    assert package.InputValidationError is InputValidationError


def test_demo_script_runs(capsys) -> None:
    """The example script runs end to end without opening windows."""
    spec = importlib.util.spec_from_file_location("demo_usage", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(show=False)

    output = capsys.readouterr().out
    assert "Exact value: 8" in output
    assert "scipy_dblquad" in output and "midpoint_grid" in output and "monte_carlo" in output
