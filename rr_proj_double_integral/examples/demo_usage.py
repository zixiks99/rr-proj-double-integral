"""Example script demonstrating symbolic, numerical, tabular, and visual workflows."""

import importlib.util
import sys
from pathlib import Path

if importlib.util.find_spec("rr_proj_double_integral") is None:
    # Running straight from a checkout without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt

from rr_proj_double_integral import (
    IntegrationDomain,
    build_comparison_table,
    integrate_analytical,
    integrate_monte_carlo,
    integrate_numerical_grid,
    integrate_scipy_dblquad,
    plot_domain_2d,
    plot_surface_3d,
)


def main(show: bool = True) -> None:
    """Run a complete double integral calculation and visualization example.

    Args:
        show: open the matplotlib window at the end (set to False for headless runs).
    """
    integrand = "x * y + 1"
    domain = IntegrationDomain.from_type_i(x_min=0, x_max=2, y_min="0", y_max="x**2")

    analytical_res = integrate_analytical(integrand, domain)
    print("Exact value:", analytical_res.exact_value)
    print("Numeric value:", analytical_res.numeric_value)
    print("Inner antiderivative:", analytical_res.inner_antiderivative)
    print("Inner integral:", analytical_res.inner_integral)

    num_results = [
        integrate_scipy_dblquad(integrand, domain, tol=1e-9),
        integrate_numerical_grid(integrand, domain, n_outer=250, n_inner=250),
        integrate_monte_carlo(integrand, domain, samples=100_000, seed=42),
    ]

    table = build_comparison_table(analytical_res, num_results)
    print("\nComparison table:\n", table.to_string(index=False))

    fig = plt.figure(figsize=(13, 5))
    plot_domain_2d(domain, ax=fig.add_subplot(1, 2, 1))
    plot_surface_3d(integrand, domain, ax=fig.add_subplot(1, 2, 2, projection="3d"))
    fig.tight_layout()
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
