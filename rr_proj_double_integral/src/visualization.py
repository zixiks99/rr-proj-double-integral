"""2D region plots and 3D curvilinear cylinder surface plots using matplotlib."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from rr_proj_double_integral.src._numeric import to_float_function
from rr_proj_double_integral.src.domain import IntegrationDomain
from rr_proj_double_integral.src.exceptions import InputValidationError
from rr_proj_double_integral.src.validators import parse_sympy_expr, validate_positive_int


def plot_domain_2d(
    domain: IntegrationDomain,
    resolution: int = 300,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot the 2D planar region D with shaded interior and labeled boundary curves."""
    resolution = validate_positive_int(resolution, "resolution", minimum=2)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    outer_low, outer_high = domain.outer_limits
    u = np.linspace(outer_low, outer_high, resolution)
    lower, upper = domain.inner_limits(u)
    x_low, y_low = domain.to_xy(u, lower)
    x_up, y_up = domain.to_xy(u, upper)

    # Shaded interior: polygon walking along the lower curve and back along the upper one.
    ax.fill(np.concatenate([x_low, x_up[::-1]]), np.concatenate([y_low, y_up[::-1]]), alpha=0.35, label="Region D")
    ax.plot(x_low, y_low, linewidth=2, label=f"{domain.inner_var} = {domain.inner_min}")
    ax.plot(x_up, y_up, linewidth=2, label=f"{domain.inner_var} = {domain.inner_max}")

    # The two boundary segments where the outer variable is fixed.
    for u_edge, expr in ((outer_low, domain.outer_min), (outer_high, domain.outer_max)):
        edge_low, edge_high = domain.inner_limits(np.asarray(u_edge))
        v_edge = np.linspace(float(edge_low), float(edge_high), 2)
        x_edge, y_edge = domain.to_xy(np.full(2, u_edge), v_edge)
        ax.plot(x_edge, y_edge, linestyle="--", linewidth=1.2, label=f"{domain.outer_var} = {expr}")

    ax.set_title("Integration Domain D in Oxy Plane")
    ax.set_xlabel(str(domain.x_symbol))
    ax.set_ylabel(str(domain.y_symbol))
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def _boundary_curves(domain: IntegrationDomain, resolution: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the four boundary curves of D as (x, y) arrays."""
    outer_low, outer_high = domain.outer_limits
    u = np.linspace(outer_low, outer_high, resolution)
    lower, upper = domain.inner_limits(u)
    curves = [domain.to_xy(u, lower), domain.to_xy(u, upper)]
    for u_edge in (outer_low, outer_high):
        edge_low, edge_high = domain.inner_limits(np.asarray(u_edge))
        v_edge = np.linspace(float(edge_low), float(edge_high), resolution)
        curves.append(domain.to_xy(np.full(resolution, u_edge), v_edge))
    return curves


def plot_surface_3d(
    integrand: Any,
    domain: IntegrationDomain,
    resolution: int = 80,
    ax: Any | None = None,
    show_walls: bool = True,
) -> Any:
    """Plot 3D surface z = f(x, y) restricted to domain D (curvilinear cylinder).

    With ``show_walls=True`` the vertical walls between the boundary of D (in the
    plane z = 0) and the surface are drawn too, so the solid whose volume equals the
    double integral is visible.
    """
    resolution = validate_positive_int(resolution, "resolution", minimum=2)
    if ax is None:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
    elif not hasattr(ax, "plot_surface"):
        raise InputValidationError("'ax' must be a 3D Axes created with projection='3d'.")

    f_expr = parse_sympy_expr(integrand, domain.symbol_map, "integrand")
    f_num = to_float_function(f_expr, (domain.x_symbol, domain.y_symbol))

    outer_low, outer_high = domain.outer_limits
    u_grid = np.linspace(outer_low, outer_high, resolution)
    t_grid = np.linspace(0.0, 1.0, resolution)
    u_mesh, t_mesh = np.meshgrid(u_grid, t_grid)

    lower, upper = domain.inner_limits(u_mesh)
    v_mesh = lower + t_mesh * (upper - lower)
    x_mesh, y_mesh = domain.to_xy(u_mesh, v_mesh)
    z_mesh = f_num(x_mesh, y_mesh)

    ax.plot_surface(x_mesh, y_mesh, z_mesh, cmap="viridis", edgecolor="none", alpha=0.9)

    if show_walls:
        for x_b, y_b in _boundary_curves(domain, resolution):
            z_b = f_num(x_b, y_b)
            ax.plot_surface(
                np.vstack([x_b, x_b]),
                np.vstack([y_b, y_b]),
                np.vstack([np.zeros_like(z_b), z_b]),
                color="tab:gray",
                alpha=0.25,
                edgecolor="none",
                shade=False,
                rstride=1,
                cstride=1,
            )
            ax.plot(x_b, y_b, np.zeros_like(z_b), color="black", linewidth=1.0)
            ax.plot(x_b, y_b, z_b, color="black", linewidth=1.0)

    ax.set_title(f"Surface z = {f_expr} over Domain D")
    ax.set_xlabel(str(domain.x_symbol))
    ax.set_ylabel(str(domain.y_symbol))
    ax.set_zlabel("z")
    return ax
