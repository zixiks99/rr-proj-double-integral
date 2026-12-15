"""Smoke tests for the 2D / 3D plotting helpers (non-interactive backend)."""

import matplotlib.pyplot as plt
import pytest

from rr_proj_double_integral.src.domain import IntegrationDomain
from rr_proj_double_integral.src.exceptions import InputValidationError
from rr_proj_double_integral.src.visualization import plot_domain_2d, plot_surface_3d

DOMAINS = {
    "constant_lower_bound": lambda: IntegrationDomain.from_type_i(0, 2, 0, "x**2"),
    "both_bounds_vary": lambda: IntegrationDomain.from_type_i(0, 2, "x", "x + 1"),
    "type_ii": lambda: IntegrationDomain.from_type_ii(0, 2, "y", 2),
    "type_ii_constant_bounds": lambda: IntegrationDomain.from_type_ii(0, 1, 0, 3),
}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("name", DOMAINS)
def test_plot_domain_2d_works_for_all_domain_shapes(name: str) -> None:
    """Regression: constant limits made plot_domain_2d raise ValueError."""
    ax = plot_domain_2d(DOMAINS[name]())
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "Region D" in labels
    assert len(labels) == 5  # region, two curves, two outer boundary segments
    assert ax.get_title()


@pytest.mark.parametrize("name", DOMAINS)
@pytest.mark.parametrize("integrand", ["x*y + 1", "1", "x"])
@pytest.mark.parametrize("walls", [True, False])
def test_plot_surface_3d_works_for_all_shapes(name: str, integrand: str, walls: bool) -> None:
    """Constant integrands and constant limits are handled; walls can be switched off."""
    ax = plot_surface_3d(integrand, DOMAINS[name](), resolution=20, show_walls=walls)
    assert ax.get_zlabel() == "z"
    assert "z =" in ax.get_title()


def test_plot_surface_3d_walls_add_artists() -> None:
    """Walls add extra collections and boundary lines compared with the bare surface."""
    domain = DOMAINS["both_bounds_vary"]()
    bare = plot_surface_3d("x*y", domain, resolution=10, show_walls=False)
    with_walls = plot_surface_3d("x*y", domain, resolution=10, show_walls=True)
    assert len(with_walls.collections) > len(bare.collections)
    assert len(with_walls.lines) > len(bare.lines)


def test_plot_surface_3d_tolerates_singular_integrand() -> None:
    """Plotting 1/x on x in [0, 1] must not raise (infinite values are simply not drawn)."""
    plot_surface_3d("1/x", IntegrationDomain.from_type_i(0, 1, 0, 1), resolution=15)


def test_plots_accept_existing_axes() -> None:
    """Both functions draw into axes supplied by the caller and return them."""
    domain = DOMAINS["constant_lower_bound"]()
    fig = plt.figure()
    ax2d = fig.add_subplot(121)
    ax3d = fig.add_subplot(122, projection="3d")
    assert plot_domain_2d(domain, ax=ax2d) is ax2d
    assert plot_surface_3d("x*y", domain, ax=ax3d, resolution=10) is ax3d


def test_plot_surface_3d_rejects_2d_axes_and_bad_resolution() -> None:
    """Helpful errors instead of obscure matplotlib failures."""
    domain = DOMAINS["constant_lower_bound"]()
    _, ax = plt.subplots()
    with pytest.raises(InputValidationError, match="3D"):
        plot_surface_3d("x*y", domain, ax=ax)
    with pytest.raises(InputValidationError):
        plot_surface_3d("x*y", domain, resolution=1)
    with pytest.raises(InputValidationError):
        plot_domain_2d(domain, resolution=0)
