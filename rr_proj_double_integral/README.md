# Пакет для обчислення та візуалізації подвійних інтегралів

`rr_proj_double_integral` is a modular Python package for evaluating double integrals
$\iint_D f(x, y)\,dx\,dy$ both **symbolically** (SymPy) and **numerically** (SciPy quadrature,
midpoint grid, Monte Carlo), comparing the results in a summary table (pandas) and plotting the
integration domain and the corresponding solid (matplotlib).

## Features

- **Domains of Type I and Type II** with variable limits:
  `a <= x <= b, g1(x) <= y <= g2(x)` or `c <= y <= d, h1(y) <= x <= h2(y)`.
- **Exact evaluation** with the inner antiderivative, the inner integral and the exact value.
- **Three numerical methods**: `scipy.integrate.dblquad`, a vectorized midpoint grid and
  hit-or-reject Monte Carlo, each returning the value, an error estimate (where available)
  and the running time.
- **Comparison table** with exact value, approximation, absolute / relative error and time.
- **Plots**: the region D in the Oxy plane and the surface `z = f(x, y)` over D, drawn together
  with the vertical walls of the curvilinear cylinder.
- Clear, typed errors (`DoubleIntegralError` and its subclasses) for invalid input.

## Installation

Python 3.10 or newer is required (the project targets Python 3.14.2 and is tested on 3.13).

```bash
cd rr_proj_double_integral
pip install -e .            # runtime dependencies are installed automatically
pip install -e ".[test]"    # additionally installs pytest
```

## Quick start

```python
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

# 0 <= x <= 2,  0 <= y <= x**2
domain = IntegrationDomain.from_type_i(x_min=0, x_max=2, y_min=0, y_max="x**2")
f = "x*y + 1"

exact = integrate_analytical(f, domain)
print(exact.exact_value, exact.numeric_value)      # 8  8.0
print(exact.inner_antiderivative)                   # x*y**2/2 + y
print(exact.inner_integral)                         # x**5/2 + x**2

results = [
    integrate_scipy_dblquad(f, domain, tol=1e-9),
    integrate_numerical_grid(f, domain, n_outer=250, n_inner=250),
    integrate_monte_carlo(f, domain, samples=100_000, seed=42),
]
print(build_comparison_table(exact, results))

plot_domain_2d(domain)
plot_surface_3d(f, domain)
```

A complete script is in `examples/demo_usage.py`.

## Conventions

- Limits and integrands can be strings (`"x**2"`), numbers or SymPy expressions.
- A Type II domain is created with `IntegrationDomain.from_type_ii(y_min, y_max, x_min, x_max)`.
- The outer limits must be constants with `low < high`. The inner limits may depend **only on
  the outer variable**, must be finite on the whole outer interval and must satisfy
  `inner_min <= inner_max` there; otherwise `DomainDefinitionError` is raised.
- Symbols are matched by name, so `sympy.symbols("x")` and `sympy.Symbol("x", real=True)` both work.
  Other names can be used via `x_symbol=` / `y_symbol=`; the integrand must then use those names.
- A numerical method that produces `nan` or `inf` (for example `sqrt(y)` on a region with
  `y < 0`) raises `IntegrationConvergenceError` instead of returning a meaningless number.
- Strings are parsed with `sympy.sympify`, which uses `eval`. Do not pass untrusted text to the package.

## Project layout

```text
rr_project/
├── SPEC.md
└── rr_proj_double_integral/
    ├── pyproject.toml
    ├── README.md
    ├── __init__.py            # public interface
    ├── src/
    │   ├── exceptions.py      # custom exceptions
    │   ├── validators.py      # validation helpers and decorators
    │   ├── _numeric.py        # internal: safe vectorized evaluation of SymPy expressions
    │   ├── domain.py          # integration domains (Type I / Type II)
    │   ├── analytical.py      # symbolic integration (SymPy)
    │   ├── numerical.py       # dblquad, midpoint grid, Monte Carlo
    │   ├── analytics.py       # comparison table (pandas)
    │   └── visualization.py   # 2D / 3D plots (matplotlib)
    ├── examples/demo_usage.py
    └── tests/
```

## Running the tests

```bash
cd rr_proj_double_integral
python -m pytest
```

The tests do not need the package to be installed; `pytest` is configured (see `pyproject.toml`)
to find it in the parent directory.
