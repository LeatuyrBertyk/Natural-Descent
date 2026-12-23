# Natural Descent: Optimization in Fundamental Machine Learning

> A faithful Python implementation, automated theorem validation suite, publication-grade SVG visualizations, and formal English technical report accompanying [optimization_in_ml.pdf](optimization_in_ml.pdf) (_Notes on Optimization in Fundamental Machine Learning_ by LeatuyrBertyk / Gia-Loc Phan).

## Overview

While motivated by problem sets from Stanford University's CS229 (_Machine Learning_) course, the mathematical exposition, outline, and proofs are the author's own work ([optimization_in_ml.pdf](optimization_in_ml.pdf)). This repository turns that mathematical narrative connecting first-order optimization, second-order curvature, information geometry, and modern adaptive deep learning optimizers into clean, tested, reproducible numerical software:

1. Gradient Descent (Section 1): First-order Taylor approximation, Cauchy–Schwarz steepest descent, batch / mini-batch / stochastic modes, learning-rate sensitivity, and ravine zig-zagging.
2. Newton's Method (Section 2 & Appendix A): Second-order Taylor paraboloids, exact Hessian linear solves, Armijo backtracking line search, quadratic convergence, and the closed-form linear regression normal equation.
3. KL Divergence and MLE (Section 3 & Appendix B): Shannon entropy, cross-entropy, discrete and continuous KL divergence, Gibbs' inequality, equivalence of empirical KL minimization and MLE, and the Gaussian maximum-entropy theorem.
4. Fisher Information and Natural Gradient (Section 4): Zero-mean score function, covariance and negative-expected-Hessian forms of the Fisher information matrix, cubic $\mathcal{O}(\|d\|_2^3)$ KL quadratic approximation, exact Lagrange-multiplier KL-constrained natural gradient step, reparameterization invariance across four Gaussian coordinate systems, and exact Newton equivalence on canonical GLMs (Linear, Logistic, Poisson).
5. Modern Adaptive Optimizers (Section 5): AdaGrad, RMSProp, Adam, and AdamW interpreted through empirical diagonal Fisher preconditioning.

![Reparameterization invariance of Natural Gradient contrasted with parameterization dependence of Gradient Descent in Gaussian distribution space.](docs/assets/reparameterization-invariance.svg)

## Repository layout

| Path                                 | Description                                                                                         |
| :----------------------------------- | :-------------------------------------------------------------------------------------------------- |
| `optimization_in_ml.pdf`             | Original mathematical monograph (Vietnamese, 17 pages) by LeatuyrBertyk / Phan Gia Loc              |
| `docs/report.md`                     | Formal English mathematical report with faithful derivations, proofs, and SVG figures               |
| `docs/assets/`                       | Seven publication-quality SVG figures generated directly from numerical experiments                 |
| `src/natural_descent/information.py` | Discrete/continuous entropy, cross-entropy, KL divergence, and empirical distributions              |
| `src/natural_descent/models.py`      | Quadratic, Rosenbrock, 1D convex, Linear/Logistic/Poisson GLMs, 4-chart Gaussian, Softmax           |
| `src/natural_descent/optimizers.py`  | Gradient Descent, Newton, Natural Gradient (KL trust-region & fixed), AdaGrad, RMSProp, Adam, AdamW |
| `src/natural_descent/validation.py`  | Programmatic verification of all 11 mathematical theorems and numerical claims                      |
| `tests/`                             | 30 `pytest` unit, finite-difference derivative, edge-case, and theorem verification tests           |
| `scripts/run_validation.py`          | CLI runner outputting structured validation tables and optional JSON reports                        |
| `scripts/generate_figures.py`        | Reproducible script regenerating all seven SVG figures in `docs/assets/`                            |

## Installation

Clone the repository:

```bash
git clone https://github.com/LeatuyrBertyk/Natural-Descent.git
cd Natural-Descent
```

All packaging metadata and optional development dependencies are managed solely in [`pyproject.toml`](pyproject.toml). Core modules require **Python 3.10+** with `numpy` and `scipy` (plus optional `viz` and `dev` extras for SVG figure generation, testing, and linting).

Set up a local environment with **one** of the following:

<details open>
<summary><b>pip / venv (Recommended)</b></summary>

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -e ".[dev]"           # Use `pip install -e .` for runtime only
```

</details>

<details>
<summary><b>uv</b></summary>

```bash
uv venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

</details>

<details>
<summary><b>Conda</b></summary>

```bash
conda create -n natural-descent python=3.11 -y
conda activate natural-descent
pip install -e ".[dev]"
```

</details>

## Quickstart

### Running tests and theorem validation

```bash
# Run all 30 unit, derivative, and theorem tests
pytest

# Run the standalone mathematical validation suite
python3 scripts/run_validation.py

# Regenerate all publication-quality SVG figures
python3 scripts/generate_figures.py

# Run lint and format checks
ruff check src tests scripts
ruff format --check src tests scripts
```

Alternatively, use the provided `Makefile` targets: `make test`, `make validate`, `make figures`, `make lint`, and `make check`.

### Minimal Python example

```python
import numpy as np
from natural_descent import (
    GaussianLocationScaleModel,
    GradientDescent,
    NaturalGradientDescent,
)

rng = np.random.default_rng(42)
data = rng.normal(loc=2.2, scale=1.1, size=500)

# Compare the same distribution under two distinct coordinate systems
m_std = GaussianLocationScaleModel(data, parameterization="mean_std")
m_log = GaussianLocationScaleModel(data, parameterization="mean_log_std")

ng = NaturalGradientDescent(step_rule="kl_trust_region", kl_budget=2e-3, max_iter=150)
res_std = ng.optimize(m_std, m_std.from_mean_std(-1.2, 2.8))
res_log = ng.optimize(m_log, m_log.from_mean_std(-1.2, 2.8))

print("MLE via (mu, sigma):    ", m_std.to_mean_std(res_std.theta))
print("MLE via (mu, log sigma):", m_log.to_mean_std(res_log.theta))
```

## Documentation and report

Read the complete mathematical exposition, theorem proofs, empirical validation summary, and embedded SVG figures in [docs/report.md](docs/report.md).

## AI contribution

While motivated by problem sets from Stanford University's CS229 (_Machine Learning_) course, the mathematical content, outline, notation, derivations, and proofs are the author's own work from _Tản mạn về tối ưu hóa trong Machine Learning cơ bản_ ([optimization_in_ml.pdf](optimization_in_ml.pdf)).

AI assistance (Google Neon) was used to format the English report, scaffold the repository packaging and CI configuration, implement the Python modules, unit/theorem test suite, and validation harness, and generate the reproducible SVG figures. All equations, numerical implementations, and validation outputs were reviewed and verified against automated tests.

## License and attribution

Released under the MIT License; see [LICENSE](LICENSE). While motivated by problem sets from Stanford CS229 (_Machine Learning_), the mathematical exposition, outline, and proofs are authored by LeatuyrBertyk / Phan Gia Loc (`phangialoc07@gmail.com`) in _Tản mạn về tối ưu hóa trong Machine Learning cơ bản_ ([optimization_in_ml.pdf](optimization_in_ml.pdf)).
