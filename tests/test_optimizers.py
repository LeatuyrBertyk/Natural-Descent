"""Unit tests for all optimization algorithms (Sections 1, 2, 4, 5)."""

from __future__ import annotations

import numpy as np
import pytest

from natural_descent.models import (
    GaussianLocationScaleModel,
    LinearRegressionModel,
    LogisticRegressionModel,
    QuadraticObjective,
    RosenbrockObjective,
)
from natural_descent.optimizers import (
    AdaGrad,
    Adam,
    AdamW,
    GradientDescent,
    NaturalGradientDescent,
    NewtonMethod,
    RMSProp,
    natural_gradient_step,
)


def test_gradient_descent_convergence_and_divergence_sensitivity() -> None:
    quad = QuadraticObjective(A=np.array([[2.0, 0.0], [0.0, 20.0]]), b=np.array([2.0, -4.0]))
    theta0 = np.array([3.0, 3.0])

    # Stable learning rate (< 2 / lambda_max = 0.1) converges
    res_ok = GradientDescent(learning_rate=0.05, max_iter=500, tol=1e-8).optimize(quad, theta0)
    assert res_ok.converged
    np.testing.assert_allclose(res_ok.theta, quad.exact_minimizer(), atol=1e-7)

    # Oversized learning rate (> 2 / lambda_max) diverges / increases loss
    res_div = GradientDescent(learning_rate=0.12, max_iter=20, tol=1e-8).optimize(quad, theta0)
    assert not res_div.converged
    assert res_div.objectives[-1] > res_div.objectives[0]


def test_gradient_descent_minibatch_and_stochastic() -> None:
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(120), rng.normal(size=(120, 2))])
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(scale=0.1, size=120)
    model = LinearRegressionModel(X, y)
    theta_ne = model.normal_equation()

    res_mb = GradientDescent(learning_rate=2e-3, max_iter=400, batch_size=32, seed=1).optimize(
        model, np.zeros(3)
    )
    assert np.linalg.norm(res_mb.theta - theta_ne) < 0.1

    res_sgd = GradientDescent(learning_rate=5e-4, max_iter=600, batch_size=1, seed=1).optimize(
        model, np.zeros(3)
    )
    assert res_sgd.objectives[-1] < res_sgd.objectives[0]


def test_damped_newton_on_rosenbrock() -> None:
    rosen = RosenbrockObjective()
    res = NewtonMethod(max_iter=50, tol=1e-10, line_search=True).optimize(
        rosen, np.array([-1.2, 1.0])
    )
    assert res.converged
    np.testing.assert_allclose(res.theta, rosen.exact_minimizer(), atol=1e-8)


def test_natural_gradient_trust_region_and_fixed_step() -> None:
    rng = np.random.default_rng(10)
    data = rng.normal(loc=3.0, scale=1.5, size=300)
    model = GaussianLocationScaleModel(data, parameterization="mean_std")
    theta0 = np.array([0.0, 3.0])

    res_tr = NaturalGradientDescent(
        step_rule="kl_trust_region", kl_budget=5e-3, max_iter=200, tol=1e-8
    ).optimize(model, theta0)
    assert res_tr.converged
    np.testing.assert_allclose(res_tr.theta, model.mle(), atol=1e-6)
    assert res_tr.kl_steps is not None
    assert np.all(res_tr.kl_steps >= 0.0)

    res_fixed = NaturalGradientDescent(
        step_rule="fixed", learning_rate=0.3, max_iter=150, tol=1e-8
    ).optimize(model, theta0)
    assert res_fixed.converged
    np.testing.assert_allclose(res_fixed.theta, model.mle(), atol=1e-6)


def test_natural_gradient_step_validation() -> None:
    with pytest.raises(ValueError):
        natural_gradient_step(np.array([1.0]), np.array([[1.0]]), kl_budget=0.0)

    d, lam = natural_gradient_step(
        np.array([2.0, -1.0]), np.array([[4.0, 0.0], [0.0, 2.0]]), kl_budget=0.01
    )
    assert float(0.5 * d @ np.array([[4.0, 0.0], [0.0, 2.0]]) @ d) == pytest.approx(
        0.01, abs=1e-14
    )
    assert lam > 0.0


def test_adaptive_optimizers_on_logistic_regression() -> None:
    rng = np.random.default_rng(99)
    X = np.column_stack([np.ones(150), rng.normal(size=(150, 3))])
    w_true = np.array([0.2, -1.0, 0.8, -0.5])
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(X @ w_true)))).astype(np.float64)
    model = LogisticRegressionModel(X, y, l2_reg=1e-2)

    theta_opt = (
        NewtonMethod(max_iter=30, tol=1e-12, line_search=True)
        .optimize(model, np.zeros(4))
        .theta
    )
    f_opt = model.value(theta_opt)

    for opt in (
        AdaGrad(learning_rate=0.5, max_iter=1000, tol=1e-6),
        RMSProp(learning_rate=0.005, max_iter=1500, tol=1e-6),
        Adam(learning_rate=0.1, max_iter=1000, tol=1e-6),
        AdamW(learning_rate=0.1, weight_decay=1e-5, max_iter=1000, tol=1e-6),
    ):
        res = opt.optimize(model, np.zeros(4))
        assert res.objective <= f_opt + 1e-2
