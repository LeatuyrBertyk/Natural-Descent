"""Finite-difference and analytical property tests for all models."""

from __future__ import annotations

import numpy as np
import pytest

from natural_descent.models import (
    CategoricalSoftmaxModel,
    GaussianLocationScaleModel,
    LinearRegressionModel,
    LogisticRegressionModel,
    PoissonRegressionModel,
    QuadraticObjective,
    RosenbrockObjective,
    Smooth1DConvexObjective,
)


def _finite_diff_gradient(fn, theta: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(theta, dtype=np.float64)
    for i in range(theta.size):
        step = np.zeros_like(theta)
        step[i] = eps
        grad[i] = (fn(theta + step) - fn(theta - step)) / (2.0 * eps)
    return grad


def _finite_diff_hessian(grad_fn, theta: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = theta.size
    hess = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        step = np.zeros_like(theta)
        step[i] = eps
        hess[:, i] = (grad_fn(theta + step) - grad_fn(theta - step)) / (2.0 * eps)
    return 0.5 * (hess + hess.T)


def test_deterministic_objectives_derivatives() -> None:
    quad = QuadraticObjective(
        A=np.array([[4.0, 1.0], [1.0, 3.0]]), b=np.array([1.0, -2.0]), c=2.5
    )
    t = np.array([0.7, -1.2])
    np.testing.assert_allclose(
        quad.gradient(t), _finite_diff_gradient(quad.value, t), atol=1e-6
    )
    np.testing.assert_allclose(
        quad.hessian(t), _finite_diff_hessian(quad.gradient, t), atol=1e-6
    )
    assert quad.condition_number() > 1.0
    np.testing.assert_allclose(quad.gradient(quad.exact_minimizer()), np.zeros(2), atol=1e-12)

    rosen = RosenbrockObjective()
    np.testing.assert_allclose(
        rosen.gradient(t), _finite_diff_gradient(rosen.value, t), atol=1e-5
    )
    np.testing.assert_allclose(
        rosen.hessian(t), _finite_diff_hessian(rosen.gradient, t), atol=1e-4
    )
    assert rosen.value(rosen.exact_minimizer()) == 0.0

    smooth1d = Smooth1DConvexObjective()
    t1 = np.array([1.3])
    np.testing.assert_allclose(
        smooth1d.gradient(t1), _finite_diff_gradient(smooth1d.value, t1), atol=1e-6
    )
    np.testing.assert_allclose(
        smooth1d.hessian(t1), _finite_diff_hessian(smooth1d.gradient, t1), atol=1e-6
    )


def test_glm_models_gradients_hessians_and_fisher() -> None:
    rng = np.random.default_rng(7)
    X = np.column_stack([np.ones(60), rng.normal(scale=0.6, size=(60, 3))])
    theta = np.array([0.2, -0.3, 0.4, -0.1])

    # Linear regression (Gaussian GLM)
    y_lin = X @ np.array([1.0, -0.5, 0.3, 0.8]) + rng.normal(scale=0.2, size=60)
    lin = LinearRegressionModel(X, y_lin, sigma=0.7)
    np.testing.assert_allclose(
        lin.score(theta), _finite_diff_gradient(lin.log_likelihood, theta), atol=1e-6
    )
    np.testing.assert_allclose(
        lin.hessian(theta), _finite_diff_hessian(lin.score, theta), atol=1e-6
    )
    np.testing.assert_allclose(lin.fisher_information(theta), -lin.hessian(theta), atol=1e-12)
    np.testing.assert_allclose(lin.gradient(lin.normal_equation()), np.zeros(4), atol=1e-11)

    # Logistic regression (Bernoulli GLM)
    y_bin = rng.binomial(1, 0.5, size=60).astype(np.float64)
    logm = LogisticRegressionModel(X, y_bin, l2_reg=0.05)
    np.testing.assert_allclose(
        logm.score(theta), _finite_diff_gradient(logm.log_likelihood, theta), atol=1e-6
    )
    np.testing.assert_allclose(
        logm.hessian(theta), _finite_diff_hessian(logm.score, theta), atol=1e-6
    )
    np.testing.assert_allclose(
        logm.fisher_information(theta), -logm.hessian(theta), atol=1e-12
    )

    # Poisson regression (Poisson GLM)
    y_cnt = rng.poisson(2.5, size=60).astype(np.float64)
    poism = PoissonRegressionModel(X, y_cnt)
    np.testing.assert_allclose(
        poism.score(theta), _finite_diff_gradient(poism.log_likelihood, theta), atol=1e-5
    )
    np.testing.assert_allclose(
        poism.hessian(theta), _finite_diff_hessian(poism.score, theta), atol=1e-5
    )
    np.testing.assert_allclose(
        poism.fisher_information(theta), -poism.hessian(theta), atol=1e-12
    )


@pytest.mark.parametrize("param", ["mean_std", "mean_log_std", "mean_var", "natural"])
def test_gaussian_all_parameterizations_derivatives_and_roundtrip(param: str) -> None:
    rng = np.random.default_rng(12)
    data = rng.normal(loc=1.8, scale=1.3, size=80)
    model = GaussianLocationScaleModel(data, parameterization=param)  # type: ignore[arg-type]

    mu0, sig0 = 0.7, 1.9
    theta = model.from_mean_std(mu0, sig0)
    mu_rt, sig_rt = model.to_mean_std(theta)
    assert mu_rt == pytest.approx(mu0, abs=1e-12)
    assert sig_rt == pytest.approx(sig0, abs=1e-12)

    np.testing.assert_allclose(
        model.score(theta), _finite_diff_gradient(model.log_likelihood, theta), atol=1e-5
    )
    np.testing.assert_allclose(
        model.hessian(theta), _finite_diff_hessian(model.score, theta), atol=1e-5
    )

    # At closed-form MLE, score vanishes
    theta_mle = model.mle()
    np.testing.assert_allclose(model.score(theta_mle), np.zeros(2), atol=1e-10)

    # Verify Fisher quadratic approximation to exact KL in every parameterization
    d = 1e-4 * np.array([0.4, -0.3])
    kl_exact = model.kl_divergence(theta, theta + d)
    kl_quad = float(0.5 * d @ model.fisher_information(theta) @ d)
    assert kl_exact == pytest.approx(kl_quad, rel=1e-3)


def test_categorical_softmax_derivatives() -> None:
    samples = np.array([0, 0, 1, 2, 2, 2, 3, 1, 0, 2])
    cat = CategoricalSoftmaxModel(samples, num_categories=4)
    theta = np.array([0.3, -0.5, 0.8])

    np.testing.assert_allclose(
        cat.score(theta), _finite_diff_gradient(cat.average_log_likelihood, theta), atol=1e-6
    )
    np.testing.assert_allclose(
        cat.hessian(theta), _finite_diff_hessian(cat.score, theta), atol=1e-6
    )
    np.testing.assert_allclose(cat.fisher_information(theta), -cat.hessian(theta), atol=1e-12)
