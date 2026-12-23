"""Deterministic benchmark objectives and parametric statistical models.

Covers every model family discussed in ``optimization_in_ml.pdf``:
- Convex quadratic & non-convex Rosenbrock landscapes (Sections 1 & 2)
- Smooth 1D convex objective for Newton quadratic-bowl geometry (Section 2)
- Linear regression & Normal equation (Appendix A, Section 4(f))
- Logistic regression (Bernoulli GLM, Section 4(f))
- Poisson regression (Poisson GLM, Section 4(f))
- 1D Gaussian location-scale model under four parameterizations (Section 4(a)-(f))
- Discrete categorical softmax model (Section 3(b))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit, gammaln, logsumexp

from natural_descent.information import discrete_kl_divergence, gaussian_kl_divergence
from natural_descent.types import FloatArray

GaussianParam = Literal["mean_std", "mean_log_std", "mean_var", "natural"]


@dataclass
class QuadraticObjective:
    """Convex quadratic objective ``f(theta) = 0.5 * theta^T A theta - b^T theta + c``.

    Assumes ``A`` is symmetric positive definite so the unique global minimizer satisfies
    ``A theta* = b``.
    """

    A: FloatArray
    b: FloatArray
    c: float = 0.0

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=np.float64)
        self.b = np.asarray(self.b, dtype=np.float64)
        if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]:
            raise ValueError(f"A must be square, got shape {self.A.shape}.")
        if not np.allclose(self.A, self.A.T, atol=1e-10):
            raise ValueError("A must be symmetric.")
        if self.b.shape != (self.A.shape[0],):
            raise ValueError(f"b must have shape ({self.A.shape[0]},), got {self.b.shape}.")

    def value(self, theta: FloatArray) -> float:
        t = np.asarray(theta, dtype=np.float64)
        return float(0.5 * t @ self.A @ t - self.b @ t + self.c)

    def gradient(self, theta: FloatArray) -> FloatArray:
        t = np.asarray(theta, dtype=np.float64)
        return self.A @ t - self.b

    def hessian(self, theta: FloatArray) -> FloatArray:
        del theta
        return self.A.copy()

    def exact_minimizer(self) -> FloatArray:
        """Return closed-form global minimizer ``theta* = A^{-1} b``."""
        return np.linalg.solve(self.A, self.b)

    def condition_number(self) -> float:
        """Return spectral condition number ``lambda_max(A) / lambda_min(A)``."""
        eigvals = np.linalg.eigvalsh(self.A)
        return float(eigvals[-1] / eigvals[0])


@dataclass
class RosenbrockObjective:
    """Classic 2D non-convex curved valley ``f(x, y) = (a - x)^2 + b * (y - x^2)^2``."""

    a: float = 1.0
    b: float = 100.0

    def value(self, theta: FloatArray) -> float:
        x, y = float(theta[0]), float(theta[1])
        return float((self.a - x) ** 2 + self.b * (y - x * x) ** 2)

    def gradient(self, theta: FloatArray) -> FloatArray:
        x, y = float(theta[0]), float(theta[1])
        dx = -2.0 * (self.a - x) - 4.0 * self.b * x * (y - x * x)
        dy = 2.0 * self.b * (y - x * x)
        return np.array([dx, dy], dtype=np.float64)

    def hessian(self, theta: FloatArray) -> FloatArray:
        x, y = float(theta[0]), float(theta[1])
        h11 = 2.0 - 4.0 * self.b * (y - 3.0 * x * x)
        h12 = -4.0 * self.b * x
        h22 = 2.0 * self.b
        return np.array([[h11, h12], [h12, h22]], dtype=np.float64)

    def exact_minimizer(self) -> FloatArray:
        return np.array([self.a, self.a * self.a], dtype=np.float64)


@dataclass
class Smooth1DConvexObjective:
    """Strictly convex non-quadratic 1D function illustrating Newton's quadratic-bowl steps.

    Defined by ``f(theta) = 0.5 * exp(0.8 * theta) + 0.5 * exp(-0.8 * theta) + 0.25 * theta^2 - 0.6 * theta``.
    """

    def value(self, theta: FloatArray) -> float:
        x = float(np.asarray(theta, dtype=np.float64).reshape(-1)[0])
        return float(0.5 * np.exp(0.8 * x) + 0.5 * np.exp(-0.8 * x) + 0.25 * x * x - 0.6 * x)

    def gradient(self, theta: FloatArray) -> FloatArray:
        x = float(np.asarray(theta, dtype=np.float64).reshape(-1)[0])
        g = 0.4 * np.exp(0.8 * x) - 0.4 * np.exp(-0.8 * x) + 0.5 * x - 0.6
        return np.array([g], dtype=np.float64)

    def hessian(self, theta: FloatArray) -> FloatArray:
        x = float(np.asarray(theta, dtype=np.float64).reshape(-1)[0])
        h = 0.32 * np.exp(0.8 * x) + 0.32 * np.exp(-0.8 * x) + 0.5
        return np.array([[h]], dtype=np.float64)


class LinearRegressionModel:
    """Linear regression (Gaussian canonical GLM) and Normal Equation from Appendix A.

    Loss (Appendix A):
        ``J(theta) = 0.5 * ||X theta - y||_2^2``
    Probabilistic model:
        ``y^(i) | x^(i) ~ N(theta^T x^(i), sigma^2)``
    Log-likelihood:
        ``l(theta) = -0.5 * m * ln(2 * pi * sigma^2) - (1 / (2 * sigma^2)) * ||X theta - y||_2^2``
    """

    def __init__(self, X: ArrayLike, y: ArrayLike, sigma: float = 1.0) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64).reshape(-1)
        if self.X.ndim != 2:
            raise ValueError(f"X must be 2D of shape (m, n), got {self.X.shape}.")
        if self.y.shape[0] != self.X.shape[0]:
            raise ValueError("Number of rows in X must match length of y.")
        if sigma <= 0.0:
            raise ValueError(f"Noise std sigma must be positive, got {sigma}.")
        self.sigma = float(sigma)
        self.m, self.n = self.X.shape

    # --- Appendix A: Sum-of-squared-errors minimization view ---

    def value(self, theta: FloatArray) -> float:
        """Evaluate Appendix A squared-error loss ``J(theta) = 0.5 * ||X theta - y||_2^2``."""
        r = self.X @ np.asarray(theta, dtype=np.float64) - self.y
        return float(0.5 * (r @ r))

    def gradient(self, theta: FloatArray) -> FloatArray:
        """Evaluate Appendix A gradient ``nabla J(theta) = X^T X theta - X^T y``."""
        r = self.X @ np.asarray(theta, dtype=np.float64) - self.y
        return self.X.T @ r

    def minibatch_gradient(self, theta: FloatArray, indices: ArrayLike) -> FloatArray:
        """Evaluate rescaled mini-batch gradient for Appendix A loss."""
        idx = np.asarray(indices, dtype=np.int64)
        xb = self.X[idx]
        yb = self.y[idx]
        rb = xb @ np.asarray(theta, dtype=np.float64) - yb
        return (self.m / float(idx.size)) * (xb.T @ rb)

    def loss_hessian(self, theta: FloatArray) -> FloatArray:
        """Evaluate Appendix A Hessian ``nabla^2 J(theta) = X^T X``."""
        del theta
        return self.X.T @ self.X

    def normal_equation(self) -> FloatArray:
        """Solve the Normal Equation ``X^T X theta* = X^T y`` (Appendix A)."""
        gram = self.X.T @ self.X
        rhs = self.X.T @ self.y
        return np.linalg.solve(gram, rhs)

    # --- Probabilistic Gaussian GLM view (Section 4(f)) ---

    def log_likelihood(self, theta: FloatArray) -> float:
        r = self.X @ np.asarray(theta, dtype=np.float64) - self.y
        var = self.sigma * self.sigma
        return float(-0.5 * self.m * np.log(2.0 * np.pi * var) - 0.5 * (r @ r) / var)

    def score(self, theta: FloatArray) -> FloatArray:
        r = self.X @ np.asarray(theta, dtype=np.float64) - self.y
        return -(self.X.T @ r) / (self.sigma * self.sigma)

    def per_sample_scores(self, theta: FloatArray) -> FloatArray:
        r = self.y - self.X @ np.asarray(theta, dtype=np.float64)
        return (r[:, None] / (self.sigma * self.sigma)) * self.X

    def hessian(self, theta: FloatArray) -> FloatArray:
        """Log-likelihood Hessian ``H(theta) = -(1 / sigma^2) X^T X`` (independent of y)."""
        del theta
        return -(self.X.T @ self.X) / (self.sigma * self.sigma)

    def fisher_information(self, theta: FloatArray) -> FloatArray:
        """Exact Fisher information ``I(theta) = (1 / sigma^2) X^T X = -H(theta)``."""
        del theta
        return (self.X.T @ self.X) / (self.sigma * self.sigma)

    def empirical_fisher(self, theta: FloatArray) -> FloatArray:
        scores = self.per_sample_scores(theta)
        return scores.T @ scores

    def kl_divergence(self, theta_p: FloatArray, theta_q: FloatArray) -> float:
        """Exact joint conditional KL ``sum_i D_KL(p(y|x_i; theta_p) || p(y|x_i; theta_q))``."""
        diff = self.X @ (
            np.asarray(theta_p, dtype=np.float64) - np.asarray(theta_q, dtype=np.float64)
        )
        return float(0.5 * (diff @ diff) / (self.sigma * self.sigma))


class LogisticRegressionModel:
    """Binary Logistic Regression (Bernoulli GLM with canonical logit link).

    Demonstrates Section 4(f): because ``H(theta) = -X^T diag(mu * (1 - mu)) X`` does not
    depend on the labels ``y``, we have ``I(theta) = -E[H(theta)] = -H(theta)``, so Newton's
    method and Natural Gradient produce identical update directions.
    """

    def __init__(self, X: ArrayLike, y: ArrayLike, l2_reg: float = 0.0) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64).reshape(-1)
        if self.X.ndim != 2:
            raise ValueError(f"X must be 2D of shape (m, n), got {self.X.shape}.")
        if self.y.shape[0] != self.X.shape[0]:
            raise ValueError("Number of rows in X must match length of y.")
        if np.any((self.y < 0.0) | (self.y > 1.0)):
            raise ValueError("Targets y for logistic regression must lie in [0, 1].")
        if l2_reg < 0.0:
            raise ValueError("l2_reg must be non-negative.")
        self.l2_reg = float(l2_reg)
        self.m, self.n = self.X.shape

    def predict_proba(self, theta: FloatArray) -> FloatArray:
        return expit(self.X @ np.asarray(theta, dtype=np.float64))

    def log_likelihood(self, theta: FloatArray) -> float:
        t = np.asarray(theta, dtype=np.float64)
        z = self.X @ t
        ll = float(np.sum(self.y * z - np.logaddexp(0.0, z)))
        if self.l2_reg > 0.0:
            ll -= 0.5 * self.l2_reg * float(t @ t)
        return ll

    def score(self, theta: FloatArray) -> FloatArray:
        t = np.asarray(theta, dtype=np.float64)
        mu = expit(self.X @ t)
        grad = self.X.T @ (self.y - mu)
        if self.l2_reg > 0.0:
            grad = grad - self.l2_reg * t
        return grad

    def per_sample_scores(self, theta: FloatArray) -> FloatArray:
        t = np.asarray(theta, dtype=np.float64)
        mu = expit(self.X @ t)
        scores = (self.y - mu)[:, None] * self.X
        if self.l2_reg > 0.0:
            scores = scores - (self.l2_reg / self.m) * t[None, :]
        return scores

    def hessian(self, theta: FloatArray) -> FloatArray:
        t = np.asarray(theta, dtype=np.float64)
        mu = expit(self.X @ t)
        w = mu * (1.0 - mu)
        h = -(self.X.T * w) @ self.X
        if self.l2_reg > 0.0:
            h = h - self.l2_reg * np.eye(self.n)
        return h

    def fisher_information(self, theta: FloatArray) -> FloatArray:
        """Exact Fisher information ``I(theta) = X^T diag(mu (1 - mu)) X`` (+ L2 prior curvature)."""
        return -self.hessian(theta)

    def empirical_fisher(self, theta: FloatArray) -> FloatArray:
        scores = self.per_sample_scores(theta)
        return scores.T @ scores

    def kl_divergence(self, theta_p: FloatArray, theta_q: FloatArray) -> float:
        """Exact sum of Bernoulli KL divergences across all design points ``x^(i)``."""
        eps = 1e-15
        p = np.clip(self.predict_proba(theta_p), eps, 1.0 - eps)
        q = np.clip(self.predict_proba(theta_q), eps, 1.0 - eps)
        kl_vec = p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))
        return float(np.sum(np.maximum(kl_vec, 0.0)))

    # Minimization interface (negative log-likelihood)
    def value(self, theta: FloatArray) -> float:
        return -self.log_likelihood(theta)

    def gradient(self, theta: FloatArray) -> FloatArray:
        return -self.score(theta)

    def minibatch_gradient(self, theta: FloatArray, indices: ArrayLike) -> FloatArray:
        t = np.asarray(theta, dtype=np.float64)
        idx = np.asarray(indices, dtype=np.int64)
        xb = self.X[idx]
        yb = self.y[idx]
        mub = expit(xb @ t)
        grad = (self.m / float(idx.size)) * (xb.T @ (mub - yb))
        if self.l2_reg > 0.0:
            grad = grad + self.l2_reg * t
        return grad

    def nll_hessian(self, theta: FloatArray) -> FloatArray:
        return -self.hessian(theta)


class PoissonRegressionModel:
    """Poisson Regression (Poisson GLM with canonical log link).

    Second canonical GLM verifying Section 4(f):
    ``H(theta) = -X^T diag(exp(X theta)) X = -I(theta)``, independent of observed counts ``y``.
    """

    def __init__(self, X: ArrayLike, y: ArrayLike) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64).reshape(-1)
        if self.X.ndim != 2:
            raise ValueError(f"X must be 2D of shape (m, n), got {self.X.shape}.")
        if self.y.shape[0] != self.X.shape[0]:
            raise ValueError("Number of rows in X must match length of y.")
        if np.any(self.y < 0.0):
            raise ValueError("Poisson counts y must be non-negative.")
        self.m, self.n = self.X.shape
        self._log_fact_sum = float(np.sum(gammaln(self.y + 1.0)))

    def _rates(self, theta: FloatArray) -> tuple[FloatArray, FloatArray]:
        z = np.clip(self.X @ np.asarray(theta, dtype=np.float64), -30.0, 30.0)
        return z, np.exp(z)

    def log_likelihood(self, theta: FloatArray) -> float:
        z, lam = self._rates(theta)
        return float(np.sum(self.y * z - lam) - self._log_fact_sum)

    def score(self, theta: FloatArray) -> FloatArray:
        _, lam = self._rates(theta)
        return self.X.T @ (self.y - lam)

    def per_sample_scores(self, theta: FloatArray) -> FloatArray:
        _, lam = self._rates(theta)
        return (self.y - lam)[:, None] * self.X

    def hessian(self, theta: FloatArray) -> FloatArray:
        _, lam = self._rates(theta)
        return -(self.X.T * lam) @ self.X

    def fisher_information(self, theta: FloatArray) -> FloatArray:
        return -self.hessian(theta)

    def empirical_fisher(self, theta: FloatArray) -> FloatArray:
        scores = self.per_sample_scores(theta)
        return scores.T @ scores

    def kl_divergence(self, theta_p: FloatArray, theta_q: FloatArray) -> float:
        zp, lp = self._rates(theta_p)
        zq, lq = self._rates(theta_q)
        kl_vec = lp * (zp - zq) - lp + lq
        return float(np.sum(np.maximum(kl_vec, 0.0)))

    def value(self, theta: FloatArray) -> float:
        return -self.log_likelihood(theta)

    def gradient(self, theta: FloatArray) -> FloatArray:
        return -self.score(theta)


class GaussianLocationScaleModel:
    """1D Gaussian model ``N(mu, sigma^2)`` under four parameterizations.

    Directly validates Section 4:
    - Score zero-mean identity (Section 4(a))
    - Fisher information covariance and negative expected Hessian identities (Section 4(b)-(c))
    - Quadratic KL approximation ``D_KL(p_theta || p_{theta+d}) ~ 0.5 d^T I(theta) d`` (Section 4(d))
    - Reparameterization invariance of KL divergence and Natural Gradient vs non-invariance of GD
    - Divergence between observed Hessian and Fisher matrix outside canonical GLMs (Section 4(f))

    Supported parameterizations:
    - ``"mean_std"``: ``theta = (mu, sigma)`` with ``sigma > 0``
    - ``"mean_log_std"``: ``theta = (mu, log(sigma))``
    - ``"mean_var"``: ``theta = (mu, sigma^2)`` with ``sigma^2 > 0``
    - ``"natural"``: ``theta = (mu / sigma^2, -1 / (2 * sigma^2))`` with ``eta_2 < 0``
    """

    def __init__(
        self,
        data: ArrayLike,
        parameterization: GaussianParam = "mean_std",
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64).reshape(-1)
        if self.data.size == 0:
            raise ValueError("data must be non-empty.")
        if parameterization not in ("mean_std", "mean_log_std", "mean_var", "natural"):
            raise ValueError(f"Unsupported parameterization: {parameterization}")
        self.parameterization: GaussianParam = parameterization
        self.m = int(self.data.size)

    def to_mean_std(self, theta: FloatArray) -> tuple[float, float]:
        """Map parameter vector ``theta`` to canonical moments ``(mu, sigma)``."""
        t = np.asarray(theta, dtype=np.float64).reshape(-1)
        if t.size != 2:
            raise ValueError(f"Expected 2D parameter vector, got shape {t.shape}.")
        if self.parameterization == "mean_std":
            mu, sigma = float(t[0]), float(t[1])
        elif self.parameterization == "mean_log_std":
            mu, sigma = float(t[0]), float(np.exp(t[1]))
        elif self.parameterization == "mean_var":
            mu, var = float(t[0]), float(t[1])
            if var <= 0.0:
                raise ValueError(f"Variance must be positive, got {var}.")
            sigma = float(np.sqrt(var))
        else:  # "natural"
            eta1, eta2 = float(t[0]), float(t[1])
            if eta2 >= 0.0:
                raise ValueError(f"Natural parameter eta_2 must be negative, got {eta2}.")
            var = -0.5 / eta2
            sigma = float(np.sqrt(var))
            mu = float(eta1 * var)
        if sigma <= 0.0 or not np.isfinite(sigma):
            raise ValueError(f"Invalid sigma={sigma} for theta={t}.")
        return mu, sigma

    def from_mean_std(self, mu: float, sigma: float) -> FloatArray:
        """Map ``(mu, sigma)`` into this model's parameter coordinates."""
        if sigma <= 0.0:
            raise ValueError(f"sigma must be positive, got {sigma}.")
        if self.parameterization == "mean_std":
            return np.array([mu, sigma], dtype=np.float64)
        if self.parameterization == "mean_log_std":
            return np.array([mu, np.log(sigma)], dtype=np.float64)
        if self.parameterization == "mean_var":
            return np.array([mu, sigma * sigma], dtype=np.float64)
        var = sigma * sigma
        return np.array([mu / var, -0.5 / var], dtype=np.float64)

    def mle_mean_std(self) -> tuple[float, float]:
        """Return closed-form MLE ``(mu_hat, sigma_hat)`` on ``self.data``."""
        mu_hat = float(np.mean(self.data))
        sigma_hat = float(np.sqrt(np.mean((self.data - mu_hat) ** 2)))
        return mu_hat, sigma_hat

    def mle(self) -> FloatArray:
        """Return closed-form MLE in this model's parameterization."""
        mu_hat, sigma_hat = self.mle_mean_std()
        return self.from_mean_std(mu_hat, sigma_hat)

    def log_pdf(self, y: ArrayLike, theta: FloatArray) -> FloatArray:
        """Evaluate ``log p(y; theta)`` elementwise."""
        mu, sigma = self.to_mean_std(theta)
        y_arr = np.asarray(y, dtype=np.float64)
        return -0.5 * np.log(2.0 * np.pi) - np.log(sigma) - 0.5 * ((y_arr - mu) / sigma) ** 2

    def score_samples(self, y: ArrayLike, theta: FloatArray) -> FloatArray:
        """Evaluate score ``nabla_theta log p(y_i; theta)`` for arbitrary observations ``y``."""
        mu, sigma = self.to_mean_std(theta)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        diff = y_arr - mu
        var = sigma * sigma

        if self.parameterization == "mean_std":
            d_mu = diff / var
            d_sigma = -1.0 / sigma + (diff * diff) / (var * sigma)
            return np.column_stack([d_mu, d_sigma])
        if self.parameterization == "mean_log_std":
            d_mu = diff / var
            d_rho = -1.0 + (diff * diff) / var
            return np.column_stack([d_mu, d_rho])
        if self.parameterization == "mean_var":
            d_mu = diff / var
            d_v = -0.5 / var + 0.5 * (diff * diff) / (var * var)
            return np.column_stack([d_mu, d_v])
        # natural parameterization: log p(y; eta) = -0.5 ln(2 pi) + eta_1 y + eta_2 y^2 - A(eta)
        d_eta1 = y_arr - mu
        d_eta2 = y_arr * y_arr - (mu * mu + var)
        return np.column_stack([d_eta1, d_eta2])

    def hessian_samples(self, y: ArrayLike, theta: FloatArray) -> FloatArray:
        """Evaluate average Hessian ``(1/k) sum_i nabla_theta^2 log p(y_i; theta)``."""
        mu, sigma = self.to_mean_std(theta)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        diff = y_arr - mu
        m1 = float(np.mean(diff))
        m2 = float(np.mean(diff * diff))
        var = sigma * sigma

        if self.parameterization == "mean_std":
            h11 = -1.0 / var
            h12 = -2.0 * m1 / (var * sigma)
            h22 = 1.0 / var - 3.0 * m2 / (var * var)
            return np.array([[h11, h12], [h12, h22]], dtype=np.float64)
        if self.parameterization == "mean_log_std":
            h11 = -1.0 / var
            h12 = -2.0 * m1 / var
            h22 = -2.0 * m2 / var
            return np.array([[h11, h12], [h12, h22]], dtype=np.float64)
        if self.parameterization == "mean_var":
            h11 = -1.0 / var
            h12 = -m1 / (var * var)
            h22 = 0.5 / (var * var) - m2 / (var * var * var)
            return np.array([[h11, h12], [h12, h22]], dtype=np.float64)
        # natural parameterization: Hessian is -nabla^2 A(eta) = -I(eta) (independent of y!)
        return -self.fisher_information(theta)

    # --- StatisticalModel interface (average log-likelihood matching single-dist KL/FIM) ---

    def log_likelihood(self, theta: FloatArray) -> float:
        """Return average log-likelihood ``(1/m) sum_i log p(y^(i); theta)``."""
        return float(np.mean(self.log_pdf(self.data, theta)))

    def score(self, theta: FloatArray) -> FloatArray:
        """Return gradient of average log-likelihood."""
        return np.mean(self.score_samples(self.data, theta), axis=0)

    def per_sample_scores(self, theta: FloatArray) -> FloatArray:
        return self.score_samples(self.data, theta)

    def hessian(self, theta: FloatArray) -> FloatArray:
        return self.hessian_samples(self.data, theta)

    def fisher_information(self, theta: FloatArray) -> FloatArray:
        """Exact single-observation Fisher information matrix ``I(theta)``."""
        mu, sigma = self.to_mean_std(theta)
        var = sigma * sigma
        if self.parameterization == "mean_std":
            return np.array([[1.0 / var, 0.0], [0.0, 2.0 / var]], dtype=np.float64)
        if self.parameterization == "mean_log_std":
            return np.array([[1.0 / var, 0.0], [0.0, 2.0]], dtype=np.float64)
        if self.parameterization == "mean_var":
            return np.array([[1.0 / var, 0.0], [0.0, 0.5 / (var * var)]], dtype=np.float64)
        return np.array(
            [
                [var, 2.0 * mu * var],
                [2.0 * mu * var, 4.0 * mu * mu * var + 2.0 * var * var],
            ],
            dtype=np.float64,
        )

    def empirical_fisher(self, theta: FloatArray) -> FloatArray:
        """Sample average empirical Fisher ``(1/m) sum_i s_i s_i^T``."""
        scores = self.per_sample_scores(theta)
        return (scores.T @ scores) / float(self.m)

    def kl_divergence(self, theta_p: FloatArray, theta_q: FloatArray) -> float:
        """Exact KL divergence ``D_KL(p_{theta_p} || p_{theta_q})`` (parameterization-invariant)."""
        mu_p, sigma_p = self.to_mean_std(theta_p)
        mu_q, sigma_q = self.to_mean_std(theta_q)
        return gaussian_kl_divergence(mu_p, sigma_p, mu_q, sigma_q)

    def is_valid_parameter(self, theta: FloatArray) -> bool:
        """Return whether ``theta`` lies in the open valid parameter domain."""
        try:
            self.to_mean_std(theta)
        except ValueError:
            return False
        return True

    def value(self, theta: FloatArray) -> float:
        return -self.log_likelihood(theta)

    def gradient(self, theta: FloatArray) -> FloatArray:
        return -self.score(theta)


class CategoricalSoftmaxModel:
    """Discrete categorical model ``P_theta(x = k) = softmax(theta)_k`` for Section 3(b).

    Uses ``K - 1`` free logits ``theta in R^{K-1}`` with the final logit fixed at ``0``
    so the Fisher information matrix is strictly positive definite (identifiable).
    """

    def __init__(self, samples: ArrayLike, num_categories: int) -> None:
        self.samples = np.asarray(samples, dtype=np.int64).reshape(-1)
        if self.samples.size == 0:
            raise ValueError("samples must be non-empty.")
        if num_categories < 2:
            raise ValueError("num_categories must be at least 2.")
        self.k = int(num_categories)
        self.m = int(self.samples.size)
        counts = np.bincount(self.samples, minlength=self.k).astype(np.float64)
        self.empirical_probs = counts / float(self.m)

    def probabilities(self, theta: FloatArray) -> FloatArray:
        """Compute full probability vector of length ``K`` from ``K - 1`` free logits."""
        t = np.asarray(theta, dtype=np.float64).reshape(-1)
        if t.size != self.k - 1:
            raise ValueError(f"Expected {self.k - 1} logits, got {t.size}.")
        logits = np.concatenate([t, np.zeros(1, dtype=np.float64)])
        log_p = logits - logsumexp(logits)
        return np.exp(log_p)

    def log_likelihood(self, theta: FloatArray) -> float:
        """Total log-likelihood ``sum_{i=1}^m log P_theta(x^(i))``."""
        p = self.probabilities(theta)
        return float(np.sum(np.log(np.clip(p[self.samples], 1e-300, 1.0))))

    def average_log_likelihood(self, theta: FloatArray) -> float:
        return self.log_likelihood(theta) / float(self.m)

    def kl_from_empirical(self, theta: FloatArray) -> float:
        """Compute ``D_KL(P_hat || P_theta)`` from Section 3(b)."""
        return discrete_kl_divergence(self.empirical_probs, self.probabilities(theta))

    def score(self, theta: FloatArray) -> FloatArray:
        """Gradient of average log-likelihood with respect to free logits."""
        p = self.probabilities(theta)[:-1]
        return self.empirical_probs[:-1] - p

    def hessian(self, theta: FloatArray) -> FloatArray:
        p = self.probabilities(theta)[:-1]
        return -(np.diag(p) - np.outer(p, p))

    def fisher_information(self, theta: FloatArray) -> FloatArray:
        return -self.hessian(theta)

    def per_sample_scores(self, theta: FloatArray) -> FloatArray:
        p = self.probabilities(theta)[:-1]
        one_hot = np.zeros((self.m, self.k - 1), dtype=np.float64)
        mask = self.samples < self.k - 1
        one_hot[mask, self.samples[mask]] = 1.0
        return one_hot - p[None, :]

    def empirical_fisher(self, theta: FloatArray) -> FloatArray:
        scores = self.per_sample_scores(theta)
        return (scores.T @ scores) / float(self.m)

    def kl_divergence(self, theta_p: FloatArray, theta_q: FloatArray) -> float:
        return discrete_kl_divergence(self.probabilities(theta_p), self.probabilities(theta_q))
