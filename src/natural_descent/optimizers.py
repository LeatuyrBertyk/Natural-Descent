"""Optimization algorithms corresponding to Sections 1, 2, 4, and 5 of optimization_in_ml.pdf.

Implements:
- Section 1: Gradient Descent / Ascent (batch, mini-batch, stochastic)
- Section 2: Newton's Method (pure and damped with backtracking line search)
- Section 4: Natural Gradient Descent (exact KL trust-region Lagrange solution & fixed-step)
- Section 5: Adaptive Optimizers (AdaGrad, RMSProp, Adam, AdamW)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from natural_descent.types import (
    DifferentiableObjective,
    FloatArray,
    OptimizationResult,
    StatisticalModel,
)


def _ensure_1d(theta: ArrayLike) -> FloatArray:
    arr = np.asarray(theta, dtype=np.float64).copy()
    if arr.ndim != 1:
        raise ValueError(f"Parameter vector theta must be 1D, got shape {arr.shape}.")
    return arr


def _solve_spd_or_linear(
    matrix: FloatArray, rhs: FloatArray, damping: float = 0.0
) -> FloatArray:
    """Solve ``(matrix + damping * I) x = rhs`` with safe numerical fallback."""
    n = matrix.shape[0]
    system = matrix + damping * np.eye(n, dtype=np.float64) if damping > 0.0 else matrix
    try:
        return np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(system, rhs, rcond=None)[0]


def natural_gradient_step(
    score: ArrayLike,
    fisher: ArrayLike,
    kl_budget: float,
    *,
    damping: float = 0.0,
    cap_unit_step: bool = False,
) -> tuple[FloatArray, float]:
    """Compute the exact KL-constrained Natural Gradient step from Section 4(e).

    Solves the linearized Lagrangian problem:
        ``max_d  score^T d   subject to   0.5 * d^T I(theta) d = c``
    yielding:
        ``lambda = sqrt((score^T I(theta)^{-1} score) / (2 * c))``
        ``d*     = (1 / lambda) * I(theta)^{-1} score``

    Args:
        score: Gradient of log-likelihood ``nabla_theta l(theta)``.
        fisher: Fisher information matrix ``I(theta)`` of shape ``(n, n)``.
        kl_budget: Target KL divergence radius ``c > 0``.
        damping: Optional Tikhonov damping added to ``I(theta)``.
        cap_unit_step: If True, caps ``1 / lambda`` at ``1.0`` so steps do not overshoot
            the optimum when ``0.5 * score^T I^{-1} score < c``.

    Returns:
        Tuple ``(d_star, lagrange_multiplier)``.
    """
    if kl_budget <= 0.0:
        raise ValueError(f"kl_budget c must be strictly positive, got {kl_budget}.")
    g = _ensure_1d(score)
    fim = np.asarray(fisher, dtype=np.float64)
    natural_dir = _solve_spd_or_linear(fim, g, damping=damping)
    quad_form = float(g @ natural_dir)
    if quad_form <= 1e-30:
        return np.zeros_like(g), float(np.inf)
    lam = float(np.sqrt(quad_form / (2.0 * kl_budget)))
    inv_lam = min(1.0, 1.0 / lam) if cap_unit_step else (1.0 / lam)
    return inv_lam * natural_dir, lam


@dataclass
class GradientDescent:
    """First-order Gradient Descent / Ascent (Section 1).

    Update rule:
        ``theta_{k+1} = theta_k - alpha * nabla f(theta_k)``  (``mode="minimize"``)
        ``theta_{k+1} = theta_k + alpha * nabla l(theta_k)``  (``mode="maximize"``)

    Supports batch (``batch_size=None``), mini-batch (``batch_size=32``), and
    stochastic (``batch_size=1``) updates when the objective provides
    ``minibatch_gradient(theta, indices)`` and sample count ``m``.
    """

    learning_rate: float = 0.01
    max_iter: int = 1000
    tol: float = 1e-8
    mode: Literal["minimize", "maximize"] = "minimize"
    batch_size: int | None = None
    seed: int = 0
    domain_backtrack: bool = False

    def optimize(
        self,
        objective: DifferentiableObjective | Any,
        theta0: ArrayLike,
    ) -> OptimizationResult:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be strictly positive.")
        if self.mode not in ("minimize", "maximize"):
            raise ValueError(f"mode must be 'minimize' or 'maximize', got {self.mode}.")

        theta = _ensure_1d(theta0)
        rng = np.random.default_rng(self.seed)

        def eval_obj(t: FloatArray) -> float:
            if self.mode == "maximize" and hasattr(objective, "log_likelihood"):
                return float(objective.log_likelihood(t))
            return float(objective.value(t))

        def eval_grad(t: FloatArray) -> FloatArray:
            if self.mode == "maximize" and hasattr(objective, "score"):
                return np.asarray(objective.score(t), dtype=np.float64)
            return np.asarray(objective.gradient(t), dtype=np.float64)

        has_kl = hasattr(objective, "kl_divergence")
        has_domain_check = hasattr(objective, "is_valid_parameter")

        trajectory = [theta.copy()]
        objectives = [eval_obj(theta)]
        g_full = eval_grad(theta)
        grad_norms = [float(np.linalg.norm(g_full))]
        step_sizes: list[float] = []
        kl_steps: list[float] = []

        converged = grad_norms[0] <= self.tol
        sign = 1.0 if self.mode == "maximize" else -1.0

        for _ in range(self.max_iter):
            if converged:
                break
            if self.batch_size is not None and hasattr(objective, "minibatch_gradient"):
                m = int(objective.m)
                b = min(self.batch_size, m)
                idx = rng.choice(m, size=b, replace=False)
                g_step = np.asarray(objective.minibatch_gradient(theta, idx), dtype=np.float64)
                if self.mode == "maximize":
                    g_step = -g_step
            else:
                g_step = g_full

            alpha = self.learning_rate
            theta_next = theta + sign * alpha * g_step

            if self.domain_backtrack and has_domain_check:
                while not objective.is_valid_parameter(theta_next) and alpha > 1e-12:
                    alpha *= 0.5
                    theta_next = theta + sign * alpha * g_step

            if not np.all(np.isfinite(theta_next)):
                break

            if has_kl:
                kl_steps.append(float(objective.kl_divergence(theta, theta_next)))

            theta = theta_next
            step_sizes.append(alpha)
            trajectory.append(theta.copy())
            objectives.append(eval_obj(theta))
            g_full = eval_grad(theta)
            gnorm = float(np.linalg.norm(g_full))
            grad_norms.append(gnorm)

            if gnorm <= self.tol:
                converged = True
                break

        return OptimizationResult(
            theta=theta,
            objective=objectives[-1],
            grad_norm=grad_norms[-1],
            iterations=len(step_sizes),
            converged=converged,
            trajectory=np.asarray(trajectory, dtype=np.float64),
            objectives=np.asarray(objectives, dtype=np.float64),
            grad_norms=np.asarray(grad_norms, dtype=np.float64),
            step_sizes=np.asarray(step_sizes, dtype=np.float64),
            kl_steps=np.asarray(kl_steps, dtype=np.float64) if has_kl else None,
            optimizer_name="GradientDescent",
            metadata={"learning_rate": self.learning_rate, "mode": self.mode},
        )


@dataclass
class NewtonMethod:
    """Second-order Newton's Method (Section 2 & Section 4(f)).

    Update rule:
        ``theta_{k+1} = theta_k - alpha_k * H(theta_k)^{-1} nabla f(theta_k)``

    With ``line_search=False`` and ``step_size=1.0``, executes the pure Newton step
    ``theta_{k+1} = theta_k - H(theta_k)^{-1} nabla f(theta_k)``.
    With ``line_search=True``, selects ``alpha_k in (0, 1]`` via Armijo backtracking.
    """

    max_iter: int = 100
    tol: float = 1e-10
    mode: Literal["minimize", "maximize"] = "minimize"
    step_size: float = 1.0
    line_search: bool = False
    armijo_c: float = 1e-4
    backtrack_beta: float = 0.5
    damping: float = 0.0

    def optimize(
        self,
        objective: Any,
        theta0: ArrayLike,
    ) -> OptimizationResult:
        if self.mode not in ("minimize", "maximize"):
            raise ValueError(f"mode must be 'minimize' or 'maximize', got {self.mode}.")

        theta = _ensure_1d(theta0)
        has_kl = hasattr(objective, "kl_divergence")
        has_domain_check = hasattr(objective, "is_valid_parameter")

        def eval_obj(t: FloatArray) -> float:
            if self.mode == "maximize" and hasattr(objective, "log_likelihood"):
                return float(objective.log_likelihood(t))
            return float(objective.value(t))

        def eval_grad(t: FloatArray) -> FloatArray:
            if self.mode == "maximize" and hasattr(objective, "score"):
                return np.asarray(objective.score(t), dtype=np.float64)
            return np.asarray(objective.gradient(t), dtype=np.float64)

        def eval_hess(t: FloatArray) -> FloatArray:
            if self.mode == "minimize" and hasattr(objective, "loss_hessian"):
                return np.asarray(objective.loss_hessian(t), dtype=np.float64)
            if self.mode == "minimize" and hasattr(objective, "nll_hessian"):
                return np.asarray(objective.nll_hessian(t), dtype=np.float64)
            return np.asarray(objective.hessian(t), dtype=np.float64)

        trajectory = [theta.copy()]
        f_curr = eval_obj(theta)
        objectives = [f_curr]
        g = eval_grad(theta)
        grad_norms = [float(np.linalg.norm(g))]
        step_sizes: list[float] = []
        kl_steps: list[float] = []

        converged = grad_norms[0] <= self.tol

        for _ in range(self.max_iter):
            if converged:
                break
            h_mat = eval_hess(theta)
            # Both minimize (H > 0) and maximize (H < 0) solve H d = -g
            if self.mode == "maximize":
                direction = _solve_spd_or_linear(h_mat, -g, damping=-self.damping)
            else:
                direction = _solve_spd_or_linear(h_mat, -g, damping=self.damping)

            alpha = self.step_size
            if self.line_search:
                directional_deriv = float(g @ direction)
                for _ in range(40):
                    cand = theta + alpha * direction
                    valid = (not has_domain_check) or objective.is_valid_parameter(cand)
                    if valid:
                        f_cand = eval_obj(cand)
                        if self.mode == "minimize":
                            if f_cand <= f_curr + self.armijo_c * alpha * directional_deriv:
                                break
                        elif f_cand >= f_curr + self.armijo_c * alpha * directional_deriv:
                            break
                    alpha *= self.backtrack_beta
            elif has_domain_check:
                while (
                    not objective.is_valid_parameter(theta + alpha * direction)
                    and alpha > 1e-12
                ):
                    alpha *= 0.5

            theta_next = theta + alpha * direction
            if not np.all(np.isfinite(theta_next)):
                break

            if has_kl:
                kl_steps.append(float(objective.kl_divergence(theta, theta_next)))

            theta = theta_next
            f_curr = eval_obj(theta)
            g = eval_grad(theta)
            gnorm = float(np.linalg.norm(g))

            step_sizes.append(alpha)
            trajectory.append(theta.copy())
            objectives.append(f_curr)
            grad_norms.append(gnorm)

            if gnorm <= self.tol:
                converged = True
                break

        return OptimizationResult(
            theta=theta,
            objective=objectives[-1],
            grad_norm=grad_norms[-1],
            iterations=len(step_sizes),
            converged=converged,
            trajectory=np.asarray(trajectory, dtype=np.float64),
            objectives=np.asarray(objectives, dtype=np.float64),
            grad_norms=np.asarray(grad_norms, dtype=np.float64),
            step_sizes=np.asarray(step_sizes, dtype=np.float64),
            kl_steps=np.asarray(kl_steps, dtype=np.float64) if has_kl else None,
            optimizer_name="NewtonMethod",
            metadata={"line_search": self.line_search, "mode": self.mode},
        )


@dataclass
class NaturalGradientDescent:
    """Natural Gradient optimizer maximizing log-likelihood ``l(theta)`` (Section 4(e)-(f)).

    Supports two step rules directly matching the paper:
    - ``step_rule="kl_trust_region"``: Section 4(e) constrained KL-divergence step
      ``d* = sqrt(2c / (g^T I^{-1} g)) I^{-1} g`` (with optional unit-step cap near MLE).
    - ``step_rule="fixed"``: Section 4(f) fixed step ``theta_{k+1} = theta_k + alpha I^{-1} g``.

    Supports three Fisher matrix choices bridging Section 4 and Section 5:
    - ``fisher_type="exact"``: Analytical expected Fisher ``I(theta)``.
    - ``fisher_type="empirical"``: Full empirical Fisher ``I_hat(theta)``.
    - ``fisher_type="diagonal_empirical"``: Diagonal empirical Fisher ``diag(I_hat(theta))``.
    """

    step_rule: Literal["kl_trust_region", "fixed"] = "kl_trust_region"
    kl_budget: float = 1e-2
    learning_rate: float = 0.1
    fisher_type: Literal["exact", "empirical", "diagonal_empirical"] = "exact"
    max_iter: int = 500
    tol: float = 1e-8
    damping: float = 1e-8
    cap_unit_step: bool = True

    def _compute_fisher(self, model: StatisticalModel, theta: FloatArray) -> FloatArray:
        if self.fisher_type == "exact":
            return np.asarray(model.fisher_information(theta), dtype=np.float64)
        emp = np.asarray(model.empirical_fisher(theta), dtype=np.float64)
        if self.fisher_type == "empirical":
            return emp
        if self.fisher_type == "diagonal_empirical":
            return np.diag(np.diag(emp))
        raise ValueError(f"Unsupported fisher_type: {self.fisher_type}")

    def optimize(
        self,
        model: StatisticalModel | Any,
        theta0: ArrayLike,
    ) -> OptimizationResult:
        theta = _ensure_1d(theta0)
        has_domain_check = hasattr(model, "is_valid_parameter")

        trajectory = [theta.copy()]
        objectives = [float(model.log_likelihood(theta))]
        g = np.asarray(model.score(theta), dtype=np.float64)
        grad_norms = [float(np.linalg.norm(g))]
        step_sizes: list[float] = []
        kl_steps: list[float] = []

        converged = grad_norms[0] <= self.tol

        for _ in range(self.max_iter):
            if converged:
                break
            fim = self._compute_fisher(model, theta)
            if self.step_rule == "kl_trust_region":
                step, lam = natural_gradient_step(
                    g,
                    fim,
                    self.kl_budget,
                    damping=self.damping,
                    cap_unit_step=self.cap_unit_step,
                )
                eff_scale = min(1.0, 1.0 / lam) if self.cap_unit_step else (1.0 / lam)
            elif self.step_rule == "fixed":
                nat_dir = _solve_spd_or_linear(fim, g, damping=self.damping)
                eff_scale = self.learning_rate
                step = eff_scale * nat_dir
            else:
                raise ValueError(f"Unsupported step_rule: {self.step_rule}")

            scale = 1.0
            theta_next = theta + step
            if has_domain_check:
                while not model.is_valid_parameter(theta_next) and scale > 1e-12:
                    scale *= 0.5
                    theta_next = theta + scale * step

            if not np.all(np.isfinite(theta_next)):
                break

            kl_steps.append(float(model.kl_divergence(theta, theta_next)))
            theta = theta_next
            step_sizes.append(eff_scale * scale)
            trajectory.append(theta.copy())
            objectives.append(float(model.log_likelihood(theta)))
            g = np.asarray(model.score(theta), dtype=np.float64)
            gnorm = float(np.linalg.norm(g))
            grad_norms.append(gnorm)

            if gnorm <= self.tol:
                converged = True
                break

        return OptimizationResult(
            theta=theta,
            objective=objectives[-1],
            grad_norm=grad_norms[-1],
            iterations=len(step_sizes),
            converged=converged,
            trajectory=np.asarray(trajectory, dtype=np.float64),
            objectives=np.asarray(objectives, dtype=np.float64),
            grad_norms=np.asarray(grad_norms, dtype=np.float64),
            step_sizes=np.asarray(step_sizes, dtype=np.float64),
            kl_steps=np.asarray(kl_steps, dtype=np.float64),
            optimizer_name=f"NaturalGradient({self.fisher_type})",
            metadata={
                "step_rule": self.step_rule,
                "fisher_type": self.fisher_type,
                "kl_budget": self.kl_budget,
            },
        )


def _run_adaptive_loop(
    *,
    name: str,
    objective: DifferentiableObjective | Any,
    theta0: ArrayLike,
    max_iter: int,
    tol: float,
    batch_size: int | None,
    seed: int,
    step_fn: Any,
) -> OptimizationResult:
    """Shared execution engine for Section 5 diagonal adaptive optimizers."""
    theta = _ensure_1d(theta0)
    rng = np.random.default_rng(seed)

    trajectory = [theta.copy()]
    objectives = [float(objective.value(theta))]
    g_full = np.asarray(objective.gradient(theta), dtype=np.float64)
    grad_norms = [float(np.linalg.norm(g_full))]
    step_sizes: list[float] = []

    converged = grad_norms[0] <= tol

    for t in range(1, max_iter + 1):
        if converged:
            break
        if batch_size is not None and hasattr(objective, "minibatch_gradient"):
            m = int(objective.m)
            b = min(batch_size, m)
            idx = rng.choice(m, size=b, replace=False)
            g_step = np.asarray(objective.minibatch_gradient(theta, idx), dtype=np.float64)
        else:
            g_step = g_full

        theta, eff_lr = step_fn(theta, g_step, t)
        if not np.all(np.isfinite(theta)):
            break

        step_sizes.append(eff_lr)
        trajectory.append(theta.copy())
        objectives.append(float(objective.value(theta)))
        g_full = np.asarray(objective.gradient(theta), dtype=np.float64)
        gnorm = float(np.linalg.norm(g_full))
        grad_norms.append(gnorm)

        if gnorm <= tol:
            converged = True
            break

    return OptimizationResult(
        theta=theta,
        objective=objectives[-1],
        grad_norm=grad_norms[-1],
        iterations=len(step_sizes),
        converged=converged,
        trajectory=np.asarray(trajectory, dtype=np.float64),
        objectives=np.asarray(objectives, dtype=np.float64),
        grad_norms=np.asarray(grad_norms, dtype=np.float64),
        step_sizes=np.asarray(step_sizes, dtype=np.float64),
        kl_steps=None,
        optimizer_name=name,
    )


@dataclass
class AdaGrad:
    """AdaGrad optimizer (Section 5): cumulative diagonal empirical Fisher preconditioner."""

    learning_rate: float = 0.1
    eps: float = 1e-8
    max_iter: int = 1000
    tol: float = 1e-8
    batch_size: int | None = None
    seed: int = 0

    def optimize(
        self, objective: DifferentiableObjective | Any, theta0: ArrayLike
    ) -> OptimizationResult:
        accum = np.zeros_like(_ensure_1d(theta0))

        def step(theta: FloatArray, g: FloatArray, t: int) -> tuple[FloatArray, float]:
            nonlocal accum
            del t
            accum = accum + g * g
            denom = np.sqrt(accum) + self.eps
            return theta - (self.learning_rate / denom) * g, self.learning_rate

        return _run_adaptive_loop(
            name="AdaGrad",
            objective=objective,
            theta0=theta0,
            max_iter=self.max_iter,
            tol=self.tol,
            batch_size=self.batch_size,
            seed=self.seed,
            step_fn=step,
        )


@dataclass
class RMSProp:
    """RMSProp optimizer (Section 5): exponentially weighted diagonal empirical Fisher."""

    learning_rate: float = 0.01
    beta: float = 0.9
    eps: float = 1e-8
    max_iter: int = 1000
    tol: float = 1e-8
    batch_size: int | None = None
    seed: int = 0

    def optimize(
        self, objective: DifferentiableObjective | Any, theta0: ArrayLike
    ) -> OptimizationResult:
        v = np.zeros_like(_ensure_1d(theta0))

        def step(theta: FloatArray, g: FloatArray, t: int) -> tuple[FloatArray, float]:
            nonlocal v
            del t
            v = self.beta * v + (1.0 - self.beta) * (g * g)
            return theta - (
                self.learning_rate / (np.sqrt(v) + self.eps)
            ) * g, self.learning_rate

        return _run_adaptive_loop(
            name="RMSProp",
            objective=objective,
            theta0=theta0,
            max_iter=self.max_iter,
            tol=self.tol,
            batch_size=self.batch_size,
            seed=self.seed,
            step_fn=step,
        )


@dataclass
class Adam:
    """Adam optimizer (Section 5): momentum + bias-corrected diagonal empirical Fisher."""

    learning_rate: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    max_iter: int = 1000
    tol: float = 1e-8
    batch_size: int | None = None
    seed: int = 0

    def optimize(
        self, objective: DifferentiableObjective | Any, theta0: ArrayLike
    ) -> OptimizationResult:
        m = np.zeros_like(_ensure_1d(theta0))
        v = np.zeros_like(_ensure_1d(theta0))

        def step(theta: FloatArray, g: FloatArray, t: int) -> tuple[FloatArray, float]:
            nonlocal m, v
            m = self.beta1 * m + (1.0 - self.beta1) * g
            v = self.beta2 * v + (1.0 - self.beta2) * (g * g)
            m_hat = m / (1.0 - self.beta1**t)
            v_hat = v / (1.0 - self.beta2**t)
            return theta - self.learning_rate * m_hat / (
                np.sqrt(v_hat) + self.eps
            ), self.learning_rate

        return _run_adaptive_loop(
            name="Adam",
            objective=objective,
            theta0=theta0,
            max_iter=self.max_iter,
            tol=self.tol,
            batch_size=self.batch_size,
            seed=self.seed,
            step_fn=step,
        )


@dataclass
class AdamW:
    """AdamW optimizer (Section 5): Adam with decoupled weight decay."""

    learning_rate: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 1e-4
    max_iter: int = 1000
    tol: float = 1e-8
    batch_size: int | None = None
    seed: int = 0

    def optimize(
        self, objective: DifferentiableObjective | Any, theta0: ArrayLike
    ) -> OptimizationResult:
        m = np.zeros_like(_ensure_1d(theta0))
        v = np.zeros_like(_ensure_1d(theta0))

        def step(theta: FloatArray, g: FloatArray, t: int) -> tuple[FloatArray, float]:
            nonlocal m, v
            m = self.beta1 * m + (1.0 - self.beta1) * g
            v = self.beta2 * v + (1.0 - self.beta2) * (g * g)
            m_hat = m / (1.0 - self.beta1**t)
            v_hat = v / (1.0 - self.beta2**t)
            decayed = theta * (1.0 - self.learning_rate * self.weight_decay)
            return decayed - self.learning_rate * m_hat / (
                np.sqrt(v_hat) + self.eps
            ), self.learning_rate

        return _run_adaptive_loop(
            name="AdamW",
            objective=objective,
            theta0=theta0,
            max_iter=self.max_iter,
            tol=self.tol,
            batch_size=self.batch_size,
            seed=self.seed,
            step_fn=step,
        )
