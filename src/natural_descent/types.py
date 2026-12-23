"""Core data structures and protocols for optimization and statistical modeling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class OptimizationResult:
    """Immutable record returned by every optimization algorithm.

    Attributes:
        theta: Final parameter vector of shape ``(n,)``.
        objective: Final objective value (loss for minimization, log-likelihood for maximization).
        grad_norm: Euclidean norm of the gradient at ``theta``.
        iterations: Number of parameter updates performed.
        converged: Whether the stopping tolerance on the gradient norm was reached.
        trajectory: Sequence of parameter vectors of shape ``(iterations + 1, n)``.
        objectives: Objective values along the trajectory of shape ``(iterations + 1,)``.
        grad_norms: Euclidean gradient norms along the trajectory of shape ``(iterations + 1,)``.
        step_sizes: Effective scalar step size applied at each update of shape ``(iterations,)``.
        kl_steps: Optional exact KL divergence ``D_KL(p_{theta_k} || p_{theta_{k+1}})`` per step.
        optimizer_name: Human-readable identifier of the optimizer.
        metadata: Optional auxiliary diagnostics recorded by the optimizer.
    """

    theta: FloatArray
    objective: float
    grad_norm: float
    iterations: int
    converged: bool
    trajectory: FloatArray
    objectives: FloatArray
    grad_norms: FloatArray
    step_sizes: FloatArray
    kl_steps: FloatArray | None = None
    optimizer_name: str = ""
    metadata: dict[str, float | str | bool] = field(default_factory=dict)


@runtime_checkable
class DifferentiableObjective(Protocol):
    """Protocol for scalar objectives ``f: R^n -> R`` minimized by first/second-order methods."""

    def value(self, theta: FloatArray) -> float:
        """Evaluate scalar objective ``f(theta)``."""
        ...

    def gradient(self, theta: FloatArray) -> FloatArray:
        """Evaluate gradient ``nabla f(theta)`` of shape ``(n,)``."""
        ...


@runtime_checkable
class TwiceDifferentiableObjective(DifferentiableObjective, Protocol):
    """Protocol for twice-differentiable objectives providing an exact Hessian."""

    def hessian(self, theta: FloatArray) -> FloatArray:
        """Evaluate Hessian matrix ``nabla^2 f(theta)`` of shape ``(n, n)``."""
        ...


@runtime_checkable
class StatisticalModel(Protocol):
    """Protocol for parametric probabilistic models ``p(y; theta)``."""

    def log_likelihood(self, theta: FloatArray) -> float:
        """Evaluate log-likelihood ``l(theta)``."""
        ...

    def score(self, theta: FloatArray) -> FloatArray:
        """Evaluate score vector ``nabla_theta l(theta)``."""
        ...

    def per_sample_scores(self, theta: FloatArray) -> FloatArray:
        """Evaluate per-sample score matrix of shape ``(m, n)``."""
        ...

    def hessian(self, theta: FloatArray) -> FloatArray:
        """Evaluate Hessian of the log-likelihood ``nabla_theta^2 l(theta)``."""
        ...

    def fisher_information(self, theta: FloatArray) -> FloatArray:
        """Evaluate exact Fisher information matrix ``I(theta)``."""
        ...

    def empirical_fisher(self, theta: FloatArray) -> FloatArray:
        """Evaluate empirical Fisher information matrix from observed scores."""
        ...

    def kl_divergence(self, theta_p: FloatArray, theta_q: FloatArray) -> float:
        """Evaluate exact KL divergence ``D_KL(p_{theta_p} || p_{theta_q})``."""
        ...
