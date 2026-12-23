"""Information-theoretic quantities corresponding to Sections 3, 4, and Appendix B.

Implements discrete Shannon entropy, cross-entropy, KL divergence, empirical distributions,
and continuous differential entropy / KL divergence (including closed-form Gaussian results).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy import integrate

from natural_descent.types import FloatArray


def _to_probability_vector(p: ArrayLike, name: str = "p", atol: float = 1e-8) -> FloatArray:
    """Validate and convert an array-like input into a 1D discrete probability distribution."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {arr.shape}.")
    if np.any(arr < -atol):
        raise ValueError(f"{name} must be non-negative; found minimum {arr.min():.3e}.")
    arr = np.maximum(arr, 0.0)
    total = float(np.sum(arr))
    if not np.isclose(total, 1.0, atol=atol):
        raise ValueError(f"{name} must sum to 1; got {total:.8f}.")
    return arr / total


def _log_with_base(x: FloatArray, base: float) -> FloatArray:
    """Compute logarithm in an arbitrary base ``> 0, != 1``."""
    if base <= 0.0 or np.isclose(base, 1.0):
        raise ValueError(f"Logarithm base must be positive and != 1, got {base}.")
    if np.isclose(base, np.e):
        return np.log(x)
    if np.isclose(base, 2.0):
        return np.log2(x)
    return np.log(x) / np.log(base)


def discrete_entropy(p: ArrayLike, base: float = np.e) -> float:
    """Compute Shannon entropy ``H(P) = -sum_{x} P(x) log P(x)`` with ``0 log 0 = 0``.

    Args:
        p: Discrete probability distribution summing to 1.
        base: Logarithm base (``np.e`` for nats, ``2.0`` for bits).

    Returns:
        Non-negative Shannon entropy ``H(P)``.
    """
    pv = _to_probability_vector(p, name="p")
    mask = pv > 0.0
    return float(-np.sum(pv[mask] * _log_with_base(pv[mask], base)))


def discrete_cross_entropy(p: ArrayLike, q: ArrayLike, base: float = np.e) -> float:
    """Compute cross-entropy ``H(P, Q) = -sum_{x} P(x) log Q(x)``.

    Uses the standard convention ``0 log 0 = 0`` and returns ``+inf`` if there exists
    an event ``x`` with ``P(x) > 0`` and ``Q(x) == 0``.
    """
    pv = _to_probability_vector(p, name="p")
    qv = _to_probability_vector(q, name="q")
    if pv.shape != qv.shape:
        raise ValueError(f"Support mismatch: p has shape {pv.shape}, q has shape {qv.shape}.")
    mask = pv > 0.0
    if np.any(qv[mask] <= 0.0):
        return float(np.inf)
    return float(-np.sum(pv[mask] * _log_with_base(qv[mask], base)))


def discrete_kl_divergence(p: ArrayLike, q: ArrayLike, base: float = np.e) -> float:
    """Compute discrete KL divergence ``D_KL(P || Q) = sum_{x} P(x) log(P(x) / Q(x))``.

    Satisfies ``D_KL(P || Q) = H(P, Q) - H(P) >= 0`` with equality iff ``P == Q``.
    """
    pv = _to_probability_vector(p, name="p")
    qv = _to_probability_vector(q, name="q")
    if pv.shape != qv.shape:
        raise ValueError(f"Support mismatch: p has shape {pv.shape}, q has shape {qv.shape}.")
    mask = pv > 0.0
    if np.any(qv[mask] <= 0.0):
        return float(np.inf)
    ratio = pv[mask] / qv[mask]
    kl = float(np.sum(pv[mask] * _log_with_base(ratio, base)))
    return max(0.0, kl) if abs(kl) < 1e-15 else kl


def empirical_distribution(
    samples: ArrayLike, num_categories: int | None = None
) -> FloatArray:
    """Construct the empirical distribution ``P_hat(x) = (1/m) sum_i 1{x^(i) == x}``.

    Args:
        samples: 1D integer array of observed category indices in ``{0, ..., K-1}``.
        num_categories: Optional alphabet size ``K``. Defaults to ``max(samples) + 1``.

    Returns:
        Probability vector ``P_hat`` of length ``K``.
    """
    arr = np.asarray(samples, dtype=np.int64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("samples must be a non-empty 1D integer array.")
    if np.any(arr < 0):
        raise ValueError("Sample category indices must be non-negative.")
    k = int(arr.max()) + 1 if num_categories is None else int(num_categories)
    if k <= int(arr.max()):
        raise ValueError(
            f"num_categories ({k}) must exceed max sample index ({int(arr.max())})."
        )
    counts = np.bincount(arr, minlength=k).astype(np.float64)
    return counts / float(arr.size)


def gaussian_differential_entropy(sigma: float) -> float:
    """Compute exact differential entropy ``h(N(mu, sigma^2)) = 0.5 * ln(2 * pi * e * sigma^2)``.

    Directly implements Appendix B, Remark 2.
    """
    if sigma <= 0.0:
        raise ValueError(f"Standard deviation sigma must be positive, got {sigma}.")
    return float(0.5 * np.log(2.0 * np.pi * np.e * sigma * sigma))


def gaussian_kl_divergence(
    mu_p: float,
    sigma_p: float,
    mu_q: float,
    sigma_q: float,
) -> float:
    """Compute exact KL divergence ``D_KL(N(mu_p, sigma_p^2) || N(mu_q, sigma_q^2))`` in nats."""
    if sigma_p <= 0.0 or sigma_q <= 0.0:
        raise ValueError("Standard deviations must be strictly positive.")
    var_p = sigma_p * sigma_p
    var_q = sigma_q * sigma_q
    kl = np.log(sigma_q / sigma_p) + (var_p + (mu_p - mu_q) ** 2) / (2.0 * var_q) - 0.5
    return float(max(0.0, kl) if abs(kl) < 1e-15 else kl)


def continuous_differential_entropy(
    pdf: Callable[[float], float],
    lower: float = -np.inf,
    upper: float = np.inf,
) -> float:
    """Numerically evaluate differential entropy ``h(p) = -int p(x) ln p(x) dx`` in nats."""

    def integrand(x: float) -> float:
        px = float(pdf(x))
        if px <= 0.0:
            return 0.0
        return -px * float(np.log(px))

    val, _ = integrate.quad(integrand, lower, upper, limit=200)
    return float(val)


def continuous_kl_divergence(
    pdf_p: Callable[[float], float],
    pdf_q: Callable[[float], float],
    lower: float = -np.inf,
    upper: float = np.inf,
    *,
    log_pdf_p: Callable[[float], float] | None = None,
    log_pdf_q: Callable[[float], float] | None = None,
) -> float:
    """Numerically evaluate ``D_KL(p || q) = int p(x) ln(p(x) / q(x)) dx`` in nats.

    When ``log_pdf_p`` and ``log_pdf_q`` are provided, evaluates ``p(x) * (ln p(x) - ln q(x))``
    to prevent floating-point underflow in heavy-tailed vs Gaussian tail comparisons.
    """

    def integrand(x: float) -> float:
        px = float(pdf_p(x))
        if px <= 1e-300:
            return 0.0
        if log_pdf_p is not None and log_pdf_q is not None:
            return px * (float(log_pdf_p(x)) - float(log_pdf_q(x)))
        qx = float(pdf_q(x))
        if qx <= 0.0:
            return float(np.inf)
        return px * float(np.log(px / qx))

    val, _ = integrate.quad(integrand, lower, upper, limit=200)
    return float(max(0.0, val) if abs(val) < 1e-14 else val)
