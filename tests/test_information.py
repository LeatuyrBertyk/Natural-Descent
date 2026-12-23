"""Unit tests for information-theoretic functions (Section 3, Section 4, Appendix B)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from natural_descent.information import (
    continuous_differential_entropy,
    continuous_kl_divergence,
    discrete_cross_entropy,
    discrete_entropy,
    discrete_kl_divergence,
    empirical_distribution,
    gaussian_differential_entropy,
    gaussian_kl_divergence,
)


def test_discrete_entropy_uniform_and_deterministic() -> None:
    # Section 3 example: K = 32 uniform symbols -> log2(32) = 5 bits
    u32 = np.full(32, 1.0 / 32.0)
    assert discrete_entropy(u32, base=2.0) == pytest.approx(5.0, abs=1e-12)
    assert discrete_entropy(u32, base=np.e) == pytest.approx(np.log(32.0), abs=1e-12)

    # Point mass has zero entropy (0 log 0 = 0 convention)
    point_mass = np.array([1.0, 0.0, 0.0, 0.0])
    assert discrete_entropy(point_mass, base=2.0) == pytest.approx(0.0, abs=1e-15)


def test_kl_decomposition_nonnegativity_and_asymmetry() -> None:
    p = np.array([0.5, 0.25, 0.25])
    q = np.array([0.2, 0.3, 0.5])

    kl_pq = discrete_kl_divergence(p, q, base=2.0)
    kl_qp = discrete_kl_divergence(q, p, base=2.0)

    assert kl_pq > 0.0
    assert kl_qp > 0.0
    assert not np.isclose(kl_pq, kl_qp)
    assert kl_pq == pytest.approx(
        discrete_cross_entropy(p, q, base=2.0) - discrete_entropy(p, base=2.0),
        abs=1e-12,
    )
    assert discrete_kl_divergence(p, p) == 0.0


def test_zero_probability_support_edge_cases() -> None:
    p = np.array([0.0, 0.5, 0.5])
    q = np.array([0.2, 0.4, 0.4])
    assert np.isfinite(discrete_kl_divergence(p, q))
    assert np.isinf(discrete_kl_divergence(q, p))
    assert np.isinf(discrete_cross_entropy(q, p))


def test_invalid_probability_inputs_raise() -> None:
    with pytest.raises(ValueError):
        discrete_entropy([-0.1, 1.1])
    with pytest.raises(ValueError):
        discrete_entropy([0.3, 0.3])
    with pytest.raises(ValueError):
        discrete_kl_divergence([0.5, 0.5], [0.2, 0.3, 0.5])
    with pytest.raises(ValueError):
        discrete_entropy([0.5, 0.5], base=1.0)


def test_empirical_distribution() -> None:
    samples = [0, 1, 1, 3, 3, 3, 3, 1]
    p_hat = empirical_distribution(samples, num_categories=5)
    np.testing.assert_allclose(p_hat, [0.125, 0.375, 0.0, 0.5, 0.0], atol=1e-12)


def test_continuous_gaussian_entropy_and_kl() -> None:
    mu_p, sig_p = 0.5, 1.4
    mu_q, sig_q = -0.3, 2.1

    h_closed = gaussian_differential_entropy(sig_p)
    h_num = continuous_differential_entropy(lambda x: float(stats.norm.pdf(x, mu_p, sig_p)))
    assert h_closed == pytest.approx(h_num, rel=1e-7)

    kl_closed = gaussian_kl_divergence(mu_p, sig_p, mu_q, sig_q)
    kl_num = continuous_kl_divergence(
        lambda x: float(stats.norm.pdf(x, mu_p, sig_p)),
        lambda x: float(stats.norm.pdf(x, mu_q, sig_q)),
    )
    assert kl_closed == pytest.approx(kl_num, rel=1e-7)
    assert gaussian_kl_divergence(mu_p, sig_p, mu_p, sig_p) == 0.0
