"""Numerical validation suite verifying every theorem and identity in optimization_in_ml.pdf."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, stats

from natural_descent.information import (
    continuous_differential_entropy,
    continuous_kl_divergence,
    discrete_cross_entropy,
    discrete_entropy,
    discrete_kl_divergence,
    gaussian_differential_entropy,
)
from natural_descent.models import (
    CategoricalSoftmaxModel,
    GaussianLocationScaleModel,
    LinearRegressionModel,
    LogisticRegressionModel,
    PoissonRegressionModel,
    QuadraticObjective,
    Smooth1DConvexObjective,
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


@dataclass(frozen=True)
class ValidationCheck:
    """Structured result for a single mathematical or empirical verification check."""

    name: str
    paper_section: str
    passed: bool
    metric_name: str
    measured_value: float
    threshold: str
    details: str


def validate_normal_equation(seed: int = 42) -> ValidationCheck:
    """Verify Appendix A: Normal equation theta* = (X^T X)^{-1} X^T y matches Newton & GD."""
    rng = np.random.default_rng(seed)
    m, n = 200, 5
    X = np.column_stack([np.ones(m), rng.normal(size=(m, n - 1))])
    theta_true = np.array([1.5, -2.0, 0.7, 3.1, -0.4])
    y = X @ theta_true + rng.normal(scale=0.5, size=m)

    model = LinearRegressionModel(X, y)
    theta_ne = model.normal_equation()
    grad_norm_ne = float(np.linalg.norm(model.gradient(theta_ne)))

    newton_res = NewtonMethod(max_iter=5, tol=1e-12).optimize(model, np.zeros(n))
    max_eig = float(np.linalg.eigvalsh(X.T @ X)[-1])
    gd_res = GradientDescent(learning_rate=1.0 / max_eig, max_iter=5000, tol=1e-10).optimize(
        model, np.zeros(n)
    )

    err_newton = float(np.linalg.norm(newton_res.theta - theta_ne))
    err_gd = float(np.linalg.norm(gd_res.theta - theta_ne))
    passed = (
        grad_norm_ne < 1e-10
        and newton_res.iterations == 1
        and err_newton < 1e-12
        and err_gd < 1e-9
    )
    return ValidationCheck(
        name="normal_equation_and_one_step_newton",
        paper_section="Appendix A & Sec. 2",
        passed=passed,
        metric_name="||theta_Newton - theta_NE||_2",
        measured_value=err_newton,
        threshold="< 1e-12 (1 Newton step)",
        details=(
            f"grad_norm={grad_norm_ne:.2e}, Newton iters={newton_res.iterations}, "
            f"GD iters={gd_res.iterations}, ||theta_GD - theta_NE||={err_gd:.2e}"
        ),
    )


def validate_gd_ravine_vs_newton() -> ValidationCheck:
    """Verify Section 1 & 2: GD zig-zags on an ill-conditioned quadratic while Newton takes 1 step."""
    A = np.array([[1.0, 0.0], [0.0, 50.0]], dtype=np.float64)
    b = np.array([0.0, 0.0], dtype=np.float64)
    quad = QuadraticObjective(A=A, b=b)
    theta0 = np.array([4.0, 0.6], dtype=np.float64)

    gd_res = GradientDescent(learning_rate=0.036, max_iter=500, tol=1e-8).optimize(
        quad, theta0
    )
    newton_res = NewtonMethod(max_iter=10, tol=1e-12).optimize(quad, theta0)

    passed = (
        newton_res.iterations == 1 and newton_res.grad_norm < 1e-12 and gd_res.iterations > 100
    )
    return ValidationCheck(
        name="gd_ravine_vs_newton_convergence",
        paper_section="Sec. 1 & Sec. 2",
        passed=passed,
        metric_name="Newton iterations (cond=50)",
        measured_value=float(newton_res.iterations),
        threshold="== 1 (while GD > 100)",
        details=f"GD iters={gd_res.iterations} (final ||g||={gd_res.grad_norm:.2e}), Newton iters={newton_res.iterations}",
    )


def validate_newton_quadratic_convergence() -> ValidationCheck:
    """Verify Section 2: quadratic convergence ||e_{k+1}|| / ||e_k||^2 bounded on smooth 1D convex f."""
    obj = Smooth1DConvexObjective()
    res = NewtonMethod(max_iter=20, tol=1e-14).optimize(obj, np.array([3.5]))
    theta_star = res.theta[0]
    errors = np.abs(res.trajectory[:, 0] - theta_star)
    # Inspect asymptotic regime where 1e-12 < |e_k| < 0.5
    ratios = [
        errors[k + 1] / (errors[k] ** 2)
        for k in range(len(errors) - 1)
        if 1e-7 < errors[k] < 0.5 and errors[k + 1] > 1e-15
    ]
    max_ratio = float(max(ratios)) if ratios else float("inf")
    passed = res.converged and res.iterations <= 7 and max_ratio < 1.0
    return ValidationCheck(
        name="newton_quadratic_convergence_rate",
        paper_section="Sec. 2",
        passed=passed,
        metric_name="max |e_{k+1}| / |e_k|^2",
        measured_value=max_ratio,
        threshold="< 1.0 (converged <= 7 iters)",
        details=f"converged in {res.iterations} iters, ratios={[round(float(r), 4) for r in ratios]}",
    )


def validate_kl_properties_and_mle(seed: int = 42) -> ValidationCheck:
    """Verify Section 3(a)-(b): Gibbs' inequality, H(P,Q) - H(P), K=32 bits, and MLE == min KL."""
    rng = np.random.default_rng(seed)

    # Uniform K=32 example from Section 3 (page 5-6)
    u32 = np.full(32, 1.0 / 32.0)
    h_u32_bits = discrete_entropy(u32, base=2.0)

    # Gibbs inequality and decomposition across 200 random pairs
    max_decomp_err = 0.0
    min_kl = float("inf")
    for _ in range(200):
        p = rng.dirichlet(np.ones(6))
        q = rng.dirichlet(np.ones(6))
        kl = discrete_kl_divergence(p, q)
        decomp = discrete_cross_entropy(p, q) - discrete_entropy(p)
        max_decomp_err = max(max_decomp_err, abs(kl - decomp))
        min_kl = min(min_kl, kl)

    kl_self = discrete_kl_divergence(u32, u32)

    # Section 3(b): MLE == argmin D_KL(P_hat || P_theta)
    true_probs = np.array([0.1, 0.25, 0.4, 0.25])
    samples = rng.choice(4, size=1000, p=true_probs)
    cat = CategoricalSoftmaxModel(samples, num_categories=4)

    res = NewtonMethod(max_iter=30, tol=1e-12, mode="maximize", line_search=True).optimize(
        cat, np.zeros(3)
    )
    p_mle = cat.probabilities(res.theta)
    kl_at_mle = cat.kl_from_empirical(res.theta)
    prob_err = float(np.linalg.norm(p_mle - cat.empirical_probs))

    passed = (
        abs(h_u32_bits - 5.0) < 1e-12
        and max_decomp_err < 1e-12
        and min_kl >= 0.0
        and kl_self == 0.0
        and kl_at_mle < 1e-14
        and prob_err < 1e-10
    )
    return ValidationCheck(
        name="kl_properties_and_mle_equivalence",
        paper_section="Sec. 3(a)-(b)",
        passed=passed,
        metric_name="D_KL(P_hat || P_{theta_MLE})",
        measured_value=kl_at_mle,
        threshold="< 1e-14",
        details=(
            f"H(U_32)={h_u32_bits:.6f} bits, max |D_KL-(H(P,Q)-H(P))|={max_decomp_err:.2e}, "
            f"||P_MLE - P_hat||={prob_err:.2e}"
        ),
    )


def validate_score_and_fisher_identities() -> ValidationCheck:
    """Verify Section 4(a)-(c): E[score] = 0 and Cov(score) = E[score score^T] = E[-H] = I(theta)."""
    mu, sigma = 1.7, 1.3
    theta = np.array([mu, sigma], dtype=np.float64)
    model = GaussianLocationScaleModel(data=np.array([mu]), parameterization="mean_std")

    def pdf(y: float) -> float:
        return float(stats.norm.pdf(y, loc=mu, scale=sigma))

    # Section 4(a): E[score_i] = 0
    mean_score = np.zeros(2)
    for i in range(2):
        val, _ = integrate.quad(
            lambda y, idx=i: pdf(y) * float(model.score_samples([y], theta)[0, idx]),
            -np.inf,
            np.inf,
        )
        mean_score[i] = val

    # Section 4(b): E[score score^T]
    fim_outer = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            val, _ = integrate.quad(
                lambda y, r=i, c=j: (
                    pdf(y)
                    * float(model.score_samples([y], theta)[0, r])
                    * float(model.score_samples([y], theta)[0, c])
                ),
                -np.inf,
                np.inf,
            )
            fim_outer[i, j] = val

    # Section 4(c): E[-Hessian]
    fim_neg_hess = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            val, _ = integrate.quad(
                lambda y, r=i, c=j: pdf(y) * float(-model.hessian_samples([y], theta)[r, c]),
                -np.inf,
                np.inf,
            )
            fim_neg_hess[i, j] = val

    fim_exact = model.fisher_information(theta)
    score_err = float(np.linalg.norm(mean_score))
    outer_err = float(np.linalg.norm(fim_outer - fim_exact))
    hess_err = float(np.linalg.norm(fim_neg_hess - fim_exact))
    max_err = max(score_err, outer_err, hess_err)

    passed = max_err < 1e-10
    return ValidationCheck(
        name="score_zero_mean_and_fisher_identities",
        paper_section="Sec. 4(a)-(c)",
        passed=passed,
        metric_name="max identity residual",
        measured_value=max_err,
        threshold="< 1e-10",
        details=f"||E[s]||={score_err:.2e}, ||E[ss^T]-I||={outer_err:.2e}, ||E[-H]-I||={hess_err:.2e}",
    )


def validate_kl_fisher_quadratic_approximation() -> ValidationCheck:
    """Verify Section 4(d): D_KL(p_theta || p_{theta+d}) = 0.5 d^T I(theta) d + O(||d||^3)."""
    theta = np.array([0.8, 1.5], dtype=np.float64)
    model = GaussianLocationScaleModel(data=np.array([0.8]), parameterization="mean_std")
    fim = model.fisher_information(theta)
    unit_dir = np.array([0.6, 0.8], dtype=np.float64)

    epsilons = [1e-1, 1e-2, 1e-3]
    errors = []
    for eps in epsilons:
        d = eps * unit_dir
        kl_exact = model.kl_divergence(theta, theta + d)
        kl_approx = float(0.5 * d @ fim @ d)
        errors.append(abs(kl_exact - kl_approx))

    # Cubic scaling: reducing eps by 10x should reduce error by ~1000x (order ~3)
    order = float(np.log10(errors[1] / errors[2]))
    passed = errors[2] < 1e-9 and 2.9 < order < 3.1
    return ValidationCheck(
        name="kl_fisher_quadratic_approximation",
        paper_section="Sec. 4(d)",
        passed=passed,
        metric_name="empirical truncation order",
        measured_value=order,
        threshold="in (2.9, 3.1) [O(||d||^3)]",
        details=f"errors at eps=1e-1,1e-2,1e-3: {[f'{e:.2e}' for e in errors]}",
    )


def validate_natural_gradient_lagrange_step(seed: int = 42) -> ValidationCheck:
    """Verify Section 4(e): exact Lagrange step achieves quadratic constraint 0.5 d^T I d = c."""
    rng = np.random.default_rng(seed)
    data = rng.normal(loc=2.0, scale=1.5, size=200)
    model = GaussianLocationScaleModel(data, parameterization="mean_std")
    theta = np.array([0.5, 2.5], dtype=np.float64)
    c = 1e-3

    score = model.score(theta)
    fim = model.fisher_information(theta)
    d_star, lam = natural_gradient_step(score, fim, kl_budget=c, cap_unit_step=False)

    quad_constraint = float(0.5 * d_star @ fim @ d_star)
    kl_actual = model.kl_divergence(theta, theta + d_star)
    rel_kl_err = abs(kl_actual - c) / c

    # Optimality over random directions on the same Fisher ellipse
    opt_gain = float(score @ d_star)
    max_rand_gain = -float("inf")
    for angle in np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False):
        v = np.array([np.cos(angle), np.sin(angle)])
        v = v * np.sqrt(2.0 * c / float(v @ fim @ v))
        max_rand_gain = max(max_rand_gain, float(score @ v))

    passed = (
        abs(quad_constraint - c) < 1e-14
        and rel_kl_err < 0.05
        and opt_gain >= max_rand_gain - 1e-12
    )
    return ValidationCheck(
        name="natural_gradient_lagrange_optimality",
        paper_section="Sec. 4(e)",
        passed=passed,
        metric_name="|D_KL(p_t || p_{t+d*}) - c| / c",
        measured_value=rel_kl_err,
        threshold="< 0.05 (exact quad err < 1e-14)",
        details=(
            f"0.5 d^T I d={quad_constraint:.6e}, actual KL={kl_actual:.6e}, "
            f"lambda={lam:.4f}, gain={opt_gain:.6f} >= max_ellipse={max_rand_gain:.6f}"
        ),
    )


def validate_reparameterization_invariance(seed: int = 42) -> ValidationCheck:
    """Verify Section 4: Natural Gradient is reparameterization-invariant whereas GD is not."""
    rng = np.random.default_rng(seed)
    data = rng.normal(loc=2.5, scale=1.2, size=500)
    mu0, sigma0 = -1.0, 3.0

    m_std = GaussianLocationScaleModel(data, parameterization="mean_std")
    m_log = GaussianLocationScaleModel(data, parameterization="mean_log_std")
    m_var = GaussianLocationScaleModel(data, parameterization="mean_var")
    m_nat = GaussianLocationScaleModel(data, parameterization="natural")

    # 1. Exact KL invariance across all four parameterizations
    kl_values = [
        m.kl_divergence(m.from_mean_std(mu0, sigma0), m.from_mean_std(2.0, 1.1))
        for m in (m_std, m_log, m_var, m_nat)
    ]
    kl_spread = float(max(kl_values) - min(kl_values))

    # 2. Natural gradient trajectories under small KL budget mapped to (mu, sigma)
    ng_kwargs = {
        "step_rule": "kl_trust_region",
        "kl_budget": 1e-3,
        "max_iter": 120,
        "tol": 1e-9,
        "damping": 0.0,
        "cap_unit_step": True,
    }
    res_ng_std = NaturalGradientDescent(**ng_kwargs).optimize(
        m_std, m_std.from_mean_std(mu0, sigma0)
    )
    res_ng_log = NaturalGradientDescent(**ng_kwargs).optimize(
        m_log, m_log.from_mean_std(mu0, sigma0)
    )
    res_ng_var = NaturalGradientDescent(**ng_kwargs).optimize(
        m_var, m_var.from_mean_std(mu0, sigma0)
    )

    def to_ms_traj(model: GaussianLocationScaleModel, traj: np.ndarray) -> np.ndarray:
        return np.array([model.to_mean_std(t) for t in traj], dtype=np.float64)

    ms_ng_std = to_ms_traj(m_std, res_ng_std.trajectory)
    ms_ng_log = to_ms_traj(m_log, res_ng_log.trajectory)
    ms_ng_var = to_ms_traj(m_var, res_ng_var.trajectory)

    steps_cmp = min(len(ms_ng_std), len(ms_ng_log), len(ms_ng_var))
    ng_max_dist = max(
        float(np.max(np.linalg.norm(ms_ng_std[:steps_cmp] - ms_ng_log[:steps_cmp], axis=1))),
        float(np.max(np.linalg.norm(ms_ng_std[:steps_cmp] - ms_ng_var[:steps_cmp], axis=1))),
    )

    # 3. Euclidean GD trajectories diverge markedly between (mu, sigma) and (mu, log sigma)
    gd_std = GradientDescent(
        learning_rate=0.25, max_iter=60, mode="maximize", domain_backtrack=True
    ).optimize(m_std, m_std.from_mean_std(mu0, sigma0))
    gd_log = GradientDescent(
        learning_rate=0.25, max_iter=60, mode="maximize", domain_backtrack=True
    ).optimize(m_log, m_log.from_mean_std(mu0, sigma0))

    ms_gd_std = to_ms_traj(m_std, gd_std.trajectory)
    ms_gd_log = to_ms_traj(m_log, gd_log.trajectory)
    gd_steps = min(len(ms_gd_std), len(ms_gd_log))
    gd_max_dist = float(
        np.max(np.linalg.norm(ms_gd_std[:gd_steps] - ms_gd_log[:gd_steps], axis=1))
    )

    passed = kl_spread < 1e-14 and ng_max_dist < 0.05 and gd_max_dist > 5.0 * ng_max_dist
    return ValidationCheck(
        name="reparameterization_invariance_ng_vs_gd",
        paper_section="Sec. 4",
        passed=passed,
        metric_name="max NG trajectory gap in (mu, sigma)",
        measured_value=ng_max_dist,
        threshold="< 0.05 (and GD gap > 5x NG gap)",
        details=(
            f"KL spread across 4 parameterizations={kl_spread:.2e}, "
            f"NG max gap={ng_max_dist:.4f}, GD max gap={gd_max_dist:.4f}"
        ),
    )


def validate_glm_newton_natural_gradient_equivalence(seed: int = 42) -> ValidationCheck:
    """Verify Section 4(f): Newton == Natural Gradient on GLMs, but differs on non-GLM."""
    rng = np.random.default_rng(seed)
    m, n = 250, 4
    X = np.column_stack([np.ones(m), rng.normal(scale=0.7, size=(m, n - 1))])

    # Logistic GLM
    w_true = np.array([-0.3, 1.1, -0.8, 0.5])
    probs = 1.0 / (1.0 + np.exp(-(X @ w_true)))
    y_bin = rng.binomial(1, probs).astype(np.float64)
    logistic = LogisticRegressionModel(X, y_bin)

    # Poisson GLM
    w_pois = np.array([0.4, 0.3, -0.25, 0.15])
    y_cnt = rng.poisson(np.exp(X @ w_pois)).astype(np.float64)
    poisson = PoissonRegressionModel(X, y_cnt)

    theta_probe = np.array([0.1, -0.2, 0.3, -0.1])
    glm_max_diff = 0.0
    min_cos = 1.0
    for glm in (logistic, poisson):
        h = glm.hessian(theta_probe)
        fim = glm.fisher_information(theta_probe)
        glm_max_diff = max(glm_max_diff, float(np.linalg.norm(fim + h)))
        g = glm.score(theta_probe)
        d_newton = np.linalg.solve(-h, g)
        d_ng = np.linalg.solve(fim, g)
        cos_sim = float((d_newton @ d_ng) / (np.linalg.norm(d_newton) * np.linalg.norm(d_ng)))
        min_cos = min(min_cos, cos_sim)

    # Contrast with non-GLM (Gaussian in (mu, sigma) parameterization away from MLE)
    data = rng.normal(loc=2.0, scale=1.5, size=200)
    gauss = GaussianLocationScaleModel(data, parameterization="mean_std")
    t_away = np.array([0.2, 2.8])
    non_glm_diff = float(
        np.linalg.norm(gauss.fisher_information(t_away) + gauss.hessian(t_away))
    )

    passed = glm_max_diff < 1e-12 and abs(min_cos - 1.0) < 1e-12 and non_glm_diff > 0.1
    return ValidationCheck(
        name="glm_newton_natural_gradient_equivalence",
        paper_section="Sec. 4(f)",
        passed=passed,
        metric_name="max ||I(theta) + H(theta)|| on GLMs",
        measured_value=glm_max_diff,
        threshold="< 1e-12 (non-GLM > 0.1)",
        details=f"GLM direction cos_sim={min_cos:.12f}, non-GLM ||I+H||={non_glm_diff:.4f}",
    )


def validate_gaussian_maximum_entropy() -> ValidationCheck:
    """Verify Appendix B: Gaussian achieves maximum differential entropy for fixed (mu, sigma^2)."""
    mu, sigma = 1.2, 2.0
    h_gauss_exact = gaussian_differential_entropy(sigma)

    def gauss_pdf(x: float) -> float:
        return float(stats.norm.pdf(x, loc=mu, scale=sigma))

    def gauss_logpdf(x: float) -> float:
        return float(stats.norm.logpdf(x, loc=mu, scale=sigma))

    # Match exact mean=mu and variance=sigma^2 across four non-Gaussian densities
    b_lap = sigma / np.sqrt(2.0)
    s_log = sigma * np.sqrt(3.0) / np.pi
    half_w = sigma * np.sqrt(3.0)
    df_t = 5.0
    s_t = sigma * np.sqrt((df_t - 2.0) / df_t)

    competitors = {
        "Laplace": (
            lambda x: float(stats.laplace.pdf(x, loc=mu, scale=b_lap)),
            lambda x: float(stats.laplace.logpdf(x, loc=mu, scale=b_lap)),
            -np.inf,
            np.inf,
        ),
        "Logistic": (
            lambda x: float(stats.logistic.pdf(x, loc=mu, scale=s_log)),
            lambda x: float(stats.logistic.logpdf(x, loc=mu, scale=s_log)),
            -np.inf,
            np.inf,
        ),
        "Uniform": (
            lambda x: float(stats.uniform.pdf(x, loc=mu - half_w, scale=2.0 * half_w)),
            lambda x: float(stats.uniform.logpdf(x, loc=mu - half_w, scale=2.0 * half_w)),
            mu - half_w,
            mu + half_w,
        ),
        "Student-t(df=5)": (
            lambda x: float(stats.t.pdf(x, df=df_t, loc=mu, scale=s_t)),
            lambda x: float(stats.t.logpdf(x, df=df_t, loc=mu, scale=s_t)),
            -np.inf,
            np.inf,
        ),
    }

    max_identity_err = 0.0
    min_gap = float("inf")
    summary_parts = []
    for label, (pdf_fn, logpdf_fn, lo, hi) in competitors.items():
        hp = continuous_differential_entropy(pdf_fn, lo, hi)
        kl_pq = continuous_kl_divergence(
            pdf_fn,
            gauss_pdf,
            lo,
            hi,
            log_pdf_p=logpdf_fn,
            log_pdf_q=gauss_logpdf,
        )
        gap = h_gauss_exact - hp
        max_identity_err = max(max_identity_err, abs(gap - kl_pq))
        min_gap = min(min_gap, gap)
        summary_parts.append(f"{label}: h={hp:.4f} (gap={gap:.4f})")

    passed = min_gap > 0.0 and max_identity_err < 1e-6
    return ValidationCheck(
        name="gaussian_maximum_entropy_theorem",
        paper_section="Appendix B",
        passed=passed,
        metric_name="max |(h(q) - h(p)) - D_KL(p || q)|",
        measured_value=max_identity_err,
        threshold="< 1e-6 (all gaps > 0)",
        details=f"h(Gaussian)={h_gauss_exact:.4f}; " + ", ".join(summary_parts),
    )


def validate_adaptive_optimizers(seed: int = 42) -> ValidationCheck:
    """Verify Section 5: AdaGrad, RMSProp, Adam, AdamW converge on logistic regression."""
    rng = np.random.default_rng(seed)
    m, n = 300, 6
    # Deliberately scaled features to create ill-conditioning across coordinates
    scales = np.array([1.0, 0.1, 5.0, 0.2, 3.0, 0.5])
    X = rng.normal(size=(m, n)) * scales
    X[:, 0] = 1.0
    w_true = np.array([-0.2, 1.5, -0.4, 2.0, -0.5, 0.8])
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(X @ w_true)))).astype(np.float64)
    model = LogisticRegressionModel(X, y, l2_reg=1e-2)

    theta_opt = (
        NewtonMethod(max_iter=30, tol=1e-12, mode="minimize", line_search=True)
        .optimize(model, np.zeros(n))
        .theta
    )
    f_opt = model.value(theta_opt)

    optimizers = {
        "AdaGrad": AdaGrad(learning_rate=0.5, max_iter=1500, tol=1e-6),
        "RMSProp": RMSProp(learning_rate=0.005, max_iter=2000, tol=1e-6),
        "Adam": Adam(learning_rate=0.1, max_iter=1500, tol=1e-6),
        "AdamW": AdamW(learning_rate=0.1, weight_decay=1e-4, max_iter=1500, tol=1e-6),
    }

    max_rel_gap = 0.0
    details = []
    for name, opt in optimizers.items():
        res = opt.optimize(model, np.zeros(n))
        rel_gap = abs(res.objective - f_opt) / max(1.0, abs(f_opt))
        max_rel_gap = max(max_rel_gap, rel_gap)
        details.append(f"{name}: iters={res.iterations}, rel_gap={rel_gap:.2e}")

    passed = max_rel_gap < 1e-3
    return ValidationCheck(
        name="adaptive_optimizers_diagonal_fisher",
        paper_section="Sec. 5",
        passed=passed,
        metric_name="max relative loss gap to MLE",
        measured_value=max_rel_gap,
        threshold="< 1e-3",
        details="; ".join(details),
    )


def run_all_validations(seed: int = 42) -> list[ValidationCheck]:
    """Execute the full mathematical and empirical validation suite."""
    return [
        validate_normal_equation(seed=seed),
        validate_gd_ravine_vs_newton(),
        validate_newton_quadratic_convergence(),
        validate_kl_properties_and_mle(seed=seed),
        validate_score_and_fisher_identities(),
        validate_kl_fisher_quadratic_approximation(),
        validate_natural_gradient_lagrange_step(seed=seed),
        validate_reparameterization_invariance(seed=seed),
        validate_glm_newton_natural_gradient_equivalence(seed=seed),
        validate_gaussian_maximum_entropy(),
        validate_adaptive_optimizers(seed=seed),
    ]
