#!/usr/bin/env python3
"""Generate publication-quality SVG figures illustrating optimization_in_ml.pdf."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from natural_descent.information import (
    continuous_differential_entropy,
    gaussian_differential_entropy,
)
from natural_descent.models import (
    GaussianLocationScaleModel,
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
)

# Colorblind-safe academic palette (Okabe-Ito inspired)
PALETTE = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "slate": "#4A5568",
    "light_gray": "#CBD5E1",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.0,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


_ACTIVE_FORMAT = "svg"


def save_svg(fig: plt.Figure, output_dir: Path, filename: str) -> Path:
    stem = Path(filename).stem
    path = output_dir / f"{stem}.{_ACTIVE_FORMAT}"
    fig.savefig(path, format=_ACTIVE_FORMAT, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_gd_ravine_vs_newton(output_dir: Path) -> Path:
    """Figure 1: Ill-conditioned quadratic ravine (GD zig-zag vs Newton 1-step) & alpha sensitivity."""
    A = np.array([[1.0, 0.0], [0.0, 25.0]], dtype=np.float64)
    quad = QuadraticObjective(A=A, b=np.zeros(2))
    theta0 = np.array([3.6, 0.85], dtype=np.float64)

    gd_zig = GradientDescent(learning_rate=0.072, max_iter=60, tol=1e-10).optimize(
        quad, theta0
    )
    newton = NewtonMethod(max_iter=10, tol=1e-12).optimize(quad, theta0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Left panel: contour + trajectories
    x_grid = np.linspace(-0.5, 4.1, 250)
    y_grid = np.linspace(-1.05, 1.05, 250)
    XX, YY = np.meshgrid(x_grid, y_grid)
    ZZ = 0.5 * (XX**2 + 25.0 * YY**2)
    levels = np.geomspace(0.08, 16.0, 12)
    ax1.contour(XX, YY, ZZ, levels=levels, colors=PALETTE["light_gray"], linewidths=0.9)

    ax1.plot(
        gd_zig.trajectory[:25, 0],
        gd_zig.trajectory[:25, 1],
        "-o",
        color=PALETTE["vermilion"],
        linewidth=1.7,
        markersize=3.8,
        label=r"Gradient Descent ($\alpha=0.072$)",
    )
    ax1.plot(
        newton.trajectory[:, 0],
        newton.trajectory[:, 1],
        "-s",
        color=PALETTE["blue"],
        linewidth=2.3,
        markersize=6.0,
        label="Newton's Method (1 step)",
    )
    ax1.scatter(
        [0.0],
        [0.0],
        marker="*",
        s=160,
        color=PALETTE["green"],
        zorder=6,
        label=r"Global min $\theta^*$",
    )
    ax1.set_title(r"Ill-Conditioned Ravine ($\kappa = 25$)")
    ax1.set_xlabel(r"$\theta_1$")
    ax1.set_ylabel(r"$\theta_2$")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Right panel: learning rate sensitivity
    alphas = [
        (0.01, r"GD small $\alpha = 0.01$", PALETTE["sky"], "-"),
        (0.072, r"GD moderate $\alpha = 0.072$", PALETTE["orange"], "-"),
        (
            0.082,
            r"GD oversized $\alpha = 0.082 > 2/\lambda_{\max}$",
            PALETTE["vermilion"],
            "--",
        ),
    ]
    for alpha, label, color, ls in alphas:
        res = GradientDescent(learning_rate=alpha, max_iter=35, tol=1e-14).optimize(
            quad, theta0
        )
        ax2.semilogy(
            np.arange(len(res.objectives)),
            np.maximum(res.objectives, 1e-16),
            linestyle=ls,
            linewidth=2.0,
            color=color,
            label=label,
        )
    ax2.semilogy(
        np.arange(len(newton.objectives)),
        np.maximum(newton.objectives, 1e-16),
        "-s",
        linewidth=2.2,
        markersize=5.5,
        color=PALETTE["blue"],
        label="Newton's Method",
    )
    ax2.set_ylim(1e-16, 1e3)
    ax2.set_title("Learning Rate Sensitivity vs. Curvature Scaling")
    ax2.set_xlabel("Iteration $k$")
    ax2.set_ylabel(r"Objective $f(\theta_k)$ (log scale)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    return save_svg(fig, output_dir, "gd-ravine-vs-newton.svg")


def fig_newton_quadratic_bowl(output_dir: Path) -> Path:
    """Figure 2: Geometric quadratic-bowl approximation (upgrade of PDF page 3) + quadratic rate."""
    obj = Smooth1DConvexObjective()
    res = NewtonMethod(max_iter=15, tol=1e-14).optimize(obj, np.array([3.0]))
    theta_star = float(res.theta[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    xs = np.linspace(-1.6, 3.3, 400)
    ys = np.array([obj.value(np.array([x])) for x in xs])
    ax1.plot(xs, ys, color=PALETTE["navy"], linewidth=2.4, label=r"Objective $f(\theta)$")

    bowl_colors = [PALETTE["vermilion"], PALETTE["orange"], PALETTE["green"]]
    for k in range(3):
        xk = float(res.trajectory[k, 0])
        fk = obj.value(np.array([xk]))
        gk = float(obj.gradient(np.array([xk]))[0])
        hk = float(obj.hessian(np.array([xk]))[0, 0])
        x_next = float(res.trajectory[k + 1, 0])
        q_min = fk + gk * (x_next - xk) + 0.5 * hk * (x_next - xk) ** 2

        span = np.linspace(min(x_next, xk) - 0.55, max(x_next, xk) + 0.55, 160)
        q_vals = fk + gk * (span - xk) + 0.5 * hk * (span - xk) ** 2
        mask = q_vals <= 7.2
        ax1.plot(
            span[mask],
            q_vals[mask],
            linestyle="--",
            linewidth=1.6,
            color=bowl_colors[k],
            label=rf"Quadratic bowl $q_{k}(\theta)$ at $\theta_{k}={xk:.2f}$",
        )
        ax1.scatter([xk], [fk], color=bowl_colors[k], s=48, zorder=5)
        ax1.vlines(
            x_next,
            q_min,
            obj.value(np.array([x_next])),
            colors=bowl_colors[k],
            linestyles=":",
            linewidth=1.4,
        )
        ax1.scatter([x_next], [q_min], marker="x", s=50, color=bowl_colors[k], zorder=5)

    ax1.scatter(
        [theta_star],
        [obj.value(np.array([theta_star]))],
        marker="*",
        s=150,
        color=PALETTE["blue"],
        zorder=6,
        label=rf"Minimum $\theta^*={theta_star:.3f}$",
    )
    ax1.set_ylim(-0.6, 7.2)
    ax1.set_title("Local Quadratic Bowl Approximation (Newton)")
    ax1.set_xlabel(r"$\theta$")
    ax1.set_ylabel(r"$f(\theta)$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Right panel: quadratic convergence vs linear GD convergence
    gd = GradientDescent(learning_rate=0.18, max_iter=35, tol=1e-14).optimize(
        obj, np.array([3.0])
    )
    err_newton = np.maximum(np.abs(res.trajectory[:, 0] - theta_star), 1e-16)
    err_gd = np.maximum(np.abs(gd.trajectory[:, 0] - theta_star), 1e-16)

    ax2.semilogy(
        np.arange(len(err_gd)),
        err_gd,
        "-o",
        markersize=3.5,
        linewidth=1.8,
        color=PALETTE["vermilion"],
        label=r"Gradient Descent (linear, $\alpha=0.18$)",
    )
    ax2.semilogy(
        np.arange(len(err_newton)),
        err_newton,
        "-s",
        markersize=5.5,
        linewidth=2.2,
        color=PALETTE["blue"],
        label="Newton's Method (quadratic)",
    )
    ax2.set_ylim(1e-16, 10.0)
    ax2.set_title("Quadratic vs. Linear Convergence Rate")
    ax2.set_xlabel("Iteration $k$")
    ax2.set_ylabel(r"Parameter error $|\theta_k - \theta^*|$ (log scale)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    return save_svg(fig, output_dir, "newton-quadratic-bowl.svg")


def fig_kl_fisher_quadratic_approx(output_dir: Path) -> Path:
    """Figure 3: Exact KL divergence ball vs Fisher quadratic ellipse and O(||d||^3) scaling."""
    theta0 = np.array([0.0, 1.4], dtype=np.float64)
    model = GaussianLocationScaleModel(data=np.array([0.0]), parameterization="mean_std")
    fim = model.fisher_information(theta0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Left panel: KL ball vs Fisher quadratic ellipse vs Euclidean circle
    d_mu = np.linspace(-0.55, 0.55, 220)
    d_sig = np.linspace(-0.42, 0.42, 220)
    DM, DS = np.meshgrid(d_mu, d_sig)
    kl_exact = np.zeros_like(DM)
    kl_quad = np.zeros_like(DM)
    for i in range(DM.shape[0]):
        for j in range(DM.shape[1]):
            d = np.array([DM[i, j], DS[i, j]])
            kl_exact[i, j] = model.kl_divergence(theta0, theta0 + d)
            kl_quad[i, j] = 0.5 * float(d @ fim @ d)

    c_level = 0.04
    cs_exact = ax1.contour(
        DM, DS, kl_exact, levels=[c_level], colors=[PALETTE["blue"]], linewidths=2.3
    )
    cs_quad = ax1.contour(
        DM,
        DS,
        kl_quad,
        levels=[c_level],
        colors=[PALETTE["vermilion"]],
        linestyles="--",
        linewidths=2.1,
    )

    # Euclidean circle of matched average radius
    angles = np.linspace(0, 2 * np.pi, 300)
    r_euc = np.sqrt(2.0 * c_level) * theta0[1] / np.sqrt(1.5)
    ax1.plot(
        r_euc * np.cos(angles),
        r_euc * np.sin(angles),
        ":",
        color=PALETTE["slate"],
        linewidth=1.8,
        label=r"Euclidean circle $\|d\|_2 = r$",
    )

    # Proxy artists for contours
    ax1.plot(
        [],
        [],
        color=PALETTE["blue"],
        linewidth=2.3,
        label=r"Exact $D_{KL}(p_\theta \| p_{\theta+d}) = 0.04$",
    )
    ax1.plot(
        [],
        [],
        color=PALETTE["vermilion"],
        linestyle="--",
        linewidth=2.1,
        label=r"Fisher ellipse $\frac{1}{2} d^T \mathcal{I}(\theta) d = 0.04$",
    )
    ax1.scatter([0.0], [0.0], color=PALETTE["navy"], s=45, zorder=5)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_ylim(-0.52, 0.42)
    ax1.set_title(r"KL Contour vs. Fisher Ellipse at $(\mu,\sigma)=(0, 1.4)$")
    ax1.set_xlabel(r"$\Delta \mu$")
    ax1.set_ylabel(r"$\Delta \sigma$")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95)
    del cs_exact, cs_quad

    # Right panel: truncation error vs ||d||_2 showing exact cubic O(||d||^3) slope
    unit_dir = np.array([0.6, 0.8], dtype=np.float64)
    eps_vals = np.geomspace(1e-4, 3e-1, 40)
    errs = []
    for eps in eps_vals:
        d = eps * unit_dir
        errs.append(abs(model.kl_divergence(theta0, theta0 + d) - 0.5 * float(d @ fim @ d)))
    errs_arr = np.asarray(errs)

    ax2.loglog(
        eps_vals,
        errs_arr,
        "-o",
        markersize=3.5,
        linewidth=2.0,
        color=PALETTE["blue"],
        label=r"$|D_{KL}(p_\theta \| p_{\theta+d}) - \frac{1}{2} d^T \mathcal{I}(\theta) d|$",
    )
    ref = (errs_arr[15] / (eps_vals[15] ** 3)) * (eps_vals**3)
    ax2.loglog(
        eps_vals,
        ref,
        "--",
        linewidth=1.8,
        color=PALETTE["vermilion"],
        label=r"Reference slope $\mathcal{O}(\|d\|_2^3)$",
    )
    ax2.set_title("Second-Order Taylor Remainder Scaling")
    ax2.set_xlabel(r"Step norm $\|d\|_2$ (log scale)")
    ax2.set_ylabel("Absolute approximation error (log scale)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95)

    fig.tight_layout()
    return save_svg(fig, output_dir, "kl-fisher-quadratic-approx.svg")


def fig_reparameterization_invariance(output_dir: Path) -> Path:
    """Figure 4: Reparameterization invariance of Natural Gradient vs non-invariance of GD."""
    rng = np.random.default_rng(42)
    data = rng.normal(loc=2.2, scale=1.1, size=600)
    mu0, sig0 = -1.2, 2.8

    models = {
        r"$(\mu, \sigma)$": GaussianLocationScaleModel(data, "mean_std"),
        r"$(\mu, \log \sigma)$": GaussianLocationScaleModel(data, "mean_log_std"),
        r"$(\mu, \sigma^2)$": GaussianLocationScaleModel(data, "mean_var"),
    }
    colors = [PALETTE["blue"], PALETTE["vermilion"], PALETTE["green"]]
    styles = ["-", "--", ":"]

    m_ref = models[r"$(\mu, \sigma)$"]
    mu_hat, sig_hat = m_ref.mle_mean_std()

    mu_grid = np.linspace(-1.7, 2.9, 180)
    sig_grid = np.linspace(0.75, 3.2, 180)
    MM, SS = np.meshgrid(mu_grid, sig_grid)
    nll = np.zeros_like(MM)
    for i in range(MM.shape[0]):
        for j in range(MM.shape[1]):
            nll[i, j] = -m_ref.log_likelihood(np.array([MM[i, j], SS[i, j]]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), sharex=True, sharey=True)
    nll_min = float(np.min(nll))
    levels = nll_min + np.array([0.02, 0.08, 0.2, 0.4, 0.75, 1.2, 1.8, 2.6])

    for ax in (ax1, ax2):
        ax.contour(MM, SS, nll, levels=levels, colors=PALETTE["light_gray"], linewidths=0.9)
        ax.scatter(
            [mu0],
            [sig0],
            color=PALETTE["slate"],
            s=55,
            zorder=6,
            label=r"Init $\mathcal{N}(-1.2, 2.8^2)$",
        )
        ax.scatter(
            [mu_hat],
            [sig_hat],
            marker="*",
            s=160,
            color=PALETTE["orange"],
            zorder=7,
            label=r"MLE $(\hat{\mu}, \hat{\sigma})$",
        )

    for (label, model), color, ls in zip(models.items(), colors, styles, strict=True):
        t0 = model.from_mean_std(mu0, sig0)

        # Left: Euclidean GD
        gd = GradientDescent(
            learning_rate=0.22, max_iter=140, tol=1e-8, mode="maximize", domain_backtrack=True
        ).optimize(model, t0)
        ms_gd = np.array([model.to_mean_std(t) for t in gd.trajectory])
        ax1.plot(
            ms_gd[:, 0],
            ms_gd[:, 1],
            linestyle=ls,
            linewidth=2.2,
            color=color,
            label=f"GD in {label}",
        )

        # Right: Natural Gradient with small KL radius
        ng = NaturalGradientDescent(
            step_rule="kl_trust_region",
            kl_budget=2e-3,
            max_iter=150,
            tol=1e-8,
            damping=0.0,
            cap_unit_step=True,
        ).optimize(model, t0)
        ms_ng = np.array([model.to_mean_std(t) for t in ng.trajectory])
        ax2.plot(
            ms_ng[:, 0],
            ms_ng[:, 1],
            linestyle=ls,
            linewidth=2.4,
            color=color,
            label=f"NG in {label}",
        )

    ax1.set_title("Gradient Descent (Parameterization-Dependent)")
    ax2.set_title("Natural Gradient (Reparameterization-Invariant)")
    ax1.set_xlabel(r"Mean $\mu$")
    ax2.set_xlabel(r"Mean $\mu$")
    ax1.set_ylabel(r"Standard deviation $\sigma$")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    return save_svg(fig, output_dir, "reparameterization-invariance.svg")


def fig_glm_newton_vs_natural_gradient(output_dir: Path) -> Path:
    """Figure 5: Exact coincidence of Newton & Natural Gradient on GLMs vs divergence on non-GLM."""
    rng = np.random.default_rng(42)
    m, n = 300, 4
    X = np.column_stack([np.ones(m), rng.normal(scale=0.7, size=(m, n - 1))])

    w_log = np.array([-0.3, 1.1, -0.8, 0.5])
    y_log = rng.binomial(1, 1.0 / (1.0 + np.exp(-(X @ w_log)))).astype(np.float64)
    logistic = LogisticRegressionModel(X, y_log)

    w_pois = np.array([0.4, 0.3, -0.25, 0.15])
    y_pois = rng.poisson(np.exp(X @ w_pois)).astype(np.float64)
    poisson = PoissonRegressionModel(X, y_pois)

    theta0 = np.zeros(n)
    n_log = NewtonMethod(max_iter=15, tol=1e-13, mode="maximize").optimize(logistic, theta0)
    ng_log = NaturalGradientDescent(
        step_rule="fixed", learning_rate=1.0, max_iter=15, tol=1e-13, damping=0.0
    ).optimize(logistic, theta0)

    n_pois = NewtonMethod(max_iter=15, tol=1e-13, mode="maximize").optimize(poisson, theta0)
    ng_pois = NaturalGradientDescent(
        step_rule="fixed", learning_rate=1.0, max_iter=15, tol=1e-13, damping=0.0
    ).optimize(poisson, theta0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    ax1.semilogy(
        np.arange(len(n_log.grad_norms)),
        np.maximum(n_log.grad_norms, 1e-15),
        "-o",
        color=PALETTE["blue"],
        linewidth=2.3,
        markersize=6.0,
        label="Logistic GLM — Newton",
    )
    ax1.semilogy(
        np.arange(len(ng_log.grad_norms)),
        np.maximum(ng_log.grad_norms, 1e-15),
        "--x",
        color=PALETTE["orange"],
        linewidth=2.0,
        markersize=7.0,
        label="Logistic GLM — Natural Gradient",
    )
    ax1.semilogy(
        np.arange(len(n_pois.grad_norms)),
        np.maximum(n_pois.grad_norms, 1e-15),
        "-s",
        color=PALETTE["green"],
        linewidth=2.1,
        markersize=5.5,
        label="Poisson GLM — Newton",
    )
    ax1.semilogy(
        np.arange(len(ng_pois.grad_norms)),
        np.maximum(ng_pois.grad_norms, 1e-15),
        ":+",
        color=PALETTE["vermilion"],
        linewidth=2.2,
        markersize=8.0,
        label="Poisson GLM — Natural Gradient",
    )
    ax1.set_title(r"Canonical GLMs: $\mathcal{I}(\theta) = -H(\theta)$ Exactly")
    ax1.set_xlabel("Iteration $k$")
    ax1.set_ylabel(r"Score norm $\|\nabla_\theta l(\theta_k)\|_2$ (log scale)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Right panel: Non-GLM contrast (Gaussian mean_std curvature vs sigma)
    data = rng.normal(loc=2.0, scale=1.2, size=250)
    gauss = GaussianLocationScaleModel(data, "mean_std")
    mu_hat, sig_hat = gauss.mle_mean_std()
    sig_vals = np.linspace(0.7, 3.2, 160)
    neg_h_ss = []
    fim_ss = []
    for s in sig_vals:
        t = np.array([mu_hat, s])
        neg_h_ss.append(float(-gauss.hessian(t)[1, 1]))
        fim_ss.append(float(gauss.fisher_information(t)[1, 1]))

    ax2.plot(
        sig_vals,
        fim_ss,
        color=PALETTE["blue"],
        linewidth=2.3,
        label=r"Exact Fisher $\mathcal{I}_{\sigma\sigma}(\theta) = 2/\sigma^2 > 0$",
    )
    ax2.plot(
        sig_vals,
        neg_h_ss,
        "--",
        color=PALETTE["vermilion"],
        linewidth=2.2,
        label=r"Observed $-H_{\sigma\sigma}(\theta)$ (data-dependent)",
    )
    ax2.axhline(0.0, color=PALETTE["slate"], linewidth=1.0, linestyle=":")
    ax2.axvline(
        sig_hat,
        color=PALETTE["green"],
        linewidth=1.3,
        linestyle="-.",
        label=rf"MLE $\hat{{\sigma}} = {sig_hat:.2f}$ (coincide)",
    )
    ax2.fill_between(
        sig_vals,
        np.minimum(neg_h_ss, 0.0),
        0.0,
        where=np.asarray(neg_h_ss) < 0.0,
        color=PALETTE["vermilion"],
        alpha=0.14,
        label=r"$-H_{\sigma\sigma} < 0$ (non-concave region)",
    )
    ax2.set_title(r"Non-GLM Contrast: Gaussian $(\mu,\sigma)$ Curvature")
    ax2.set_xlabel(r"Standard deviation $\sigma$ (at $\mu = \hat{\mu}$)")
    ax2.set_ylabel("Curvature along $\\sigma$")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    return save_svg(fig, output_dir, "glm-newton-vs-natural-gradient.svg")


def fig_adaptive_optimizers_comparison(output_dir: Path) -> Path:
    """Figure 6: Adaptive optimizers on ill-conditioned Logistic Regression & Fisher approximation."""
    rng = np.random.default_rng(42)
    m, n = 300, 6
    scales = np.array([1.0, 0.15, 4.5, 0.25, 3.0, 0.6])
    X = rng.normal(size=(m, n)) * scales
    X[:, 0] = 1.0
    w_true = np.array([-0.2, 1.5, -0.4, 2.0, -0.5, 0.8])
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(X @ w_true)))).astype(np.float64)
    model = LogisticRegressionModel(X, y, l2_reg=1e-2)
    theta0 = np.zeros(n)

    newton = NewtonMethod(max_iter=30, tol=1e-13, line_search=True).optimize(model, theta0)
    f_star = newton.objective

    runs = [
        (
            "Gradient Descent",
            GradientDescent(learning_rate=5e-4, max_iter=400, tol=1e-10),
            PALETTE["slate"],
            ":",
        ),
        (
            "AdaGrad",
            AdaGrad(learning_rate=0.45, max_iter=400, tol=1e-10),
            PALETTE["sky"],
            "-.",
        ),
        (
            "RMSProp",
            RMSProp(learning_rate=0.015, max_iter=400, tol=1e-10),
            PALETTE["orange"],
            "--",
        ),
        ("Adam", Adam(learning_rate=0.12, max_iter=400, tol=1e-10), PALETTE["green"], "-"),
        (
            "AdamW",
            AdamW(learning_rate=0.12, weight_decay=1e-4, max_iter=400, tol=1e-10),
            PALETTE["purple"],
            "-",
        ),
        (
            "Newton / Natural Grad",
            NewtonMethod(max_iter=20, tol=1e-13, line_search=True),
            PALETTE["blue"],
            "-",
        ),
    ]

    fig = plt.figure(figsize=(11.8, 4.4), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1.0, 1.0])
    ax_conv = fig.add_subplot(gs[0, 0])
    ax_full = fig.add_subplot(gs[0, 1])
    ax_diag = fig.add_subplot(gs[0, 2])

    for label, opt, color, ls in runs:
        res = opt.optimize(model, theta0)
        gap = np.maximum(res.objectives - f_star, 1e-14)
        ax_conv.semilogy(
            np.arange(len(gap)), gap, linestyle=ls, linewidth=2.0, color=color, label=label
        )

    ax_conv.set_xlim(0, 250)
    ax_conv.set_ylim(1e-14, 2e2)
    ax_conv.set_title("Ill-Conditioned Logistic Regression")
    ax_conv.set_xlabel("Iteration $k$")
    ax_conv.set_ylabel(r"Suboptimality $f(\theta_k) - f(\theta^*)$")
    ax_conv.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.5)

    # Compare full Fisher vs diagonal empirical Fisher at theta_opt
    fim_full = model.fisher_information(newton.theta)
    emp_diag = np.diag(np.diag(model.empirical_fisher(newton.theta)))
    vmax = float(np.max(np.abs(fim_full)))

    im1 = ax_full.imshow(np.abs(fim_full), cmap="Blues", vmin=0.0, vmax=vmax)
    ax_full.set_title(
        r"Full Fisher $|\mathcal{I}(\theta^*)|$"
        + "\n"
        + r"$\mathcal{O}(n^2)$ mem, $\mathcal{O}(n^3)$ solve"
    )
    ax_full.set_xlabel("Parameter $j$")
    ax_full.set_ylabel("Parameter $i$")
    ax_full.grid(False)

    ax_diag.imshow(np.abs(emp_diag), cmap="Blues", vmin=0.0, vmax=vmax)
    ax_diag.set_title(
        r"Diagonal Empirical $\operatorname{diag}(\hat{\mathcal{I}})$"
        + "\n"
        + r"$\mathcal{O}(n)$ mem & solve"
    )
    ax_diag.set_xlabel("Parameter $j$")
    ax_diag.set_yticks([])
    ax_diag.grid(False)
    fig.colorbar(im1, ax=[ax_full, ax_diag], fraction=0.04, pad=0.03, label="Magnitude")

    return save_svg(fig, output_dir, "adaptive-optimizers-comparison.svg")


def fig_gaussian_max_entropy(output_dir: Path) -> Path:
    """Figure 7: Appendix B — Gaussian maximizes differential entropy for fixed (mu, sigma^2)."""
    mu, sigma = 0.0, 1.0
    b_lap = sigma / np.sqrt(2.0)
    s_log = sigma * np.sqrt(3.0) / np.pi
    half_w = sigma * np.sqrt(3.0)
    df_t = 5.0
    s_t = sigma * np.sqrt((df_t - 2.0) / df_t)

    dists = [
        (
            "Gaussian",
            lambda x: stats.norm.pdf(x, mu, sigma),
            -np.inf,
            np.inf,
            PALETTE["blue"],
            "-",
        ),
        (
            "Logistic",
            lambda x: stats.logistic.pdf(x, mu, s_log),
            -np.inf,
            np.inf,
            PALETTE["green"],
            "--",
        ),
        (
            r"Student-$t$ ($\nu=5$)",
            lambda x: stats.t.pdf(x, df_t, mu, s_t),
            -np.inf,
            np.inf,
            PALETTE["orange"],
            "-.",
        ),
        (
            "Laplace",
            lambda x: stats.laplace.pdf(x, mu, b_lap),
            -np.inf,
            np.inf,
            PALETTE["vermilion"],
            ":",
        ),
        (
            "Uniform",
            lambda x: stats.uniform.pdf(x, mu - half_w, 2.0 * half_w),
            mu - half_w,
            mu + half_w,
            PALETTE["purple"],
            "-",
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    xs = np.linspace(-4.0, 4.0, 500)

    labels = []
    entropies = []
    bar_colors = []

    for label, pdf, lo, hi, color, ls in dists:
        ax1.plot(xs, pdf(xs), linestyle=ls, linewidth=2.1, color=color, label=label)
        h_val = (
            gaussian_differential_entropy(sigma)
            if label == "Gaussian"
            else continuous_differential_entropy(lambda v, f=pdf: float(f(v)), lo, hi)
        )
        labels.append(label)
        entropies.append(h_val)
        bar_colors.append(color)

    ax1.set_title(r"Densities Matched to $\mu = 0,\; \sigma^2 = 1$")
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("Density $p(x)$")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    h_max = gaussian_differential_entropy(sigma)
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, entropies, color=bar_colors, alpha=0.88, height=0.58)
    ax2.axvline(
        h_max,
        color=PALETTE["navy"],
        linestyle="--",
        linewidth=1.6,
        label=rf"$\frac{{1}}{{2}}\ln(2\pi e \sigma^2) = {h_max:.4f}$",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(1.15, 1.60)
    ax2.set_xlabel("Differential entropy $h(p)$ (nats)")
    ax2.set_title(r"Maximum Entropy Bound: $h(q) - h(p) = D_{KL}(p \| q) \geq 0$")

    for bar, h_val in zip(bars, entropies, strict=True):
        gap = h_max - h_val
        text = f"{h_val:.4f}" if gap < 1e-9 else f"{h_val:.4f} (KL={gap:.4f})"
        ax2.text(
            h_val + 0.006,
            bar.get_y() + bar.get_height() / 2.0,
            text,
            va="center",
            fontsize=8.5,
            color="#1E293B",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2},
        )
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    return save_svg(fig, output_dir, "gaussian-max-entropy.svg")


def generate_all_figures(output_dir: Path, fmt: str = "svg") -> list[Path]:
    """Generate all seven report figures in ``svg`` or ``pdf`` vector format."""
    global _ACTIVE_FORMAT
    if fmt not in ("svg", "pdf"):
        raise ValueError(f"Unsupported format: {fmt}")
    _ACTIVE_FORMAT = fmt
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    generators = [
        fig_gd_ravine_vs_newton,
        fig_newton_quadratic_bowl,
        fig_kl_fisher_quadratic_approx,
        fig_reparameterization_invariance,
        fig_glm_newton_vs_natural_gradient,
        fig_adaptive_optimizers_comparison,
        fig_gaussian_max_entropy,
    ]
    return [gen(output_dir) for gen in generators]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate vector figures for the technical report."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/assets"),
        help="Directory where figure assets will be written.",
    )
    parser.add_argument(
        "--format",
        choices=("svg", "pdf"),
        default="svg",
        help="Vector output format (default: svg).",
    )
    args = parser.parse_args()
    for out in generate_all_figures(args.output_dir, fmt=args.format):
        print(f"Generated {out}")


if __name__ == "__main__":
    main()
