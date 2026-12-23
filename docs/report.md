# Optimization in Fundamental Machine Learning: From Gradient Descent to Natural Gradient and Adaptive Methods {#sec-title}

Author: LeatuyrBertyk / Phan Gia Loc (`phangialoc07@gmail.com`)

## Introduction and problem formulation {#sec-introduction}

While motivated by problem sets from Stanford University's CS229 (*Machine Learning*) course, the mathematical exposition, overall outline, and proofs presented in this report are the author's own work, synthesizing the progression from first-order gradient descent and Newton's method to Kullback–Leibler divergence, Fisher information, natural gradient, and modern adaptive optimizers. Machine learning constructs and optimizes a theoretical model to make predictions on empirical tasks using observed data. Within supervised learning, we are given an input dataset $\{(x^{(i)}, y^{(i)})\}_{i=1}^m$, where $X = \{x^{(i)}\}_{i=1}^m$ denotes the feature observations and $y = \{y^{(i)}\}_{i=1}^m$ denotes the corresponding labels in classification or target responses in regression. Modeling $X$ as realizations drawn from an unknown probability distribution (such as Gaussian, binomial, or Poisson) with unknown parameter vector $\theta$ splits supervised learning into two primary paradigms: **discriminative models**, which estimate the conditional distribution $p(y \mid x)$ directly, and **generative models**, which model the joint distribution $p(x, y)$.

Under either paradigm, theoretical parameter estimation relies on the assumption that observations are independent and identically distributed (i.i.d.). Given this assumption, **maximum likelihood estimation** (MLE) defines the likelihood objective

$$
f(\theta) = L(\theta \mid X) = \prod_{i=1}^m p(x_i \mid \theta).
$$

Transforming the likelihood (typically via the negative log-likelihood) reduces parameter estimation to finding a column vector $\theta \in \mathbb{R}^{n \times 1}$ that minimizes a scalar objective function $f : \mathbb{R}^n \to \mathbb{R}$:

$$
\min_{\theta \in \mathbb{R}^n} f(\theta).
$$

The first-order necessary condition $\nabla f(\theta) = 0$ generally yields a nonlinear system without a closed-form solution, or a closed-form solution with prohibitive computational complexity such as the $\mathcal{O}(n^3)$ normal equation in linear regression (derived in [Appendix A](#sec-appendix-a)). Parameter estimation therefore relies on iterative updates of the form

$$
\theta_{k+1} = \theta_k \pm \left.\nabla_\theta f(\theta)\right|_{\theta = \theta_k},
$$

where the plus sign defines **gradient ascent** (maximization) and the minus sign defines **gradient descent** (minimization). Since minimizing a nonnegative loss function is algebraically equivalent to maximizing its negation, we state the first-order and second-order analyses in minimization form, and switch explicitly to log-likelihood maximization when analyzing statistical models in [Section 4](#sec-natural-gradient). Depending on how $\nabla_\theta f(\theta)$ aggregates over the dataset, one obtains batch (all $m$ samples), mini-batch (e.g., 32 or 64 samples), or stochastic (a single sample) updates. Throughout this report, every vector is treated as a column vector of dimension $n \times 1$.

## 1. Gradient descent {#sec-gradient-descent}

### 1.1 Geometric intuition and first-order derivation {#sec-gd-derivation}

Suppose an objective $f : \mathbb{R}^n \to \mathbb{R}$ is continuously differentiable at the current iterate $\theta_k$. Approximating $f(\theta_k + d)$ locally by its first-order Taylor expansion defines the tangent hyperplane

$$
f(\theta_k + d) \approx f(\theta_k) + \nabla f(\theta_k)^T d.
$$

To decrease $f$ as rapidly as possible subject to a fixed Euclidean step length $\|d\|_2 = \epsilon > 0$, we minimize the inner product $\nabla f(\theta_k)^T d$.

**Proposition 1 (Steepest Euclidean descent direction).** For any nonzero gradient $\nabla f(\theta_k) \in \mathbb{R}^n$ and fixed radius $\epsilon > 0$, the vector $d \in \mathbb{R}^n$ minimizing $\nabla f(\theta_k)^T d$ subject to $\|d\|_2 = \epsilon$ is uniquely oriented along $-\nabla f(\theta_k)$.

**Proof.** By the Cauchy–Schwarz inequality,

$$
\nabla f(\theta_k)^T d \ge -\|\nabla f(\theta_k)\|_2 \cdot \|d\|_2 = -\epsilon \|\nabla f(\theta_k)\|_2.
$$

Equality holds if and only if $d$ is negatively collinear with $\nabla f(\theta_k)$, namely $d = -\epsilon \frac{\nabla f(\theta_k)}{\|\nabla f(\theta_k)\|_2}$. Hence the locally steepest descent direction is $-\nabla f(\theta_k)$.

Introducing a positive **learning rate** $\alpha > 0$ governing the step length yields the gradient descent iteration

$$
\theta_{k+1} = \theta_k - \alpha \nabla f(\theta_k).
$$

### 1.2 Computational trade-offs and limitations {#sec-gd-evaluation}

Gradient descent requires only $\mathcal{O}(n)$ time and $\mathcal{O}(n)$ memory per iteration beyond gradient evaluation, making it tractable for high-dimensional neural networks with billions of parameters. However, it suffers from two structural weaknesses:

1. Sensitivity to $\alpha$: an excessively small learning rate yields slow linear convergence, whereas an oversized learning rate ($\alpha > 2 / \lambda_{\max}$ on a convex quadratic) induces oscillation and divergence.
2. Blindness to curvature: gradient descent inspects only local slope and ignores second-order geometry. On ill-conditioned landscapes featuring narrow valleys (ravines), the iterates zig-zag across the steep walls and make slow progress along the valley floor, as shown in [Figure 1](#fig-gd-vs-newton).

![Comparison of Gradient Descent zig-zagging in an ill-conditioned quadratic ravine against Newton's single-step jump and learning-rate sensitivity.](assets/gd-ravine-vs-newton.svg){#fig-gd-vs-newton}

## 2. Newton's method {#sec-newton-method}

### 2.1 Matrix calculus preliminaries and second-order derivation {#sec-newton-derivation}

To incorporate local curvature alongside slope, we approximate $f$ around $\theta_k$ using a second-order quadratic model. For a scalar function $f : \mathbb{R}^{n \times n} \to \mathbb{R}$ of a matrix $A \in \mathbb{R}^{n \times n}$, the derivative $\nabla_A f$ is the matrix $B \in \mathbb{R}^{n \times n}$ with entries $B_{ij} = \frac{\partial f}{\partial A_{ij}}$. For vectors $x, a \in \mathbb{R}^n$ and $A \in \mathbb{R}^{n \times n}$, standard linear algebra yields two identities:

$$
\nabla_x (a^T x) = a,
$$

$$
\nabla_x (x^T A x) = (A + A^T) x.
$$

In particular, when $A$ is symmetric ($A = A^T$), the quadratic derivative simplifies to $\nabla_x (x^T A x) = 2Ax$.

Assuming $f : \mathbb{R}^n \to \mathbb{R}$ is twice continuously differentiable at $\theta_k$, the second-order Taylor expansion around $\theta_k$ is the quadratic model

$$
f(\theta_k + d) \approx q(d) = f(\theta_k) + \nabla f(\theta_k)^T d + \frac{1}{2} d^T H(\theta_k) d,
$$

where $H(\theta_k) = \nabla^2 f(\theta_k) \in \mathbb{R}^{n \times n}$ is the symmetric **Hessian matrix** with entries $H_{ij} = \frac{\partial^2 f}{\partial \theta_i \partial \theta_j}$.

**Proposition 2 (Newton step).** If $H(\theta_k)$ is symmetric positive definite, the unique minimizer of $q(d)$ is $d = -H(\theta_k)^{-1} \nabla f(\theta_k)$.

**Proof.** Differentiating $q(d)$ with respect to $d$ and applying symmetry of $H(\theta_k)$ gives

$$
\nabla_d q(d) = \nabla f(\theta_k) + H(\theta_k) d = 0 \implies d = -H(\theta_k)^{-1} \nabla f(\theta_k).
$$

Since $\nabla_d^2 q(d) = H(\theta_k) \succ 0$, this stationary point is the unique global minimizer of $q(d)$.

Geometrically, Newton's method fits a tangent paraboloid to $f$ at $\theta_k$ and jumps directly to the bottom of that paraboloid, yielding the pure Newton update

$$
\theta_{k+1} = \theta_k - H(\theta_k)^{-1} \nabla f(\theta_k).
$$

In practice, one introduces a step size $\alpha_k \in (0, 1]$ (typically selected via backtracking line search) to obtain the **damped Newton update**

$$
\theta_{k+1} = \theta_k - \alpha_k H(\theta_k)^{-1} \nabla f(\theta_k).
$$

![Local second-order Taylor paraboloids at successive Newton iterates on a smooth 1D convex objective and the resulting quadratic versus linear error decay.](assets/newton-quadratic-bowl.svg){#fig-newton-bowl}

### 2.2 Convergence rate, bottlenecks, and geometric motivation {#sec-newton-evaluation}

Near a nondegenerate minimum, Newton's method achieves **quadratic convergence**, approximately doubling the number of accurate digits at each iteration, and solves strictly convex quadratic functions in exactly one step ([Figure 1](#fig-gd-vs-newton) and [Figure 2](#fig-newton-bowl)). Its computational bottleneck is severe in high dimensions: storing $H(\theta_k)$ requires $\mathcal{O}(n^2)$ memory, and solving $H(\theta_k) d = -\nabla f(\theta_k)$ requires $\mathcal{O}(n^3)$ time per iteration.

A deeper conceptual limitation affects both gradient descent and Newton's method: both measure step sizes through the Euclidean geometry of the parameter vector $\theta$. In probabilistic machine learning, however, $\theta$ is merely a coordinate label for a probability distribution $P_\theta$. A small Euclidean perturbation in $\theta$ can deform $P_\theta$ dramatically in some regions of parameter space while leaving $P_\theta$ nearly unchanged in others. Measuring discrepancy directly between probability distributions motivates the Kullback–Leibler divergence.

## 3. KL Divergence and maximum likelihood estimation {#sec-kl-mle}

### 3.1 Entropy, cross-entropy, and discrete KL divergence {#sec-info-theory}

Let $P(X)$ and $Q(X)$ be discrete probability distributions over a countable alphabet $\mathcal{X}$. For notational simplicity we assume $P(x) > 0$ and $Q(x) > 0$ on $\mathcal{X}$, adopting the standard continuity convention $0 \log 0 = 0$.

**Definition 1 (Discrete KL divergence).** The **Kullback–Leibler divergence** from $Q$ to $P$ is defined as

$$
D_{KL}(P \| Q) = \sum_{x \in \mathcal{X}} P(x) \log \frac{P(x)}{Q(x)},
$$

also written explicitly as $D_{KL}(P(X) \| Q(X))$.

**Definition 2 (Shannon entropy and cross-entropy).** The **entropy** of $P(X)$ and the **cross-entropy** of $P(X)$ relative to $Q(X)$ are defined respectively by

$$
H(P) = -\sum_{x \in \mathcal{X}} P(x) \log P(x),
$$

$$
H(P, Q) = -\sum_{x \in \mathcal{X}} P(x) \log Q(x).
$$

From coding theory, when symbols $x \in \mathcal{X}$ are transmitted over a channel with long-run frequencies $P(x)$, the entropy $H(P)$ is the optimal lower bound on the average number of bits per symbol achievable by any lossless prefix code (using base-2 logarithms). For example, a uniform distribution over $K = 32$ symbols has entropy $H(P) = \log_2 32 = 5$ bits per symbol. If a code optimized for a mismatched distribution $Q(X)$ is applied to symbols actually distributed according to $P(X)$, the resulting long-run coding rate is the cross-entropy $H(P, Q)$. Expanding the logarithm immediately expresses $D_{KL}(P \| Q)$ as the excess coding penalty:

$$
\begin{aligned}
D_{KL}(P \| Q) &= \sum_{x \in \mathcal{X}} P(x) \log \frac{P(x)}{Q(x)} \\
&= \sum_{x \in \mathcal{X}} P(x) \log P(x) - \sum_{x \in \mathcal{X}} P(x) \log Q(x) \\
&= H(P, Q) - H(P).
\end{aligned}
$$

### 3.2 Fundamental properties {#sec-kl-properties}

**Theorem 1 (Non-negativity / Gibbs' inequality).** For all discrete probability distributions $P$ and $Q$ over $\mathcal{X}$,

$$
\forall P, Q \quad D_{KL}(P \| Q) \ge 0,
$$

with $D_{KL}(P \| Q) = 0$ if and only if $P = Q$.

**Proof.** We apply Jensen's inequality: for a strictly convex function $\phi$ and a random variable $Z$, $\mathbb{E}[\phi(Z)] \ge \phi(\mathbb{E}[Z])$, with equality if and only if $Z = \mathbb{E}[Z]$ almost surely. Taking $\phi(t) = -\log t$ (strictly convex on $(0, \infty)$) and $Z = Q(X) / P(X)$ under $X \sim P$, we obtain

$$
\begin{aligned}
D_{KL}(P \| Q) &= \sum_{x \in \mathcal{X}} P(x) \log \frac{P(x)}{Q(x)} = -\sum_{x \in \mathcal{X}} P(x) \log \frac{Q(x)}{P(x)} = \mathbb{E}\left[-\log \frac{Q(x)}{P(x)}\right] \\
&\ge -\log \mathbb{E}\left[\frac{Q(x)}{P(x)}\right] = -\log \left(\sum_{x \in \mathcal{X}} P(x) \frac{Q(x)}{P(x)}\right) = -\log \sum_{x \in \mathcal{X}} Q(x) \\
&= -\log 1 = 0.
\end{aligned}
$$

Equality holds if and only if $\frac{Q(x)}{P(x)} = \mathbb{E}\left[\frac{Q(x)}{P(x)}\right] = 1$ for every $x$ with $P(x) > 0$, that is, $P = Q$.

**Theorem 2 (Equivalence of KL minimization and MLE).** Given a training set $\{x^{(i)}\}_{i=1}^m$, define the **empirical distribution** $\hat{P}(x) = \frac{1}{m} \sum_{i=1}^m \mathbf{1}\{x^{(i)} = x\}$, and let $\{P_\theta\}$ be a parametric family indexed by $\theta$. Then minimizing $D_{KL}(\hat{P} \| P_\theta)$ is equivalent to maximum likelihood estimation:

$$
\arg\min_\theta D_{KL}(\hat{P} \| P_\theta) = \arg\max_\theta \sum_{i=1}^m \log P_\theta(x^{(i)}).
$$

**Proof.** Expanding $D_{KL}(\hat{P} \| P_\theta)$ gives

$$
D_{KL}(\hat{P} \| P_\theta) = \sum_{x \in \mathcal{X}} \hat{P}(x) \log \frac{\hat{P}(x)}{P_\theta(x)} = \sum_{x \in \mathcal{X}} \hat{P}(x) \log \hat{P}(x) - \sum_{x \in \mathcal{X}} \hat{P}(x) \log P_\theta(x).
$$

Because the first term $-H(\hat{P})$ does not depend on $\theta$,

$$
\begin{aligned}
\arg\min_\theta D_{KL}(\hat{P} \| P_\theta) &= \arg\min_\theta \left(\sum_{x \in \mathcal{X}} \hat{P}(x) \log \hat{P}(x) - \sum_{x \in \mathcal{X}} \hat{P}(x) \log P_\theta(x)\right) \\
&= \arg\max_\theta \sum_{x \in \mathcal{X}} \hat{P}(x) \log P_\theta(x) \\
&= \arg\max_\theta \sum_{x \in \mathcal{X}} \left(\frac{1}{m} \sum_{i=1}^m \mathbf{1}\{x^{(i)} = x\}\right) \log P_\theta(x) \\
&= \arg\max_\theta \sum_{i=1}^m \log P_\theta(x^{(i)}).
\end{aligned}
$$

## 4. KL Divergence, Fisher information, and natural gradient {#sec-natural-gradient}

For continuous distributions with probability density functions $p(x)$ and $q(x)$ on $\mathbb{R}$, the KL divergence is defined by

$$
\begin{aligned}
D_{KL}(p \| q) &= \int_{-\infty}^{\infty} p(x) \log \frac{p(x)}{q(x)} \, dx \\
&= \int_{-\infty}^{\infty} p(x) \log p(x) \, dx - \int_{-\infty}^{\infty} p(x) \log q(x) \, dx \\
&= \mathbb{E}_{x \sim p(x)}[\log p(x)] - \mathbb{E}_{x \sim p(x)}[\log q(x)].
\end{aligned}
$$

A central property of $D_{KL}(P \| Q)$ is **reparameterization invariance**: the divergence depends solely on the probability distributions $P$ and $Q$, never on how those distributions are parameterized (for instance, mean–variance versus natural parameters of an exponential family). By contrast, the Euclidean gradient $\nabla_\theta l(\theta)$ is not invariant under smooth nonlinear reparameterizations. Consequently, a fixed Euclidean step in parameter space may induce an arbitrarily large or negligibly small change in $D_{KL}$.

The **natural gradient** resolves this mismatch by constraining each step to lie on a contour of fixed KL divergence $D_{KL}(p_\theta \| p_{\theta+d}) = c$ around the current distribution $p_\theta$, and moving to the distribution on that contour that maximizes the log-likelihood objective. We now derive this procedure from first principles for a parametric density $p(y; \theta)$ with $\theta \in \mathbb{R}^n$, under standard regularity conditions permitting differentiation under the integral sign.

### 4.1 Score function {#sec-score-function}

**Definition 3 (Score function).** The **score function** associated with $p(y; \theta)$ is the gradient vector $\nabla_\theta \log p(y; \theta) \in \mathbb{R}^n$, measuring the sensitivity of the log-likelihood to $\theta$.

**Lemma 1 (Zero expected score).** For every parameter $\theta$ satisfying regularity conditions,

$$
\mathbb{E}_{y \sim p(y; \theta)}\left[\left.\nabla_{\theta'} \log p(y; \theta')\right|_{\theta'=\theta}\right] = 0.
$$

**Proof.** Using $\nabla_\theta \log p(y; \theta) = \frac{\nabla_\theta p(y; \theta)}{p(y; \theta)}$ and interchanging differentiation and integration,

$$
\begin{aligned}
\mathbb{E}_{y \sim p(y; \theta)}\left[\left.\nabla_{\theta'} \log p(y; \theta')\right|_{\theta'=\theta}\right] &= \mathbb{E}_{y \sim p(y; \theta)}\left[\frac{\nabla_\theta p(y; \theta)}{p(y; \theta)}\right] \\
&= \int_{-\infty}^{\infty} p(y; \theta) \frac{\nabla_\theta p(y; \theta)}{p(y; \theta)} \, dy \\
&= \int_{-\infty}^{\infty} \nabla_\theta p(y; \theta) \, dy = \nabla_\theta \int_{-\infty}^{\infty} p(y; \theta) \, dy \\
&= \nabla_\theta 1 = 0.
\end{aligned}
$$

### 4.2 Fisher information matrix {#sec-fisher-information}

**Definition 4 (Fisher information matrix).** The **Fisher information matrix** $\mathcal{I}(\theta) \in \mathbb{R}^{n \times n}$ is defined as the covariance matrix of the score function:

$$
\mathcal{I}(\theta) = \operatorname{Cov}_{y \sim p(y; \theta)}\left[\left.\nabla_{\theta'} \log p(y; \theta')\right|_{\theta'=\theta}\right].
$$

**Proposition 3 (Second-moment form of Fisher information).** The Fisher information matrix equals the expected outer product of the score function:

$$
\mathcal{I}(\theta) = \mathbb{E}_{y \sim p(y; \theta)}\left[\left.\nabla_{\theta'} \log p(y; \theta') \nabla_{\theta'} \log p(y; \theta')^T\right|_{\theta'=\theta}\right].
$$

**Proof.** For any random vector $X$, $\operatorname{Cov}[X] = \mathbb{E}[(X - \mathbb{E}[X])(X - \mathbb{E}[X])^T]$, which reduces to $\mathbb{E}[XX^T]$ whenever $\mathbb{E}[X] = 0$. Applying [Lemma 1](#sec-score-function) directly yields the identity.

### 4.3 Negative expected Hessian form of Fisher information {#sec-fisher-hessian}

**Proposition 4 (Curvature form of Fisher information).** Under twice-differentiable regularity conditions permitting two derivatives under the integral sign,

$$
\mathbb{E}_{y \sim p(y; \theta)}\left[\left.-\nabla_{\theta'}^2 \log p(y; \theta')\right|_{\theta'=\theta}\right] = \mathcal{I}(\theta).
$$

**Proof.** Entrywise, $\frac{\partial \log p(y; \theta)}{\partial \theta_i} = \frac{1}{p(y; \theta)} \frac{\partial p(y; \theta)}{\partial \theta_i}$, so by [Proposition 3](#sec-fisher-information),

$$
\begin{aligned}
\mathcal{I}(\theta)_{ij} &= \mathbb{E}_{y \sim p(y; \theta)}\left[\frac{\partial \log p(y; \theta)}{\partial \theta_i} \frac{\partial \log p(y; \theta)}{\partial \theta_j}\right] \\
&= \mathbb{E}_{y \sim p(y; \theta)}\left[\frac{1}{(p(y; \theta))^2} \frac{\partial p(y; \theta)}{\partial \theta_i} \frac{\partial p(y; \theta)}{\partial \theta_j}\right].
\end{aligned}
$$

Differentiating once more with respect to $\theta_j$ gives

$$
\frac{\partial^2 \log p(y; \theta)}{\partial \theta_i \partial \theta_j} = -\frac{1}{(p(y; \theta))^2} \frac{\partial p(y; \theta)}{\partial \theta_i} \frac{\partial p(y; \theta)}{\partial \theta_j} + \frac{1}{p(y; \theta)} \frac{\partial^2 p(y; \theta)}{\partial \theta_i \partial \theta_j}.
$$

Taking the negative expectation under $y \sim p(y; \theta)$ yields

$$
\begin{aligned}
\mathbb{E}_{y \sim p(y; \theta)}\left[\left.-\nabla_{\theta'}^2 \log p(y; \theta')\right|_{\theta'=\theta}\right]_{ij} &= \mathbb{E}_{y \sim p(y; \theta)}\left[\frac{1}{(p(y; \theta))^2} \frac{\partial p(y; \theta)}{\partial \theta_i} \frac{\partial p(y; \theta)}{\partial \theta_j}\right] - \mathbb{E}_{y \sim p(y; \theta)}\left[\frac{1}{p(y; \theta)} \frac{\partial^2 p(y; \theta)}{\partial \theta_i \partial \theta_j}\right] \\
&= \mathcal{I}(\theta)_{ij} - \int_{-\infty}^{\infty} p(y; \theta) \frac{1}{p(y; \theta)} \frac{\partial^2 p(y; \theta)}{\partial \theta_i \partial \theta_j} \, dy \\
&= \mathcal{I}(\theta)_{ij} - \frac{\partial^2}{\partial \theta_i \partial \theta_j} \int_{-\infty}^{\infty} p(y; \theta) \, dy \\
&= \mathcal{I}(\theta)_{ij} - 0 = \mathcal{I}(\theta)_{ij}.
\end{aligned}
$$

Thus the Fisher information matrix equals the expected negative curvature of the log-likelihood at $\theta$: steeper expected curvature corresponds to higher Fisher information and tighter parameter identifiability from finite samples.

### 4.4 Local quadratic approximation of KL divergence {#sec-kl-taylor}

**Proposition 5 (Fisher metric approximation of KL divergence).** For a small parameter perturbation $d \in \mathbb{R}^n$,

$$
D_{KL}(p_\theta \| p_{\theta + d}) \approx \frac{1}{2} d^T \mathcal{I}(\theta) d,
$$

with truncation error $\mathcal{O}(\|d\|_2^3)$.

**Proof.** Treat $\theta$ as fixed and expand $\log p(y; \tilde{\theta})$ around $\theta$ to second order, then substitute $\tilde{\theta} = \theta + d$:

$$
\begin{aligned}
\log p(y; \tilde{\theta}) &\approx \log p(y; \theta) + (\tilde{\theta} - \theta)^T \left.\nabla_{\theta'} \log p(y; \theta')\right|_{\theta'=\theta} + \frac{1}{2} (\tilde{\theta} - \theta)^T \left(\left.\nabla_{\theta'}^2 \log p(y; \theta')\right|_{\theta'=\theta}\right) (\tilde{\theta} - \theta) \\
&= \log p(y; \theta) + d^T \left.\nabla_{\theta'} \log p(y; \theta')\right|_{\theta'=\theta} + \frac{1}{2} d^T \left(\left.\nabla_{\theta'}^2 \log p(y; \theta')\right|_{\theta'=\theta}\right) d.
\end{aligned}
$$

Taking the expectation over $y \sim p(y; \theta)$ causes the linear term to vanish by [Lemma 1](#sec-score-function), while the quadratic term simplifies via [Proposition 4](#sec-fisher-hessian):

$$
\begin{aligned}
\mathbb{E}_{y \sim p(y; \theta)}[\log p(y; \tilde{\theta})] &\approx \mathbb{E}_{y \sim p(y; \theta)}[\log p(y; \theta)] + \frac{1}{2} d^T \mathbb{E}_{y \sim p(y; \theta)}\left[\left.\nabla_{\theta'}^2 \log p(y; \theta')\right|_{\theta'=\theta}\right] d \\
&= \mathbb{E}_{y \sim p(y; \theta)}[\log p(y; \theta)] - \frac{1}{2} d^T \mathcal{I}(\theta) d.
\end{aligned}
$$

Substituting into the definition of $D_{KL}$ yields

$$
D_{KL}(p_\theta \| p_{\theta + d}) = \mathbb{E}_{y \sim p(y; \theta)}[\log p(y; \theta)] - \mathbb{E}_{y \sim p(y; \theta)}[\log p(y; \tilde{\theta})] \approx \frac{1}{2} d^T \mathcal{I}(\theta) d.
$$

![Exact KL divergence contour compared against its Fisher quadratic ellipse and Euclidean circle, alongside log-log verification of cubic remainder scaling.](assets/kl-fisher-quadratic-approx.svg){#fig-kl-fisher}

### 4.5 Derivation of the natural gradient step {#sec-ng-derivation}

Let $l(\theta) = \log p(y; \theta)$ be the log-likelihood objective and let $c > 0$ be a small target KL divergence radius. The constrained optimization problem defining the natural gradient update $d^*$ is

$$
d^* = \arg\max_d l(\theta + d) \quad \text{subject to} \quad D_{KL}(p_\theta \| p_{\theta + d}) = c.
$$

**Theorem 3 (Natural gradient update via Lagrange multipliers).** Replacing $l(\theta + d)$ by its first-order Taylor expansion and $D_{KL}(p_\theta \| p_{\theta + d})$ by the Fisher quadratic form $\frac{1}{2} d^T \mathcal{I}(\theta) d$ (with $\mathcal{I}(\theta) \succ 0$), the constrained maximizer is

$$
d^* = \sqrt{\frac{2c}{\left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta}^T \mathcal{I}(\theta)^{-1} \left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta}}} \, \mathcal{I}(\theta)^{-1} \left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta},
$$

or equivalently, in terms of the score $g = \nabla_\theta l(\theta) = \frac{\nabla_\theta p(y; \theta)}{p(y; \theta)}$,

$$
d^* = \sqrt{\frac{2c}{g^T \mathcal{I}(\theta)^{-1} g}} \, \mathcal{I}(\theta)^{-1} g.
$$

**Proof.** Expanding $l(\theta + d)$ to first order gives

$$
\begin{aligned}
l(\theta + d) &\approx l(\theta) + d^T \left.\nabla_{\theta'} l(\theta')\right|_{\theta'=\theta} \\
&= \log p(y; \theta) + d^T \left.\nabla_{\theta'} \log p(y; \theta')\right|_{\theta'=\theta} \\
&= \log p(y; \theta) + d^T \frac{\left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta}}{p(y; \theta)}.
\end{aligned}
$$

Forming the Lagrangian $\mathcal{L}(d, \lambda) = l(\theta + d) - \lambda [D_{KL}(p_\theta \| p_{\theta + d}) - c]$ with multiplier $\lambda \in \mathbb{R}_+$ and inserting [Proposition 5](#sec-kl-taylor),

$$
\mathcal{L}(d, \lambda) \approx \log p(y; \theta) + d^T \frac{\left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta}}{p(y; \theta)} - \lambda \left[\frac{1}{2} d^T \mathcal{I}(\theta) d - c\right].
$$

Setting the stationarity condition $\nabla_d \mathcal{L}(d, \lambda) = 0$ yields

$$
\nabla_d \mathcal{L}(d, \lambda) \approx \frac{\left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta}}{p(y; \theta)} - \lambda \mathcal{I}(\theta) d = 0 \implies \tilde{d} = \frac{1}{\lambda} \mathcal{I}(\theta)^{-1} \frac{\left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta}}{p(y; \theta)}.
$$

Enforcing the constraint $\nabla_\lambda \mathcal{L}(d, \lambda) = 0$ by substituting $\tilde{d}$ gives

$$
\begin{aligned}
\nabla_\lambda \mathcal{L}(d, \lambda) &\approx c - \frac{1}{2} \tilde{d}^T \mathcal{I}(\theta) \tilde{d} \\
&= c - \frac{1}{2 \lambda^2 (p(y; \theta))^2} \left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta}^T \mathcal{I}(\theta)^{-1} \left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta} = 0.
\end{aligned}
$$

Solving for $\lambda > 0$ yields

$$
\lambda = \sqrt{\frac{1}{2c (p(y; \theta))^2} \left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta}^T \mathcal{I}(\theta)^{-1} \left.\nabla_{\theta'} p(y; \theta')\right|_{\theta'=\theta}}.
$$

Substituting $\lambda$ back into $\tilde{d}$ cancels the scalar factor $p(y; \theta) > 0$ and produces the stated closed form for $d^*$.

[Figure 4](#fig-reparam-invariance) demonstrates the geometric consequence of [Theorem 3](#sec-ng-derivation): when optimizing a 1D Gaussian MLE under three distinct coordinate systems, $(\mu, \sigma)$, $(\mu, \log \sigma)$, and $(\mu, \sigma^2)$, Euclidean gradient descent follows three completely different paths in distribution space, whereas natural gradient traces virtually the same invariant curve.

![Optimization trajectories mapped into Gaussian distribution space under three parameterizations: Gradient Descent depends strongly on coordinates, whereas Natural Gradient is invariant.](assets/reparameterization-invariance.svg){#fig-reparam-invariance}

### 4.6 Relationship to Newton's method on generalized linear models {#sec-glm-connection}

Comparing Newton's method for log-likelihood maximization with the natural gradient update reveals an exact equivalence on canonical-link generalized linear models (GLMs). In Newton's method,

$$
\theta := \theta - H^{-1} \nabla_\theta l(\theta).
$$

In natural gradient ascent, using $\mathcal{I}(\theta) = \mathbb{E}_{y \sim p(y; \theta)}[-\nabla_\theta^2 l(\theta)] = -\mathbb{E}_{y \sim p(y; \theta)}[H]$,

$$
\theta := \theta + \tilde{d} = \theta + \frac{1}{\lambda} \mathcal{I}(\theta)^{-1} \nabla_\theta l(\theta) = \theta - \frac{1}{\lambda} \mathbb{E}_{y \sim p(y; \theta)}[H]^{-1} \nabla_\theta l(\theta).
$$

For canonical-link GLMs (such as Gaussian linear regression, Bernoulli logistic regression, and Poisson log-linear regression), the log-likelihood takes the exponential-family form $l(\theta) = \sum_{i=1}^m [y^{(i)} \eta_i - a(\eta_i) + b(y^{(i)})]$ with $\eta_i = \theta^T x^{(i)}$. Differentiating twice removes $y^{(i)}$ completely:

$$
H(\theta) = -\sum_{i=1}^m a''(\theta^T x^{(i)}) \, x^{(i)} (x^{(i)})^T.
$$

Because $H(\theta)$ is independent of $y$, we have $\mathbb{E}_{y \sim p(y; \theta)}[H(\theta)] = H(\theta)$, and therefore $\mathcal{I}(\theta) = -H(\theta)$ identically. Hence the Newton direction and the natural gradient direction coincide exactly on canonical GLMs. Outside canonical GLMs, for example in the Gaussian location-scale model parameterized by $(\mu, \sigma)$, the observed Hessian $H(\theta)$ depends on the observed data $y$ and diverges from $-\mathcal{I}(\theta)$ away from the MLE, as illustrated in [Figure 5](#fig-glm-newton-ng).

![Exact coincidence of Newton's method and Natural Gradient on logistic and Poisson GLMs, contrasted with observed Hessian versus Fisher curvature in the non-GLM Gaussian (mu, sigma) parameterization.](assets/glm-newton-vs-natural-gradient.svg){#fig-glm-newton-ng}

## 5. From Fisher information to modern adaptive optimizers {#sec-adaptive-optimizers}

Although natural gradient resolves parameterization dependence and aligns with Newton's method on GLMs, it inherits Newton's computational barrier: storing the full $n \times n$ Fisher matrix costs $\mathcal{O}(n^2)$ memory and solving $\mathcal{I}(\theta) d = \nabla l(\theta)$ costs $\mathcal{O}(n^3)$ time, which is infeasible for deep neural networks with millions or billions of parameters.

Modern **adaptive optimizers**, including AdaGrad, RMSProp, Adam, and AdamW, bridge this gap through two pragmatic approximations to $\mathcal{I}(\theta)$:

1. Empirical estimation from training gradients: rather than taking the theoretical expectation over $y \sim p(y; \theta)$, curvature is estimated directly from the mini-batch gradients $g_t$ observed during training.
2. Diagonal restriction: all off-diagonal cross-parameter correlations are discarded, retaining only the main diagonal $\operatorname{diag}(g_t \odot g_t)$ (and using an elementwise square-root preconditioner for numerical stability).

These two reductions collapse matrix inversion into independent elementwise divisions, restoring $\mathcal{O}(n)$ memory and $\mathcal{O}(n)$ time per iteration while endowing each coordinate with an adaptive effective learning rate scaled to its local gradient curvature. Within this family, RMSProp tracks an exponential moving average of squared gradients suited to non-stationary settings; Adam combines first-moment momentum with bias-corrected second-moment scaling; and AdamW decouples weight decay from the adaptive gradient denominator, making it the standard optimizer across modern vision, diffusion, and large language models. More recent curvature-aware methods such as K-FAC and Shampoo occupy the intermediate regime, recovering block-diagonal off-diagonal Fisher structure per layer while remaining tractable on modern accelerators.

![Convergence comparison on ill-conditioned logistic regression across first-order, adaptive, and second-order methods, paired with full Fisher versus diagonal empirical Fisher sparsity.](assets/adaptive-optimizers-comparison.svg){#fig-adaptive-comparison}

## 6. Empirical validation and implementation verification {#sec-validation}

Every mathematical claim, identity, and optimization method derived above is implemented in Python under `src/natural_descent/` and verified automatically via `pytest` (30 tests covering finite-difference derivative checks, edge cases, and all theorems) and `scripts/run_validation.py`. All measurements below were produced deterministically with `seed = 42`.

| Paper Section       | Validation Check                                                       | Measured Metric                                            | Result                             | Status |
| :------------------ | :--------------------------------------------------------------------- | :--------------------------------------------------------- | :--------------------------------- | :----- |
| Appendix A & Sec. 2 | Normal equation vs. 1-step Newton & GD                                 | $\|\theta_{\text{Newton}} - \theta_{\text{NE}}\|_2$        | $0.000 \times 10^{0}$ (1 step)     | PASS   |
| Sec. 1 & Sec. 2     | Ill-conditioned ravine ($\kappa = 50$)                                 | Newton iterations vs. GD                                   | $1$ vs. $500$                      | PASS   |
| Sec. 2              | Quadratic convergence on smooth 1D convex $f$                          | $\max \lvert e_{k+1}\rvert / \lvert e_k\rvert^2$           | $9.529 \times 10^{-2}$ (6 iters)   | PASS   |
| Sec. 3(a)–(b)       | Gibbs' inequality, $H(U_{32}) = 5$ bits, MLE–KL                        | $D_{KL}(\hat{P} \parallel P_{\theta_{\text{MLE}}})$        | $4.208 \times 10^{-17}$            | PASS   |
| Sec. 4(a)–(c)       | $\mathbb{E}[s] = 0$, $\mathbb{E}[ss^T] = \mathbb{E}[-H] = \mathcal{I}$ | Max identity residual                                      | $9.478 \times 10^{-16}$            | PASS   |
| Sec. 4(d)           | Fisher quadratic approximation of $D_{KL}$                             | Empirical truncation order                                 | $2.997$ ($\mathcal{O}(\|d\|_2^3)$) | PASS   |
| Sec. 4(e)           | Exact Lagrange step $d^*$ on KL ellipse ($c = 10^{-3}$)                | $\lvert D_{KL} - c \rvert / c$                             | $2.642 \times 10^{-2}$             | PASS   |
| Sec. 4              | Reparameterization invariance across 3–4 coords                        | Max $(\mu,\sigma)$ trajectory gap                          | NG $0.0134$ vs. GD $0.9930$        | PASS   |
| Sec. 4(f)           | Canonical GLMs vs. non-GLM Gaussian $(\mu, \sigma)$                    | $\max \|\mathcal{I}(\theta) + H(\theta)\|_F$               | GLM $0.000$, non-GLM $0.2536$      | PASS   |
| Appendix B          | Gaussian maximum entropy vs. 4 matched densities                       | $\max \lvert (h(q) - h(p)) - D_{KL}(p \parallel q) \rvert$ | $8.467 \times 10^{-10}$            | PASS   |
| Sec. 5              | AdaGrad, RMSProp, Adam, AdamW convergence                              | Max relative loss gap to MLE                               | $3.403 \times 10^{-5}$             | PASS   |

The validation outcomes confirm every theoretical prediction to machine or quadrature precision: canonical GLMs satisfy $\mathcal{I}(\theta) = -H(\theta)$ with exact cosine similarity $1.000000000000$ between Newton and natural gradient directions, whereas the non-GLM Gaussian $(\mu, \sigma)$ parameterization exhibits a curvature gap $\|\mathcal{I} + H\|_F = 0.2536$ away from the MLE; the second-order Taylor remainder of $D_{KL}$ scales with empirical order $2.997$; and natural gradient reduces cross-parameterization trajectory discrepancy by roughly $74\times$ relative to Euclidean gradient descent.

## Appendix A: Closed-form normal equation in linear regression {#sec-appendix-a}

Consider linear regression on a dataset $\{(x^{(i)}, y^{(i)})\}_{i=1}^m$ where each feature vector $x^{(i)} \in \mathbb{R}^n$ includes the intercept $x_0^{(i)} = 1$ and $y^{(i)} \in \mathbb{R}$. Writing $X \in \mathbb{R}^{m \times n}$ for the design matrix and $y \in \mathbb{R}^m$ for the target vector, the sum-of-squared-errors loss is

$$
J(\theta) = \frac{1}{2} \sum_{i=1}^m \left(\theta^T x^{(i)} - y^{(i)}\right)^2 = \frac{1}{2} \|X\theta - y\|_2^2 = \frac{1}{2} (X\theta - y)^T (X\theta - y).
$$

Expanding the quadratic form and noting that the scalar $\theta^T X^T y$ equals its transpose $(\theta^T X^T y)^T = y^T X\theta$, we obtain

$$
\begin{aligned}
J(\theta) &= \frac{1}{2} (\theta^T X^T - y^T)(X\theta - y) \\
&= \frac{1}{2} (\theta^T X^T X\theta - \theta^T X^T y - y^T X\theta + y^T y) \\
&= \frac{1}{2} (\theta^T X^T X\theta - 2 (X^T y)^T \theta + y^T y).
\end{aligned}
$$

Applying the vector calculus identities $\nabla_\theta (a^T \theta) = a$ and $\nabla_\theta (\theta^T A \theta) = 2A\theta$ for the symmetric matrix $A = X^T X$ yields

$$
\nabla_\theta J(\theta) = \frac{1}{2} (2 X^T X\theta - 2 X^T y) = X^T X\theta - X^T y.
$$

Setting $\nabla_\theta J(\theta) = 0$ produces the **normal equation**

$$
X^T X\theta = X^T y.
$$

Whenever $X^T X$ is invertible, the unique closed-form solution is

$$
\theta^* = (X^T X)^{-1} X^T y.
$$

Because the Hessian $\nabla_\theta^2 J(\theta) = X^T X \succeq 0$ is positive semidefinite everywhere, $J(\theta)$ is convex, guaranteeing that every solution of $\nabla_\theta J(\theta) = 0$ is a global minimizer.

## Appendix B: Maximum entropy property of the Gaussian distribution {#sec-appendix-b}

We prove that among all continuous probability distributions on $\mathbb{R}$ with fixed mean $\mu$ and variance $\sigma^2 > 0$, the Gaussian distribution $\mathcal{N}(\mu, \sigma^2)$ uniquely maximizes differential entropy.

Let $p(x)$ be any continuous probability density function on $\mathbb{R}$ satisfying

$$
\int_{-\infty}^{+\infty} p(x) \, dx = 1, \qquad \int_{-\infty}^{+\infty} x p(x) \, dx = \mu, \qquad \int_{-\infty}^{+\infty} (x - \mu)^2 p(x) \, dx = \sigma^2.
$$

Its differential entropy is

$$
h(p) = -\int_{-\infty}^{+\infty} p(x) \ln p(x) \, dx,
$$

with the convention $0 \cdot \ln 0 = 0$. Let $q(x)$ denote the Gaussian density $\mathcal{N}(\mu, \sigma^2)$:

$$
q(x) = \frac{1}{\sigma \sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right).
$$

**Remark 1 (Continuous KL non-negativity).** $D_{KL}(p \| q) \ge 0$, with equality if and only if $p(x) = q(x)$ almost everywhere on $\mathbb{R}$.

**Proof.** Let $S = \{x \in \mathbb{R} \mid p(x) > 0\}$ denote the support of $p$. Since $q(x) > 0$ for all $x \in \mathbb{R}$, the ratio $t = \frac{q(x)}{p(x)}$ is strictly positive on $S$. Applying the elementary inequality $\ln t \le t - 1$ for all $t > 0$ (with equality if and only if $t = 1$), we obtain

$$
\begin{aligned}
D_{KL}(p \| q) &= \int_S p(x) \ln \frac{p(x)}{q(x)} \, dx = -\int_S p(x) \ln \frac{q(x)}{p(x)} \, dx \\
&\ge -\int_S p(x) \left(\frac{q(x)}{p(x)} - 1\right) dx \\
&= \int_S p(x) \, dx - \int_S q(x) \, dx.
\end{aligned}
$$

Since $\int_S p(x) \, dx = 1$ and $\int_S q(x) \, dx \le \int_{-\infty}^{+\infty} q(x) \, dx = 1$, it follows that $D_{KL}(p \| q) \ge 1 - 1 = 0$, with equality if and only if $p(x) = q(x)$ almost everywhere.

**Remark 2 (Gaussian entropy upper bound).** $h(p) \le h(q) = \frac{1}{2} \ln(2\pi e \sigma^2)$.

**Proof.** Expanding the KL divergence over $S$ gives

$$
D_{KL}(p \| q) = \int_S p(x) \ln p(x) \, dx - \int_S p(x) \ln q(x) \, dx = -h(p) - \int_S p(x) \ln q(x) \, dx.
$$

By [Remark 1](#sec-appendix-b), $D_{KL}(p \| q) \ge 0$, which implies $h(p) \le -\int_S p(x) \ln q(x) \, dx$. Substituting the Gaussian density $q(x)$ and applying the moment constraints yields

$$
\begin{aligned}
-\int_S p(x) \ln q(x) \, dx &= -\int_S p(x) \ln\left(\frac{1}{\sigma \sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)\right) dx \\
&= \int_S p(x) \ln(\sigma \sqrt{2\pi}) \, dx + \int_S p(x) \frac{(x - \mu)^2}{2\sigma^2} \, dx \\
&= \ln(\sigma \sqrt{2\pi}) \int_S p(x) \, dx + \frac{1}{2\sigma^2} \int_S (x - \mu)^2 p(x) \, dx \\
&= \ln(\sigma \sqrt{2\pi}) + \frac{\sigma^2}{2\sigma^2} \\
&= \ln(\sigma \sqrt{2\pi e}) = \frac{1}{2} \ln(2\pi e \sigma^2).
\end{aligned}
$$

Therefore $h(p) \le \frac{1}{2} \ln(2\pi e \sigma^2)$. Replacing $p(x)$ by $q(x)$ in the exact same calculation gives $h(q) = -\int_{-\infty}^{+\infty} q(x) \ln q(x) \, dx = \frac{1}{2} \ln(2\pi e \sigma^2)$, and in fact $h(q) - h(p) = D_{KL}(p \| q)$.

**Theorem 4 (Maximum Entropy of the Gaussian Distribution).** Among all continuous densities on $\mathbb{R}$ with mean $\mu$ and variance $\sigma^2$, the Gaussian density $q$ uniquely maximizes differential entropy, achieving $h(q) = \frac{1}{2} \ln(2\pi e \sigma^2)$.

**Proof.** Combine Remark 1 and Remark 2: $h(p) \le h(q)$ with equality if and only if $D_{KL}(p \| q) = 0$, which holds if and only if $p(x) = q(x)$ almost everywhere.

![Continuous densities matched to mean 0 and variance 1 compared against the Gaussian maximum differential entropy bound.](assets/gaussian-max-entropy.svg){#fig-gaussian-max-entropy}

## AI Contribution statement {#sec-ai-contribution}

While motivated by problem sets from Stanford University's CS229 (*Machine Learning*) course, all mathematical formulations, overall structure and outline, derivations, and proofs in Sections 1–5 and Appendices A–B are the author's original work, adapted faithfully from the Vietnamese monograph _Tản mạn về tối ưu hóa trong Machine Learning cơ bản_ by LeatuyrBertyk / Phan Gia Loc (`optimization_in_ml.pdf`).

AI assistance (Google Neon) contributed to English academic translation and Markdown formatting, Python implementation of the optimization and statistical modeling library (`src/natural_descent/`), automated numerical verification (`tests/` and `scripts/run_validation.py`), and programmatic generation of the vector SVG figures (`scripts/generate_figures.py`). Every implemented equation and empirical result is verified by the accompanying test and validation suite.
