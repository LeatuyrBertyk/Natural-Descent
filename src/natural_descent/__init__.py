"""Natural Descent: Optimization in Fundamental Machine Learning.

A faithful numerical implementation and validation suite accompanying
``optimization_in_ml.pdf`` by LeatuyrBertyk / Gia-Loc Phan.
"""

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
from natural_descent.types import OptimizationResult
from natural_descent.validation import ValidationCheck, run_all_validations

__all__ = [
    "AdaGrad",
    "Adam",
    "AdamW",
    "CategoricalSoftmaxModel",
    "GaussianLocationScaleModel",
    "GradientDescent",
    "LinearRegressionModel",
    "LogisticRegressionModel",
    "NaturalGradientDescent",
    "NewtonMethod",
    "OptimizationResult",
    "PoissonRegressionModel",
    "QuadraticObjective",
    "RMSProp",
    "RosenbrockObjective",
    "Smooth1DConvexObjective",
    "ValidationCheck",
    "continuous_differential_entropy",
    "continuous_kl_divergence",
    "discrete_cross_entropy",
    "discrete_entropy",
    "discrete_kl_divergence",
    "empirical_distribution",
    "gaussian_differential_entropy",
    "gaussian_kl_divergence",
    "natural_gradient_step",
    "run_all_validations",
]

__version__ = "1.0.0"
