"""Theorem-level verification tests corresponding to every section of optimization_in_ml.pdf."""

from __future__ import annotations

import pytest

from natural_descent.validation import ValidationCheck, run_all_validations


@pytest.mark.parametrize(
    "check",
    run_all_validations(seed=42),
    ids=lambda c: c.name,
)
def test_paper_theorem_validation(check: ValidationCheck) -> None:
    """Every mathematical theorem and empirical validation from the paper must pass."""
    assert check.passed, (
        f"Validation failed for {check.name} ({check.paper_section}): "
        f"{check.metric_name}={check.measured_value} (expected {check.threshold}). "
        f"Details: {check.details}"
    )
