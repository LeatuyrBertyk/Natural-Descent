#!/usr/bin/env python3
"""Run the complete mathematical and empirical validation suite."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from natural_descent.validation import run_all_validations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify all theorems and numerical claims from optimization_in_ml.pdf."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write machine-readable JSON validation results.",
    )
    args = parser.parse_args()

    checks = run_all_validations(seed=args.seed)

    header = (
        f"{'Status':<8} | {'Section':<20} | {'Check':<42} | {'Metric':<34} | {'Value':<12}"
    )
    print(header)
    print("-" * len(header))
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        val_str = f"{check.measured_value:.3e}"
        print(
            f"{status:<8} | {check.paper_section:<20} | {check.name:<42} | "
            f"{check.metric_name:<34} | {val_str:<12}"
        )
        print(f"         -> {check.details}")

    passed_count = sum(1 for c in checks if c.passed)
    print("-" * len(header))
    print(f"Summary: {passed_count}/{len(checks)} validations passed.")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([asdict(c) for c in checks], indent=2),
            encoding="utf-8",
        )

    return 0 if passed_count == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
