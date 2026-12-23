#!/usr/bin/env python3
"""Build a publication-quality PDF from docs/report.md using Pandoc and XeLaTeX.

Generates lossless vector PDF copies of all figures in a temporary directory so
XeLaTeX embeds native vector graphics while keeping docs/assets/ cleanly SVG-only.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from generate_figures import generate_all_figures

LATEX_HEADER = r"""
\usepackage{amsmath,amssymb,mathtools}
\usepackage{booktabs}
\usepackage{float}
\usepackage{caption}
\usepackage{etoolbox}
\usepackage{microtype}
\usepackage{xcolor}
\definecolor{LinkNavy}{HTML}{1B365D}
\captionsetup{font=small,labelfont=bf,skip=6pt}
\floatplacement{figure}{htbp}
\renewcommand{\arraystretch}{1.25}
\AtBeginEnvironment{longtable}{\footnotesize}
\setlength{\parskip}{0.45em}
\setlength{\parindent}{0pt}
"""


def _prepare_markdown(source_md: str) -> tuple[str, str, str]:
    """Extract H1 title and Author line, rewrite .svg figure links to .pdf."""
    lines = source_md.splitlines()
    title = "Optimization in Fundamental Machine Learning"
    author = "Phan Gia Loc"

    body_start = 0
    for idx, line in enumerate(lines):
        if line.startswith("# "):
            title = re.sub(r"\s*\{#[^}]+\}\s*$", "", line[2:]).strip()
            body_start = idx + 1
            break

    while body_start < len(lines) and not lines[body_start].strip():
        body_start += 1

    if body_start < len(lines) and lines[body_start].startswith("Author:"):
        raw_author = lines[body_start].removeprefix("Author:").strip()
        author = raw_author.replace("`", "")
        body_start += 1

    body = "\n".join(lines[body_start:]).lstrip()
    body = re.sub(r"\(assets/([^)]+)\.svg\)", r"(assets/\1.pdf)", body)
    return title, author, body


def build_pdf(report_md: Path, output_pdf: Path) -> Path:
    """Compile ``report_md`` to ``output_pdf`` with native vector figures."""
    source_text = report_md.read_text(encoding="utf-8")
    title, author, body = _prepare_markdown(source_text)

    with tempfile.TemporaryDirectory(prefix="natural-descent-pdf-") as tmp:
        tmp_dir = Path(tmp)
        assets_dir = tmp_dir / "assets"
        generate_all_figures(assets_dir, fmt="pdf")

        staged_md = tmp_dir / "report_staged.md"
        staged_md.write_text(body + "\n", encoding="utf-8")

        header_tex = tmp_dir / "header.tex"
        header_tex.write_text(LATEX_HEADER.strip() + "\n", encoding="utf-8")

        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "pandoc",
            str(staged_md),
            "-o",
            str(output_pdf.resolve()),
            "--from=markdown+tex_math_dollars+implicit_figures+pipe_tables+fenced_code_blocks+backtick_code_blocks",
            "--pdf-engine=xelatex",
            "--shift-heading-level-by=-1",
            "--include-in-header",
            str(header_tex),
            "--resource-path",
            str(tmp_dir),
            "-M",
            f"title={title}",
            "-M",
            f"author={author}",
            "-V",
            "documentclass=article",
            "-V",
            "fontsize=11pt",
            "-V",
            "geometry:margin=0.95in",
            "-V",
            "mainfont=Linux Libertine O",
            "-V",
            "monofont=DejaVu Sans Mono",
            "-V",
            "colorlinks=true",
            "-V",
            "linkcolor=LinkNavy",
            "-V",
            "urlcolor=LinkNavy",
            "-V",
            "citecolor=LinkNavy",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            print("Pandoc/XeLaTeX stdout:\n", result.stdout, file=sys.stderr)
            print("Pandoc/XeLaTeX stderr:\n", result.stderr, file=sys.stderr)
            raise RuntimeError(f"PDF build failed with exit code {result.returncode}.")
        if result.stderr.strip():
            print("Pandoc warnings:\n", result.stderr.strip())

    return output_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Build docs/report.pdf from docs/report.md.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("docs/report.md"),
        help="Input Markdown report path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/report.pdf"),
        help="Output PDF path.",
    )
    args = parser.parse_args()
    out = build_pdf(args.input, args.output)
    print(f"Built {out} ({out.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
