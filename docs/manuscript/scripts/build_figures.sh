#!/usr/bin/env bash
# Rebuilds every figure of the paper (PDF + PNG). Run from docs/manuscript:
#   bash scripts/build_figures.sh
# Requires: pdflatex (TikZ), pdftoppm (poppler), python with matplotlib.
set -euo pipefail
cd "$(dirname "$0")/.."

# Figure 1: overview illustration (TikZ source: figs/overview/overview.tex)
( cd figs/overview \
  && pdflatex -interaction=nonstopmode -halt-on-error overview.tex > /dev/null \
  && pdftoppm -png -r 300 -singlefile overview.pdf overview \
  && rm -f overview.aux overview.log )

# Figure 2: highlight results (figs/results/highlights.{pdf,png})
python scripts/make_results_figure.py

echo "Figures written to figs/overview and figs/results."
