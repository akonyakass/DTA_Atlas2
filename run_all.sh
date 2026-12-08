#!/usr/bin/env bash
# Run the whole Hypothesis 1 pipeline, in order.
#
#   ./run_all.sh            reuse what is already computed (a few minutes)
#   ./run_all.sh --fresh    recompute the embeddings and the MMseqs2 searches too
#
# Everything is cached, so a second run only redoes the analysis and the figures.
set -euo pipefail
cd "$(dirname "$0")"

PY="./.venv-arm/bin/python"
export PATH="$PWD/tools/mmseqs2/mmseqs/bin:$PATH"

if [ ! -x "$PY" ]; then
  echo "Missing $PY — create it with:"
  echo "  /usr/bin/python3 -m venv .venv-arm && ./.venv-arm/bin/pip install -r requirements.txt"
  exit 1
fi

FRESH=""
if [ "${1:-}" = "--fresh" ]; then
  FRESH="--recompute"
  rm -rf hypothesis1_out/mmseqs hypothesis1_out/mmseqs_cluster hypothesis1_out/mmseqs_homolog
fi

echo "=== $( "$PY" -c 'import platform,torch;print("python",platform.python_version(),platform.machine(),"· torch",torch.__version__)' )"
command -v mmseqs >/dev/null && echo "=== mmseqs: $(command -v mmseqs)" || echo "=== mmseqs NOT found (sequence baseline will be skipped)"

echo
echo "### 1/8  labels from UniProt            (skips the 9 GB scan if already mapped)"
$PY build_labels.py

echo
echo "### 2/8  protein embeddings + the map"
$PY hypothesis1_protein_map.py --device cpu --labels labels/protein_labels.csv \
    --drop-unassigned $FRESH

echo
echo "### 3/8  classifier battery"
$PY classification_tests.py --min-class 20

echo
echo "### 4/8  molecular side"
$PY molecular_map.py --device cpu $FRESH

echo
echo "### 5/8  clustering: does clustering the embedding give protein families?"
$PY clustering_test.py

echo
echo "### 6/8  dataset overview (targets, ligands, scaffolds, affinities)"
$PY dataset_overview.py

echo
echo "### 7/8  report figures (light + dark, PNG + PDF)"
$PY figures.py

echo
echo "### 8/8  slide figures (no titles, no captions)"
$PY slide_figures.py

echo
echo "done. results: clustering_out/  dataset_out/  hypothesis1_out/  molecular_out/  labels/  figures/"
