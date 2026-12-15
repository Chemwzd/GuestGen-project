#!/usr/bin/env bash
# Reviewer-friendly step-by-step smoke & unit reproduction script for GuestGen.
# Requires large checkpoints from $ZENODO_DATA_DIR (run scripts/fetch_zenodo_assets.sh first).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

if [ -f ".env" ]; then
  set -a; source ".env"; set +a
fi

ED_PY="${EDVAE_PYTHON:-python3}"

echo "=== Step 1/8: Repository unit & contract tests (pytest) ==="
"${ED_PY}" -m pytest tests/

echo "=== Step 2/8: Check external binaries & Zenodo assets ==="
if [ -n "${ZENODO_DATA_DIR:-}" ] && [ ! -e "models/checkpoints/guestgen_step_5000.pt" ]; then
  bash scripts/fetch_zenodo_assets.sh symlink
fi
bash scripts/00_check_environment.sh

echo "=== Step 3/8: Training data preprocessing smoke (augment + 1-pair xTB/Multiwfn ED + LMDB) ==="
bash scripts/01_prepare_training_data.sh all

echo "=== Step 4/8: ED-VAE 5-step smoke training ==="
TRAIN_LMDB="${PROJECT_ROOT}/examples/training_lmdb_subset"
if [ ! -e "${TRAIN_LMDB}/data.mdb" ]; then
  TRAIN_LMDB="${PROJECT_ROOT}/runs/examples/preprocessing/03_lmdb_48"
fi
bash scripts/02_train_edvae.sh --smoke --data-dir "${TRAIN_LMDB}"

echo "=== Step 5/8: Host electron density preparation smoke (bezcoa) ==="
bash scripts/03_prepare_host_ed.sh bezcoa

echo "=== Step 6/8: Deterministic guest electron density inference (bezcoa, seed=42) ==="
INFERENCE_SEED=42 INFERENCE_DETERMINISTIC=1 bash scripts/04_infer_guest_ed.sh bezcoa

echo "=== Step 7/8: Fragment growth without & with GFN2-xTB binding energy (bezcoa) ==="
bash scripts/05_grow_without_binding.sh bezcoa --execute
bash scripts/06_grow_with_binding.sh bezcoa --execute

echo "=== Step 8/8: Molecular property & diversity summary ==="
bash scripts/07_analyze_growth.sh runs/examples/fragment_growth/without_binding/bezcoa
bash scripts/07_analyze_growth.sh runs/examples/fragment_growth/with_binding/bezcoa

echo
echo "GUESTGEN STEP-BY-STEP REPRODUCTION SUCCEEDED."
