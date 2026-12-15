#!/usr/bin/env bash
# Link or copy large pretrained checkpoints and the smoke-test LMDB subset
# from a downloaded Zenodo archive ($ZENODO_DATA_DIR) into this repository.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -z "${ZENODO_DATA_DIR:-}" ]; then
  echo "error: set ZENODO_DATA_DIR=/path/to/zenodo_submission before running." >&2
  exit 2
fi

ZENODO_GG="${ZENODO_DATA_DIR}/02_GuestGeneration"
if [ ! -d "${ZENODO_GG}" ]; then
  echo "error: directory not found: ${ZENODO_GG}" >&2
  exit 2
fi

MODE="${1:-symlink}"  # symlink (default) or copy
transfer() {
  local src="$1" dst="$2"
  mkdir -p "$(dirname "${dst}")"
  if [ ! -e "${src}" ]; then
    echo "error: missing Zenodo asset: ${src}" >&2
    exit 1
  fi
  rm -f "${dst}"
  if [ "${MODE}" = "copy" ]; then
    cp -f "${src}" "${dst}"
  else
    ln -s "${src}" "${dst}"
  fi
  echo "[OK] ${dst} <- ${src}"
}

transfer "${ZENODO_GG}/Models/guestgen_ckpt.pt" "${PROJECT_ROOT}/models/checkpoints/guestgen_step_5000.pt"
transfer "${ZENODO_GG}/Models/GPPM.pth" "${PROJECT_ROOT}/src/fragment_growth/weights/GPPM.pth"
transfer "${ZENODO_GG}/Models/TAPM.pth" "${PROJECT_ROOT}/src/fragment_growth/weights/TAPM.pth"

mkdir -p "${PROJECT_ROOT}/examples/training_lmdb_subset"
transfer "${ZENODO_GG}/Training_LMDB_subset/data.mdb" "${PROJECT_ROOT}/examples/training_lmdb_subset/data.mdb"
if [ -f "${ZENODO_GG}/Training_LMDB_subset/lock.mdb" ]; then
  transfer "${ZENODO_GG}/Training_LMDB_subset/lock.mdb" "${PROJECT_ROOT}/examples/training_lmdb_subset/lock.mdb"
fi

echo
echo "All Zenodo model weights and training subset LMDB linked successfully."
