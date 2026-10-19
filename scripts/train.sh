#!/usr/bin/env bash
# Single process by default; set NUM_GPUS for multi-GPU torchrun.
# Environment variables below supply defaults; command-line arguments override them.

set -euo pipefail

# Project root directory (directory containing snap package)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
        PYTHON="${PROJECT_ROOT}/.venv/bin/python"
    else
        PYTHON="python3"
    fi
fi
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
NUM_GPUS="${NUM_GPUS:-1}"

# Configurable defaults
RUN_DIR="${RUN_DIR:-${PROJECT_ROOT}/runs/default}"
DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/data/dl3dv}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_EPOCHS="${MAX_EPOCHS:-15}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
MAX_K="${MAX_K:-4}"
LR="${LR:-1e-4}"
FEATURIZER="${FEATURIZER:-dino}"
ROPE_MODE="${ROPE_MODE:-rope2d}"
DECODER_TYPE="${DECODER_TYPE:-prope}"
SYNTHETIC="${SYNTHETIC:-0}"

# Build extra arguments
EXTRA_ARGS=()
if [[ "${SYNTHETIC}" == "1" ]]; then
    EXTRA_ARGS+=( "--synthetic" )
fi

# Use torchrun from the selected Python environment and the public training module.
exec "${PYTHON}" -m torch.distributed.run \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${NUM_GPUS}" \
    --module snap.train \
    --run_dir "${RUN_DIR}" \
    --dl3dv_dir "${DATA_DIR}" \
    --devices "${NUM_GPUS}" \
    --batch_size "${BATCH_SIZE}" \
    --max_epochs "${MAX_EPOCHS}" \
    --image_size "${IMAGE_SIZE}" \
    --max_k "${MAX_K}" \
    --lr "${LR}" \
    --featurizer "${FEATURIZER}" \
    --encoder_rope_mode "${ROPE_MODE}" \
    --decoder_type "${DECODER_TYPE}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
