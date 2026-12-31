#!/usr/bin/env bash
# Train a variable-goal multi-task ACT policy on a local LeRobot v3 dataset.
# Keeps PyTorch/LeRobot completely isolated from the ROS 2 Python environment.
#
# Usage:
#   ./training/train_act.sh <lerobot_dataset_dir> <output_dir> [steps] [batch_size]
set -euo pipefail

DATASET_DIR="${1:?Usage: $0 <lerobot_dataset_dir> <output_dir> [steps] [batch_size]}"
OUT_DIR="${2:?Usage: $0 <lerobot_dataset_dir> <output_dir> [steps] [batch_size]}"
STEPS="${3:-10000}"
BATCH_SIZE="${4:-16}"
CHUNK_SIZE="${CHUNK_SIZE:-20}"
N_ACTION_STEPS="${N_ACTION_STEPS:-20}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
LOG_FREQ="${LOG_FREQ:-200}"
LEROBOT_TRAIN_BIN="${LEROBOT_TRAIN_BIN:-$HOME/venvs/vla_lab/bin/lerobot-train}"

DATASET_NAME="$(basename "${DATASET_DIR}")"
REPO_ID="${REPO_ID:-cobot2/${DATASET_NAME}}"

if [ ! -x "${LEROBOT_TRAIN_BIN}" ]; then
  echo "[ERROR] lerobot-train not found at ${LEROBOT_TRAIN_BIN}" >&2
  exit 1
fi
if [ -e "${OUT_DIR}" ]; then
  echo "[ERROR] Output directory already exists: ${OUT_DIR} (remove or pick a new name)" >&2
  exit 1
fi

mkdir -p "$(dirname "${OUT_DIR}")"
echo "[TRAIN] dataset=${DATASET_DIR} repo_id=${REPO_ID} out=${OUT_DIR} steps=${STEPS} bs=${BATCH_SIZE} chunk=${CHUNK_SIZE}"

EXTRA_ARGS=()
if [ -n "${TEMPORAL_ENSEMBLE_COEFF:-}" ]; then
  EXTRA_ARGS+=(--policy.temporal_ensemble_coeff="${TEMPORAL_ENSEMBLE_COEFF}")
fi
# LeRobot 0.6.x ACT omits ENV from default normalization_mapping; small SI vectors
# (e.g. target_vec7) vanish in bf16 unless normalized alongside STATE/VISUAL/ACTION.
NORMALIZATION_MAPPING="${NORMALIZATION_MAPPING:-{\"VISUAL\":\"MEAN_STD\",\"STATE\":\"MEAN_STD\",\"ENV\":\"MEAN_STD\",\"ACTION\":\"MEAN_STD\"}}"
EXTRA_ARGS+=(--policy.normalization_mapping="${NORMALIZATION_MAPPING}")

exec "${LEROBOT_TRAIN_BIN}" \
  --dataset.repo_id="${REPO_ID}" \
  --dataset.root="${DATASET_DIR}" \
  --policy.type=act \
  --policy.chunk_size="${CHUNK_SIZE}" \
  --policy.n_action_steps="${N_ACTION_STEPS}" \
  --policy.push_to_hub=false \
  --steps="${STEPS}" \
  --batch_size="${BATCH_SIZE}" \
  --num_workers="${NUM_WORKERS}" \
  --log_freq="${LOG_FREQ}" \
  --save_freq="${SAVE_FREQ}" \
  --save_checkpoint=true \
  --output_dir="${OUT_DIR}" \
  --accelerator.mixed_precision=bf16 \
  --wandb.enable=false \
  --seed="${SEED:-42}" \
  "${EXTRA_ARGS[@]}"
