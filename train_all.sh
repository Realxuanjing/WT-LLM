#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda:0}"
GPU_ID="${DEVICE#cuda:}"
if [[ "$GPU_ID" == "$DEVICE" ]]; then
  GPU_ID=0
fi

RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
SAVE_ROOT="${SAVE_ROOT:-checkpoints/trained/${RUN_TAG}}"
LOG_ROOT="${LOG_ROOT:-results/training_logs/${RUN_TAG}}"
TRAIN_FILE="${TRAIN_FILE:-channel_data/2.4GHz/UMa_NLOS/2.4GHz_UMa_Train.mat}"

SEQ_LEN="${SEQ_LEN:-24}"
PRED_LEN="${PRED_LEN:-6}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
EPOCHS="${EPOCHS:-500}"
LR="${LR:-1e-4}"
EARLY_STOP="${EARLY_STOP:-10}"
MIN_DELTA="${MIN_DELTA:-0.001}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$SAVE_ROOT" "$LOG_ROOT"

run_model() {
  local name="$1"
  local model_class="$2"
  local model_params="${3:-}"
  local save_dir="${SAVE_ROOT}/${name}"
  local log_file="${LOG_ROOT}/${name}.log"

  local cmd=(
    "$PYTHON" model_training.py
    --model_class "$model_class"
    --seq_len "$SEQ_LEN"
    --pred_len "$PRED_LEN"
    --batch_size "$BATCH_SIZE"
    --num_epochs "$EPOCHS"
    --lr "$LR"
    --train_file "$TRAIN_FILE"
    --save_dir "$save_dir"
    --device "$DEVICE"
    --early_stop "$EARLY_STOP"
    --min_delta "$MIN_DELTA"
    --seed "$SEED"
    --num_workers "$NUM_WORKERS"
  )

  if [[ -n "$model_params" ]]; then
    cmd+=(--model_params "$model_params")
  fi

  echo
  echo "# Training ${name}"
  printf '%q ' "${cmd[@]}"
  echo

  if [[ "$DRY_RUN" == "1" ]]; then
    return
  fi

  mkdir -p "$save_dir"
  "${cmd[@]}" 2>&1 | tee "$log_file"
}

run_model "WTLLM_original" "proposed_models.wt_llm.WTLLM_original"
run_model "WTLLM_no_gpt" "proposed_models.abla_model.no_gpt.WTLLM_no_gpt"
run_model "WTLLM_no_mixer" "proposed_models.abla_model.no_spectral_mixer.WTLLM_no_mixer"
run_model "WTLLM_no_stem" "proposed_models.abla_model.no_stem.WTLLM_no_stem"
run_model "wt_noPreTrainedGPT" "proposed_models.abla_model.no_preTrainedGPT.wt_noPreTrainedGPT"
run_model "SPAGPT2" "compared_models.sca_llm.spa_gpt2.SPAGPT2"
run_model "GPT4CP" "compared_models.LLM4CP.models.GPT4CP.GPT4CP" "prev_len=${SEQ_LEN},gpu_id=${GPU_ID}"
run_model "GRU" "compared_models.gru.GRU"
run_model "LSTM" "compared_models.lstm.LSTM"
run_model "RNN" "compared_models.rnn.RNN"
run_model "Informer" "compared_models.informer.Informer"

echo
echo "Training finished. Checkpoints: ${SAVE_ROOT}"
echo "Training logs: ${LOG_ROOT}"
