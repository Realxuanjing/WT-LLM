#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_TRAIN="${RUN_TRAIN:-1}"

echo "# Checking required files"
"${PYTHON:-python}" scripts/check_artifacts.py --suite all

if [[ "$RUN_TRAIN" == "1" ]]; then
  echo
  echo "# Training all models"
  bash train_all.sh
else
  echo
  echo "# Skipping training because RUN_TRAIN=${RUN_TRAIN}"
fi

echo
echo "# Evaluating all runnable experiments"
bash evaluate_all.sh

echo
echo "# Plotting all configured figures"
bash plot_all.sh

echo
echo "Full pipeline finished."
