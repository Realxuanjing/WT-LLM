#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python}"
GROUP="${GROUP:-all}"
DRY_RUN="${DRY_RUN:-0}"

cmd=("$PYTHON" scripts/plot_results.py --group "$GROUP")
if [[ "$DRY_RUN" == "1" ]]; then
  cmd+=(--dry-run)
fi

printf '%q ' "${cmd[@]}"
echo
"${cmd[@]}"

echo
echo "Figure generation finished. Outputs are under figures/reproduced/."
