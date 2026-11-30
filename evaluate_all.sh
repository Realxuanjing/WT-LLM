#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python}"
SUITE="${SUITE:-all}"
SCENARIO="${SCENARIO:-}"
GPUS="${GPUS:-0,1,2,3}"
WORKERS="${WORKERS:-8}"
STAGGER_SECONDS="${STAGGER_SECONDS:-4}"
DRY_RUN="${DRY_RUN:-0}"

export SUITE SCENARIO GPUS WORKERS STAGGER_SECONDS DRY_RUN

"$PYTHON" - <<'PY'
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

suite = os.environ["SUITE"]
scenario = os.environ["SCENARIO"]
gpus = [item.strip() for item in os.environ["GPUS"].split(",") if item.strip()]
workers = int(os.environ["WORKERS"])
stagger_seconds = float(os.environ["STAGGER_SECONDS"])
dry_run = os.environ["DRY_RUN"] == "1"

experiments = json.loads(Path("experiments/experiments.json").read_text(encoding="utf-8"))["experiments"]

selected = []
for exp in experiments:
    if suite != "all" and exp.get("suite") != suite:
        continue
    if scenario and exp.get("scenario") != scenario:
        continue
    if exp.get("runnable") is False:
        print(f"Skipping unresolved model class for {exp['name']}: {exp.get('model_class')}")
        continue
    selected.append(exp)

if not selected:
    print("No runnable experiments matched the filters.")
    raise SystemExit(0)

def build_command(exp, device):
    output_dir = exp.get("output_dir") or f"results/recomputed/{exp.get('suite', 'misc')}"
    return [
        sys.executable,
        "model_evaluation.py",
        "--model_path",
        exp["checkpoint"],
        "--model_class",
        exp["model_class"],
        "--data_file_path",
        exp["data_file"],
        "--seq_len",
        str(exp["seq_len"]),
        "--pred_len",
        str(exp["pred_len"]),
        "--test_velocities",
        exp["test_velocities"],
        "--test_snrs",
        exp["test_snrs"],
        "--batch_size",
        str(exp.get("batch_size", 512)),
        "--output_dir",
        output_dir,
        "--device",
        device,
    ]

print(f"Selected {len(selected)} experiments. workers={workers}, gpus={','.join(gpus) or 'cpu'}")

if dry_run:
    for index, exp in enumerate(selected):
        device = f"cuda:{gpus[index % len(gpus)]}" if gpus else "cpu"
        print()
        print(f"# {index + 1}/{len(selected)} {exp['name']} on {device}")
        print(" ".join(build_command(exp, device)))
    raise SystemExit(0)

Path("results/recomputed/logs").mkdir(parents=True, exist_ok=True)

def run_one(index, exp):
    device = f"cuda:{gpus[index % len(gpus)]}" if gpus else "cpu"
    cmd = build_command(exp, device)
    log_path = Path("results/recomputed/logs") / f"{index:02d}_{exp['name']}.log"

    print()
    print(f"# {index + 1}/{len(selected)} {exp['name']} on {device}")
    print(" ".join(cmd))

    if dry_run:
        return exp["name"], 0

    missing = [path for path in (exp["checkpoint"], exp["data_file"]) if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files for {exp['name']}: {missing}")

    time.sleep(index * stagger_seconds)
    with log_path.open("w", encoding="utf-8") as log_file:
        result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
    return exp["name"], result.returncode

failures = []
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
    futures = [executor.submit(run_one, index, exp) for index, exp in enumerate(selected)]
    for future in concurrent.futures.as_completed(futures):
        name, returncode = future.result()
        if returncode != 0:
            failures.append((name, returncode))
        print(f"Finished {name}: exit={returncode}")

if failures:
    print("\nFailed experiments:")
    for name, returncode in failures:
        print(f"  {name}: exit={returncode}")
    raise SystemExit(1)

print("\nEvaluation finished. Recomputed outputs are under results/recomputed/.")
PY
