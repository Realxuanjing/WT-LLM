#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_experiments():
    return json.loads(Path('experiments/experiments.json').read_text(encoding='utf-8'))['experiments']


def wanted(exp, args):
    if args.suite != 'all' and exp.get('suite') != args.suite:
        return False
    if args.name and exp.get('name') != args.name:
        return False
    if args.scenario and exp.get('scenario') != args.scenario:
        return False
    return True


def build_command(exp, device):
    output_dir = exp.get('output_dir') or f"results/recomputed/{exp.get('suite', 'misc')}"
    return [
        sys.executable, 'model_evaluation.py',
        '--model_path', exp['checkpoint'],
        '--model_class', exp['model_class'],
        '--data_file_path', exp['data_file'],
        '--seq_len', str(exp['seq_len']),
        '--pred_len', str(exp['pred_len']),
        '--test_velocities', exp['test_velocities'],
        '--test_snrs', exp['test_snrs'],
        '--batch_size', str(exp.get('batch_size', 512)),
        '--output_dir', output_dir,
        '--device', device,
    ]


def main():
    parser = argparse.ArgumentParser(description='Run evaluations from experiments/experiments.json.')
    parser.add_argument('--suite', default='main', help='main, baseline, ablation, test, or all')
    parser.add_argument('--scenario', default='', help='Optional scenario filter, e.g. uma or umi')
    parser.add_argument('--name', default='', help='Optional exact experiment name')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without running them')
    parser.add_argument('--limit', type=int, default=0, help='Optional max number of experiments')
    parser.add_argument('--include-unresolved', action='store_true', help='Also print/run experiments whose source model class is unresolved')
    args = parser.parse_args()

    selected = [exp for exp in load_experiments() if wanted(exp, args)]
    unresolved = [exp for exp in selected if exp.get('runnable') is False]
    if unresolved and not args.include_unresolved:
        for exp in unresolved:
            print(f"Skipping unresolved model class for {exp['name']}: {exp.get('model_class')}")
        selected = [exp for exp in selected if exp.get('runnable') is not False]
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        print('No experiments matched the filters.')
        return

    for exp in selected:
        cmd = build_command(exp, args.device)
        print('\n#', exp['name'])
        print(' '.join(cmd))
        if args.dry_run:
            continue
        missing = [p for p in (exp['checkpoint'], exp['data_file']) if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required files for {exp['name']}: {missing}")
        subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
