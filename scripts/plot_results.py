#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path

VELOCITIES = [0, 10, 25, 50, 60]
SNRS = [0, 5, 10, 15]


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def group_from_manifest(suite):
    experiments = load_json('experiments/experiments.json')['experiments']
    entries = [
        {'label': exp.get('label') or exp['name'], 'result': exp['source_result']}
        for exp in experiments
        if suite == 'all' or exp.get('suite') == suite
    ]
    return {'description': f'Auto group for suite={suite}', 'output_dir': f'figures/reproduced/{suite}', 'entries': entries}


def run_plot(labels, results, output_dir, plot_type, dry_run, extra):
    if not dry_run:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, 'result_visualization.py',
        '--labels', *labels,
        '--results', *results,
        '--metric', 'nmse',
        '--output_dir', output_dir,
        '--plot_type', plot_type,
        *extra,
    ]
    print(' '.join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def plot_group(group, dry_run):
    entries = group['entries']
    labels = [e['label'] for e in entries]
    results = [e['result'] for e in entries]
    missing = [p for p in results if not Path(p).exists()]
    if missing:
        raise FileNotFoundError('Missing result JSON files: ' + ', '.join(missing))
    base = group.get('output_dir', 'figures/reproduced')
    for snr in SNRS:
        run_plot(labels, results, f'{base}/nmse_vs_velocity/snr{snr}', 'velocity', dry_run, ['--snr', str(snr)])
    for velocity in VELOCITIES:
        run_plot(labels, results, f'{base}/nmse_vs_snr/v{velocity}', 'snr', dry_run, ['--velocity', str(velocity)])
    for velocity in VELOCITIES:
        for snr in SNRS:
            run_plot(labels, results, f'{base}/nmse_vs_dataframe/v{velocity}_snr{snr}', 'step', dry_run, ['--velocity', str(velocity), '--snr', str(snr)])


def main():
    parser = argparse.ArgumentParser(description='Reproduce figures from saved JSON results.')
    parser.add_argument('--group', default='', help='Named group from experiments/plot_groups.json. Use all for all groups.')
    parser.add_argument('--suite', default='', help='Auto-plot all manifest entries in a suite when --group is not set')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    groups = load_json('experiments/plot_groups.json')['groups']
    if args.group == 'all':
        selected = groups.items()
    elif args.group:
        selected = [(args.group, groups[args.group])]
    else:
        suite = args.suite or 'main'
        selected = [(f'auto_{suite}', group_from_manifest(suite))]

    for name, group in selected:
        print(f'\n# Plot group: {name}')
        plot_group(group, args.dry_run)


if __name__ == '__main__':
    main()
