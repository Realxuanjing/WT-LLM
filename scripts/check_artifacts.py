#!/usr/bin/env python3
import argparse
import importlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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


def main():
    parser = argparse.ArgumentParser(description='Check data, checkpoint, and result files for reproducibility.')
    parser.add_argument('--suite', default='all', help='main, baseline, ablation, test, or all')
    parser.add_argument('--scenario', default='', help='Optional scenario filter, e.g. uma or umi')
    parser.add_argument('--name', default='', help='Optional exact experiment name')
    parser.add_argument('--check-imports', action='store_true', help='Also try importing model classes')
    args = parser.parse_args()

    missing = []
    checked = 0
    for exp in load_experiments():
        if not wanted(exp, args):
            continue
        checked += 1
        if exp.get('runnable') is False:
            missing.append((exp['name'], 'model_class', exp.get('unresolved_reason', exp.get('model_class', 'unresolved'))))
            continue
        for key in ('data_file', 'checkpoint', 'source_result'):
            value = exp.get(key)
            if value and not Path(value).exists():
                missing.append((exp['name'], key, value))
        if args.check_imports and exp.get('model_class'):
            try:
                module, cls = exp['model_class'].rsplit('.', 1)
                getattr(importlib.import_module(module), cls)
            except Exception as exc:
                missing.append((exp['name'], 'model_class', f"{exp['model_class']} ({exc})"))

    print(f'Checked experiments: {checked}')
    if missing:
        print('Missing or invalid artifacts:')
        for name, key, value in missing:
            print(f'  - {name}: {key} -> {value}')
        raise SystemExit(1)
    print('All checked artifacts are present.')


if __name__ == '__main__':
    main()
