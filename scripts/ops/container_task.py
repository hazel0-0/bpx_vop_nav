#!/usr/bin/env python3
"""Run project task controls from the pinned Isaac Sim Python runtime."""

import argparse
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'scripts' / 'utils'))
sys.path.insert(0, str(PROJECT / 'source'))

import tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('launch', 'status', 'stop', 'log', 'smoke'))
    parser.add_argument('kind', nargs='?')
    args, remaining = parser.parse_known_args()

    if args.action == 'launch':
        if args.kind not in tasks.KINDS:
            parser.error(f'kind must be one of {", ".join(tasks.KINDS)}')
        tasks.launch(args.kind, remaining)
    elif remaining:
        parser.error('unexpected arguments: ' + ' '.join(remaining))
    elif args.action == 'status':
        tasks.status()
    elif args.action == 'stop':
        if args.kind not in tasks.KINDS:
            parser.error(f'kind must be one of {", ".join(tasks.KINDS)}')
        if not tasks.stop_task_processes(args.kind, timeout=30.0):
            raise SystemExit(2)
    elif args.action == 'log':
        if args.kind not in tasks.KINDS:
            parser.error(f'kind must be one of {", ".join(tasks.KINDS)}')
        path = tasks.latest_log(args.kind)
        if path is None:
            parser.error(f'no {args.kind} log is available')
        subprocess.run(['tail', '-n', '50', '-F', str(path)], check=True)
    elif args.action == 'smoke':
        subprocess.run([sys.executable, str(PROJECT / 'scripts' / 'ops' / 'headless_smoke.py')], check=True)


if __name__ == '__main__':
    main()
