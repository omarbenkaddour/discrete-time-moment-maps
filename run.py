"""Run an experiment from the repository root; pass remaining options to it."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    'common': 'exp07_nvar.py',
    'episodes': 'exp04_episodes.py',
    'fixed-target': 'exp06_fixed_target.py',
    'coordinates': 'exp03_representation.py',
    'hierarchy': 'exp01_hierarchy_closure.py',
    'witnesses': 'exp02_witnesses.py',
    'factorial': 'exp05_factorial.py',
    'audit': 'audit.py',
    'simulate': 'generate_synthetic_data.py',
    'figures': 'make_figures.py',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['check', *STAGES])
    args = parser.parse_args(sys.argv[1:2])
    rest = sys.argv[2:]
    if args.stage not in {'check', 'common', 'audit', 'simulate', 'figures'} and rest:
        parser.error(f'{args.stage} uses the fixed paper configuration and takes no options')
    if args.stage == 'check':
        command = [sys.executable, '-m', 'unittest', 'discover', '-s', str(ROOT/'tests'), '-v', *rest]
    else:
        command = [sys.executable, str(ROOT/'experiments'/STAGES[args.stage]), *rest]
    return subprocess.call(command, cwd=ROOT)


if __name__ == '__main__':
    raise SystemExit(main())
