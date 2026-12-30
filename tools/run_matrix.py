"""Run the reproducible public CPU benchmark matrix without downloading data."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from benchmark_defaults import MATRIX_SIZES as SIZES

WIDER_SHA256 = 'f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a'
MODELS = (('cv', 'yunet.onnx', 'opencv'), ('fp32', 'yunet-dynamic.onnx', 'ort'),
          ('fp16', 'yunet-fp16.onnx', 'ort'), ('int8', 'oi-int8.onnx', 'ort'))


def check_wider(path):
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != WIDER_SHA256:
        raise ValueError(f'WIDER archive SHA-256 mismatch: {digest}; expected {WIDER_SHA256}')


def commands(runs, workers):
    for model, filename, backend in MODELS:
        for size in SIZES:
            for dataset in ('wider', 'oi'):
                name = f'{dataset}-{model}-{size}'
                command = [sys.executable, str(ROOT / 'tools/evaluate_public.py'), dataset,
                    '--model', str(ROOT / 'models' / filename), '--backend', backend,
                    '--size', str(size), '--name', name, '--workers', str(workers), '--runs', str(runs)]
                if dataset == 'wider':
                    command.extend(['--annotations', str(ROOT / 'data/wider/eval_tools.zip')])
                yield 'evaluate', command
                if dataset == 'wider':
                    yield 'ap', [sys.executable, str(ROOT / 'datasets/wider.py'), str(runs / (name + '.jsonl')),
                        '--data-dir', str(ROOT / 'data/wider')]
    yield 'summary', [sys.executable, str(ROOT / 'tools/summarize_public.py'), '--runs', str(runs),
        '--output', str(runs / 'public-tables.md'), '--require-complete']


def execute(runs, workers, dry_run=False):
    if not dry_run:
        check_wider(ROOT / 'data/wider/WIDER_val.zip')
    for kind, cmd in commands(runs, workers):
        print(subprocess.list2cmdline(cmd), flush=True)
        if dry_run:
            continue
        if kind != 'ap':
            subprocess.run(cmd, cwd=ROOT, check=True)
            continue
        result = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True, encoding='utf-8')
        # Parse before replacing an existing result, ensuring a failed evaluator leaves it intact.
        data = json.loads(result.stdout)
        target = Path(cmd[2]).with_suffix('.ap.json')
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent,
                                             prefix=target.name + '.', suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(data, stream, allow_nan=False)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs/repro')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    try:
        execute(args.runs.resolve(), args.workers, args.dry_run)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Matrix stopped: {exc}\n')


if __name__ == '__main__':
    main()
