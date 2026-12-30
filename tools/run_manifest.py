"""Content identities and crash-safe checkpoints for local public evaluations."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from benchmark_defaults import IOU_THRESHOLD, NMS_THRESHOLD

SOURCES = (
    'tools/evaluate_public.py', 'tools/run_manifest.py', 'tools/run_matrix.py',
    'tools/summarize_public.py', 'python/inference.py', 'python/metrics.py',
    'python/benchmark_defaults.py',
    'datasets/wider.py', 'requirements.txt',
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def git_version():
    """Record only the revision and dirty flag, including untracked evaluation code."""
    def git(*arguments):
        return subprocess.check_output(
            ['git', '--no-optional-locks', *arguments], cwd=ROOT, stderr=subprocess.DEVNULL
        )

    try:
        revision = git('rev-parse', '--verify', 'HEAD').decode('ascii').strip()
        dirty = bool(git('status', '--porcelain=v1', '--untracked-files=normal', '--', *SOURCES))
    except (OSError, subprocess.CalledProcessError):
        # Source digests still identify a distribution without Git metadata.
        return None
    return {'revision': revision, 'source_dirty': dirty}


def environment(backend, dataset):
    versions = {
        'python': platform.python_version(), 'implementation': platform.python_implementation(),
        'system': platform.system(), 'release': platform.release(), 'machine': platform.machine(),
        'processor': platform.processor(), 'cpu_count': os.cpu_count(),
        'opencv': cv2.__version__, 'opencv_threads': cv2.getNumThreads(), 'numpy': np.__version__,
    }
    if backend == 'ort':
        import onnxruntime

        versions['onnxruntime'] = onnxruntime.__version__
        versions['provider'] = 'CPUExecutionProvider'
        versions['intra_op_threads'] = versions['inter_op_threads'] = 1
    if dataset == 'wider':
        import scipy

        versions['scipy'] = scipy.__version__
    return versions


def manifest(args, items, labels):
    if args.dataset == 'wider':
        data = {'archive_sha256': digest(args.zip)}
        if args.annotations is not None:
            data['annotations_sha256'] = digest(args.annotations)
    else:
        # Bind the actual selected image bytes to their IDs without listing IDs or paths.
        args.image_hashes = {image_id: digest(path) for image_id, path in items}
        data = {
            'labels_sha256': hashlib.sha256(labels).hexdigest(),
            'images_sha256': hashlib.sha256(encode(args.image_hashes)).hexdigest(),
        }
    return {
        'schema': 2, 'dataset': args.dataset, 'expected': len(items), 'data': data,
        'model_sha256': digest(args.model), 'backend': args.backend, 'size': args.size,
        'score': args.score, 'nms': NMS_THRESHOLD, 'iou_threshold': IOU_THRESHOLD, 'workers': args.workers,
        'environment': environment(args.backend, args.dataset),
        'source': {'git': git_version(), 'sha256': {name: digest(ROOT / name) for name in SOURCES}},
    }


def atomic_json(path, data):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encode(data) + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_row(row, dataset, expected, seen):
    fields = {'id', 'width', 'height', 'boxes'}
    if dataset == 'oi':
        fields.add('inference_seconds')
    if not isinstance(row, dict) or row.keys() != fields:
        raise ValueError('Invalid prediction record fields')
    image_id = row['id']
    if not isinstance(image_id, str) or image_id not in expected or image_id in seen:
        raise ValueError('Unexpected or duplicate image ID')
    if any(type(row[key]) is not int or row[key] <= 0 for key in ('width', 'height')):
        raise ValueError('Invalid prediction dimensions')
    if dataset == 'oi' and (not finite(row['inference_seconds']) or row['inference_seconds'] < 0):
        raise ValueError('Invalid inference time')
    if not isinstance(row['boxes'], list):
        raise ValueError('Invalid prediction boxes')
    for box in row['boxes']:
        if (not isinstance(box, list) or len(box) != 5 or not all(map(finite, box))
                or min(box[2:4]) <= 0 or not 0 <= box[4] <= 1):
            raise ValueError('Invalid prediction box or score')
    seen.add(image_id)


class Predictions:
    """The checkpoint commits a prefix of JSONL, binding it to the entire manifest."""

    def __init__(self, stream, checkpoint, config, expected):
        self.stream = stream
        self.checkpoint = checkpoint
        self.dataset = config['dataset']
        self.expected = expected
        self.seen = set()
        self.rows = []
        self.hash = hashlib.sha256(encode(config) + b'\n')

    def state(self):
        return {'count': len(self.rows), 'sha256': self.hash.hexdigest()}

    def resume(self):
        state = json.loads(self.checkpoint.read_bytes())
        if (not isinstance(state, dict) or state.keys() != {'count', 'sha256'}
                or type(state['count']) is not int or not 0 <= state['count'] <= len(self.expected)):
            raise ValueError('Invalid run checkpoint')
        for _ in range(state['count']):
            line = self.stream.readline()
            if not line.endswith(b'\n'):
                raise ValueError('Missing or truncated committed prediction')
            row = json.loads(line)
            validate_row(row, self.dataset, self.expected, self.seen)
            self.hash.update(line)
            self.rows.append(row)
        if self.state() != state:
            raise ValueError('Committed predictions do not match the checkpoint')
        # A crash can leave one full or partial line after the last atomic checkpoint.
        end = self.stream.tell()
        if self.stream.readline():
            if len(self.rows) == len(self.expected) or self.stream.read(1):
                raise ValueError('Unexpected data after the committed predictions')
            self.stream.truncate(end)
            self.stream.seek(end)

    def append(self, row):
        validate_row(row, self.dataset, self.expected, self.seen)
        line = encode(row) + b'\n'
        self.stream.write(line)
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.hash.update(line)
        self.rows.append(row)
        atomic_json(self.checkpoint, self.state())


def lock(stream):
    """Hold an OS lock until the stream closes, including on process termination."""
    if os.name == 'nt':
        import msvcrt

        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def predictions(output, config, expected):
    metadata = output.with_suffix('.meta.json')
    checkpoint = output.with_suffix('.checkpoint.json')
    artifacts = (output, metadata, checkpoint, output.with_suffix('.summary.json'), output.with_suffix('.ap.json'))
    existing = any(path.exists() for path in artifacts)
    if existing and not all(path.is_file() for path in (output, metadata, checkpoint)):
        raise ValueError('Incomplete or legacy run; use a fresh output name')
    with output.open('r+b' if existing else 'x+b') as stream:
        lock(stream)
        run = Predictions(stream, checkpoint, config, expected)
        if existing:
            if encode(json.loads(metadata.read_bytes())) != encode(config):
                raise ValueError('Run manifest mismatch; use a fresh output name')
            run.resume()
        else:
            atomic_json(metadata, config)
            atomic_json(checkpoint, run.state())
        yield run
