"""Resumable public dataset evaluation. Run from the repository root."""
import argparse
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from inference import OpenCVDetector, ORTDetector

cv2.setNumThreads(1)
_local = threading.local()


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = max(0, a[2]) * max(0, a[3]) + max(0, b[2]) * max(0, b[3]) - intersection
    return intersection / union if union else 0.0


def counts(predictions, truth, threshold=0.5):
    """Confidence-ordered one-to-one matching, with unmatched detections false positives."""
    remaining = set(range(len(truth)))
    tp = 0
    for pred in sorted(predictions, key=lambda x: x[4], reverse=True):
        if not remaining:
            break
        best = max(remaining, key=lambda index: iou(pred, truth[index]))
        if iou(pred, truth[best]) >= threshold:
            remaining.remove(best)
            tp += 1
    return tp, len(predictions) - tp, len(truth) - tp


def summarize(rows, selected):
    by_id = {item['id']: item for item in selected if item['split'] == 'eval'}
    groups = {}
    for row in rows:
        item = by_id[row['id']]
        group = groups.setdefault(item['group'], {'images': 0, 'tp': 0, 'fp': 0, 'fn': 0, 'images_with_fp': 0, 'inference_seconds': 0.0})
        truth = [[x * row['width'], y * row['height'], w * row['width'], h * row['height']] for x, y, w, h in item['boxes']]
        tp, fp, fn = counts(row['boxes'], truth)
        group['images'] += 1
        group['tp'] += tp
        group['fp'] += fp
        group['fn'] += fn
        group['images_with_fp'] += bool(fp)
        group['inference_seconds'] += row['inference_seconds']
    for g in groups.values():
        g['precision'] = g['tp'] / (g['tp'] + g['fp']) if g['tp'] + g['fp'] else None
        g['recall'] = g['tp'] / (g['tp'] + g['fn']) if g['tp'] + g['fn'] else None
        g['fp_per_image'] = g['fp'] / g['images']
        g['fraction_images_with_fp'] = g['images_with_fp'] / g['images']
        g['mean_inference_ms'] = 1000 * g['inference_seconds'] / g['images']
    return groups


def completed(path):
    """Recover a JSONL file after interruption, retaining only complete valid records."""
    rows = []
    if not path.exists():
        return rows
    with path.open('rb+') as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                stream.truncate(start)
                break
            try:
                rows.append(json.loads(line))
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f'Invalid completed record at byte {start} in {path}') from exc
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate image IDs in existing run')
    return rows


def make_detector(args):
    if args.backend == 'opencv':
        return OpenCVDetector(args.model, (args.size, args.size), args.score, 0.3)
    # Configure ORT before constructing the existing detector; each worker has one session.
    import onnxruntime as ort
    detector = ORTDetector.__new__(ORTDetector)
    detector.size, detector.score, detector.nms = (args.size, args.size), args.score, 0.3
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    detector.session = ort.InferenceSession(str(args.model), sess_options=opts, providers=['CPUExecutionProvider'])
    detector.input = detector.session.get_inputs()[0]
    shape = detector.input.shape
    if len(shape) != 4 or any(isinstance(shape[i], int) and shape[i] != detector.size[3-i] for i in (2, 3)):
        raise ValueError(f'Model input {shape} does not match requested size {args.size}')
    detector.dtype = np.float16 if detector.input.type == 'tensor(float16)' else np.float32
    return detector


def run_one(item, args):
    if not hasattr(_local, 'detector'):
        _local.detector = make_detector(args)
    image_id, source = item
    if args.dataset == 'wider':
        if not hasattr(_local, 'archive'):
            _local.archive = zipfile.ZipFile(args.zip)
        data = _local.archive.read(source)
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        image = cv2.imread(str(source))
    if image is None:
        raise ValueError(f'Could not decode image: {image_id}')
    start = time.perf_counter()
    boxes = _local.detector.detect(image)
    elapsed = time.perf_counter() - start
    row = {'id': image_id, 'width': image.shape[1], 'height': image.shape[0], 'boxes': boxes}
    if args.dataset == 'oi':
        row['inference_seconds'] = elapsed
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['wider', 'oi'])
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--backend', required=True, choices=['opencv', 'ort'])
    parser.add_argument('--size', type=int, default=320)
    parser.add_argument('--name', required=True, help='Unique output name per dataset/model/backend/size')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--zip', type=Path, default=ROOT / 'data/wider/WIDER_val.zip')
    parser.add_argument('--selected', type=Path, default=ROOT / 'data/oi/selected.json')
    parser.add_argument('--images', type=Path, default=ROOT / 'data/oi/images')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    args = parser.parse_args(argv)
    if args.size <= 0 or args.workers <= 0 or Path(args.name).name != args.name or args.name in ('.', '..'):
        parser.error('Size and workers must be positive and name must be a plain filename')
    args.score = 0.02 if args.dataset == 'wider' else 0.9
    if args.dataset == 'wider':
        with zipfile.ZipFile(args.zip) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(('.jpg', '.jpeg'))]
        items = [('/'.join(n.split('/')[-2:]), n) for n in names]
        selected = None
        source = str(args.zip.resolve())
    else:
        selected = json.loads(args.selected.read_text(encoding='utf-8'))
        items = [(entry['id'], args.images / (entry['id'] + '.jpg')) for entry in selected if entry['split'] == 'eval']
        source = hashlib.sha256(args.selected.read_bytes()).hexdigest()
    if len({x[0] for x in items}) != len(items):
        raise ValueError('Duplicate image IDs in dataset')
    args.runs.mkdir(parents=True, exist_ok=True)
    output = args.runs / (args.name + '.jsonl')
    metadata = args.runs / (args.name + '.meta.json')
    config = {'dataset': args.dataset, 'model': str(args.model.resolve()), 'model_sha256': hashlib.file_digest(args.model.open('rb'), 'sha256').hexdigest(), 'backend': args.backend, 'size': args.size, 'score': args.score, 'nms': 0.3, 'source': source}
    if metadata.exists():
        if json.loads(metadata.read_text(encoding='utf-8')) != config:
            raise ValueError('Existing run configuration does not match; choose a new name')
    elif output.exists() and output.stat().st_size:
        raise ValueError('Existing output lacks run metadata; choose a new name')
    else:
        metadata.write_text(json.dumps(config, indent=2), encoding='utf-8')
    rows = completed(output)
    done = {row['id'] for row in rows}
    if not done.issubset({item[0] for item in items}):
        raise ValueError('Existing output contains IDs outside dataset')
    pending = (item for item in items if item[0] not in done)
    # Bounded submissions avoid loading all decoded images or futures at once.
    with output.open('a', encoding='utf-8', newline='\n') as out, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = set()
        for _ in range(args.workers * 2):
            item = next(pending, None)
            if item is not None:
                active.add(pool.submit(run_one, item, args))
        while active:
            finished, active = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                row = future.result()
                out.write(json.dumps(row, separators=(',', ':')) + '\n')
                out.flush()
                rows.append(row)
                item = next(pending, None)
                if item is not None:
                    active.add(pool.submit(run_one, item, args))
            if len(rows) % 100 == 0:
                print(f'{len(rows)}/{len(items)}', flush=True)
    if selected is not None:
        summary = {'iou_threshold': 0.5, 'processed': len(rows), 'expected': len(items), 'groups': summarize(rows, selected)}
        summary_path = args.runs / (args.name + '.summary.json')
        summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(json.dumps(summary, indent=2))
    print(f'Completed {len(rows)}/{len(items)}: {output}')


if __name__ == '__main__':
    main()
