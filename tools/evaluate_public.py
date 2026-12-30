"""Resumable public dataset evaluation. Run from the repository root."""
import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import threading
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT / 'tools'))
from benchmark_defaults import INPUT_SIZE, NMS_THRESHOLD, SCORE_THRESHOLD, WIDER_SCORE_THRESHOLD
from inference import OpenCVDetector, ORTDetector
from metrics import match as counts
from run_manifest import atomic_json, manifest, predictions

cv2.setNumThreads(1)
_local = threading.local()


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


def make_detector(args):
    if args.backend == 'opencv':
        return OpenCVDetector(args.model, (args.size, args.size), args.score, NMS_THRESHOLD)
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ORTDetector(args.model, (args.size, args.size), args.score, NMS_THRESHOLD, session_options=options)


def run_one(item, args):
    if not hasattr(_local, 'detector'):
        _local.detector = make_detector(args)
    image_id, source = item
    if args.dataset == 'wider':
        if not hasattr(_local, 'archive'):
            _local.archive = zipfile.ZipFile(args.zip)
        data = _local.archive.read(source)
    else:
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != args.image_hashes[image_id]:
            raise ValueError(f'Image changed after fingerprinting: {image_id}')
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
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
    parser.add_argument('--size', type=int, default=INPUT_SIZE)
    parser.add_argument('--name', required=True, help='Unique output name per dataset/model/backend/size')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--zip', type=Path, default=ROOT / 'data/wider/WIDER_val.zip')
    parser.add_argument('--annotations', type=Path, help='WIDER evaluation archive used by the AP scorer')
    parser.add_argument('--selected', type=Path, default=ROOT / 'data/oi/selected.json')
    parser.add_argument('--images', type=Path, default=ROOT / 'data/oi/images')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs/repro')
    args = parser.parse_args(argv)
    if args.size <= 0 or args.workers <= 0 or Path(args.name).name != args.name or args.name in ('.', '..'):
        parser.error('Size and workers must be positive and name must be a plain filename')
    if args.annotations is not None and args.dataset != 'wider':
        parser.error('--annotations applies only to WIDER')
    args.score = WIDER_SCORE_THRESHOLD if args.dataset == 'wider' else SCORE_THRESHOLD
    if args.dataset == 'wider':
        with zipfile.ZipFile(args.zip) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(('.jpg', '.jpeg'))]
        items = [('/'.join(n.split('/')[-2:]), n) for n in names]
        selected = None
        labels = None
    else:
        labels = args.selected.read_bytes()
        selected = json.loads(labels)
        items = []
        for entry in selected:
            if entry['split'] != 'eval':
                continue
            image_id = entry['id']
            if not isinstance(image_id, str) or not re.fullmatch('[A-Za-z0-9_-]+', image_id):
                raise ValueError('Invalid Open Images ID')
            items.append((image_id, args.images / (image_id + '.jpg')))
    if not items:
        raise ValueError('No evaluation images')
    if len({x[0] for x in items}) != len(items):
        raise ValueError('Duplicate image IDs in dataset')
    config = manifest(args, items, labels)
    args.runs.mkdir(parents=True, exist_ok=True)
    output = args.runs / (args.name + '.jsonl')
    expected = {image_id for image_id, _ in items}
    with predictions(output, config, expected) as run:
        evaluate(args, items, run)
        if selected is not None:
            summary = {'iou_threshold': config['iou_threshold'], 'processed': len(run.rows),
                       'expected': len(items), 'groups': summarize(run.rows, selected)}
            atomic_json(output.with_suffix('.summary.json'), summary)
            print(json.dumps(summary, indent=2))
        print(f'Completed {len(run.rows)}/{len(items)}: {output}')


def evaluate(args, items, run):
    pending = (item for item in items if item[0] not in run.seen)
    # Bounded submissions avoid loading all decoded images or futures at once.
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = set()
        for _ in range(args.workers * 2):
            item = next(pending, None)
            if item is not None:
                active.add(pool.submit(run_one, item, args))
        while active:
            finished, active = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                run.append(future.result())
                item = next(pending, None)
                if item is not None:
                    active.add(pool.submit(run_one, item, args))
            if len(run.rows) % 100 == 0:
                print(f'{len(run.rows)}/{len(items)}', flush=True)

if __name__ == '__main__':
    main()
