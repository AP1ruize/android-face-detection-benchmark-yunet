"""Download selected Open Images validation JPEGs within a persistent body-byte budget.

Each GET reserves its entire HEAD-reported size before sending the request. Failed,
partial and interrupted attempts retain their full reservation: accounting is
conservative and includes all response-body reads. HTTP/TLS overhead is excluded.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from calibration_inputs import EXTENSIONS, fingerprint

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg'


def save_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def check_existing(path, value, label):
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != value:
        raise ValueError(f"Existing {label} differs; use a new location: {path}")


def establish_json(path, value, label):
    """Create immutable records without replacing an established record."""
    check_existing(path, value, label)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            check_existing(path, value, label)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def valid_jpeg(path):
    try:
        raw = path.read_bytes()
        return raw.startswith(b'\xff\xd8') and cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) is not None
    except OSError:
        return False


class Budget:
    def __init__(self, path, limit):
        self.path, self.limit, self.lock = path, limit, threading.Lock()
        self.state = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'reserved_bytes': 0, 'attempts': []}
        if self.state['reserved_bytes'] > limit:
            raise ValueError('Ledger exceeds requested budget')

    def reserve(self, image_id, size):
        with self.lock:
            if size <= 0 or self.state['reserved_bytes'] + size > self.limit:
                return False
            self.state['reserved_bytes'] += size
            self.state['attempts'].append({'id': image_id, 'reserved_bytes': size})
            save_json(self.path, self.state)
            return True


def download(row, args, budget):
    image_id = row['id']
    dest = args.images / (image_id + '.jpg')
    if valid_jpeg(dest):
        return image_id, None
    if dest.exists():
        return image_id, f'existing invalid file preserved: {dest}'
    if getattr(args, 'offline', False):
        return image_id, f'missing image in offline mode: {dest}'
    url = URL.format(image_id)
    error = None
    for attempt in range(args.retries + 1):
        try:
            head = urllib.request.Request(url, method='HEAD', headers={'Accept-Encoding': 'identity'})
            with urllib.request.urlopen(head, timeout=args.timeout) as response:
                length = int(response.headers['Content-Length'])
            if not budget.reserve(image_id, length):
                return image_id, 'budget exhausted before GET'
            request = urllib.request.Request(url, headers={'Accept-Encoding': 'identity'})
            tmp = dest.with_name(dest.name + '.part')
            try:
                with urllib.request.urlopen(request, timeout=args.timeout) as response:
                    if int(response.headers.get('Content-Length', '-1')) != length:
                        raise ValueError('GET size differs from HEAD')
                    remaining = length
                    with tmp.open('wb') as f:
                        while remaining:
                            chunk = response.read(min(65536, remaining))
                            if not chunk:
                                raise IOError('truncated response')
                            f.write(chunk)
                            remaining -= len(chunk)
                if not valid_jpeg(tmp):
                    raise ValueError('invalid JPEG')
                os.replace(tmp, dest)
                return image_id, None
            finally:
                tmp.unlink(missing_ok=True)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    return image_id, error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/oi/manifest.json')
    parser.add_argument('--images', type=Path, default=ROOT / 'data/oi/images')
    parser.add_argument('--calibration', type=Path, default=ROOT / 'data/oi/calibration')
    parser.add_argument('--selected', type=Path, default=ROOT / 'data/oi/selected.json')
    parser.add_argument('--fingerprints', type=Path, default=ROOT / 'data/oi/calibration-fingerprints.json')
    parser.add_argument('--ledger', type=Path, default=ROOT / 'data/oi/download-ledger.json')
    parser.add_argument('--offline', action='store_true', help='validate cached images only; never access the network')
    parser.add_argument('--budget-bytes', type=int, default=850000000)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--retries', type=int, default=2)
    parser.add_argument('--timeout', type=float, default=30)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.budget_bytes < 0 or args.retries < 0 or args.timeout <= 0:
        parser.error('Invalid budget, workers, retries or timeout')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    rows = manifest['rows']
    ids = []
    for row in rows:
        image_id = row['id']
        if not isinstance(image_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', image_id):
            raise ValueError(f'Invalid image ID: {image_id!r}')
        if row['split'] not in ('eval', 'calibration'):
            raise ValueError(f'Invalid split for {image_id}')
        ids.append(image_id)
    if len(ids) != len(set(ids)):
        raise ValueError('Manifest has duplicate IDs')
    check_existing(args.selected, rows, 'selection')
    args.images.mkdir(parents=True, exist_ok=True)
    if args.offline:
        budget = None
    else:
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        budget = Budget(args.ledger, args.budget_bytes)
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, row, args, budget) for row in rows]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            image_id, error = future.result()
            if error:
                failures.append((image_id, error))
                print(f'{image_id}: {error}', file=sys.stderr)
            if index % 100 == 0 or index == len(rows):
                reserved = budget.state["reserved_bytes"] if budget else 0
                print(f'{index}/{len(rows)} checked, {reserved} bytes reserved', flush=True)
    if failures:
        print(f'Incomplete: {len(failures)} failed; selected.json was not updated.', file=sys.stderr)
        return 1
    hashes = {}
    for row in rows:
        path = args.images / (row['id'] + '.jpg')
        if not valid_jpeg(path):
            raise ValueError(f'Invalid downloaded JPEG: {path}')
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        old = hashes.get(digest)
        if old and old['split'] != row['split']:
            raise ValueError(f'Identical JPEG across splits: {old["id"]}, {row["id"]}')
        hashes[digest] = row
    fingerprints = fingerprint(rows, args.images)
    check_existing(args.fingerprints, fingerprints, 'fingerprint manifest')
    args.calibration.mkdir(parents=True, exist_ok=True)
    expected_calibration = {row['id'] + '.jpg' for row in rows if row['split'] == 'calibration'}
    extra = [p.name for p in args.calibration.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS and p.name not in expected_calibration]
    if extra:
        raise ValueError(f'Calibration directory has unexpected images; use a clean directory: {extra[:5]}')
    for row in rows:
        if row['split'] == 'calibration':
            source = args.images / (row['id'] + '.jpg')
            dest = args.calibration / source.name
            if dest.exists() and source.read_bytes() != dest.read_bytes():
                raise ValueError(f'Existing calibration image differs; use a clean directory: {dest}')
            if not dest.exists():
                tmp = dest.with_name(dest.name + '.part')
                try:
                    shutil.copyfile(source, tmp)
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
    establish_json(args.fingerprints, fingerprints, 'fingerprint manifest')
    establish_json(args.selected, rows, 'selection')
    reserved = budget.state["reserved_bytes"] if budget else 0
    print(f'Complete: {len(rows)} images, {reserved} body bytes reserved; {args.selected}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
