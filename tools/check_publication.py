#!/usr/bin/env python3
"""Check Git index blobs for common accidental publication hazards."""
import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import PurePosixPath

WRAPPER = 'android/gradle/wrapper/gradle-wrapper.jar'
WRAPPER_SHA256 = '498495120a03b9a6ab5d155f5de3c8f0d986a449153702fb80fc80e134484f17'
BLOCK_DIRS = {'data', 'models', 'runs', 'outputs', 'results', 'raw', 'private', 'photos', 'images', '.local-sdk', '.venv'}
BLOCK_EXT = set('jpg jpeg png webp heic heif arw dng raw cr2 nef gif bmp tif tiff mp4 mov avi zip tar gz tgz 7z rar csv json jsonl parquet mat npy npz onnx ort bin log apk aab jks keystore pem key p12 pfx cer crt der kdbx'.split())
SECRET_NAME = re.compile(r'(?i)^(?:\.env(?:\..*)?|(?:local|key)\.properties|credentials.*|secrets.*|id_rsa|id_ed25519)$')
# Patterns are intentionally conservative; inspect all content manually as well.
CHECKS = [
    ('private key', re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----')),
    ('GitHub token', re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b')),
    ('cloud access key', re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b')),
    ('token or password assignment', re.compile(r'''(?i)\b(?:api[_-]?key|access[_-]?token|secret[_-]?key|password)\s*[:=]\s*["'][A-Za-z0-9_./+\-=]{12,}["']''')),
    ('Windows absolute path', re.compile(r'(?i)(?<![a-z0-9])[a-z]:[\\/][^\s\"\']+')),
    ('Unix home path', re.compile(r'(?<![\w])/(?:home|Users)/[^/\s"\']+/')),
]


def check_blob(path, blob, mode='100644'):
    parts = PurePosixPath(path).parts
    low = [p.lower() for p in parts]
    name = low[-1] if low else ''
    if mode not in ('100644', '100755'):
        return ['non-regular Git entry']
    if any(p in BLOCK_DIRS for p in low) or SECRET_NAME.match(name):
        return ['private or generated path']
    if low[0] == 'datasets' and (len(low) != 2 or not (name == 'readme.md' or name.endswith('.py'))):
        return ['dataset content']
    suffix = name.rsplit('.', 1)[-1] if '.' in name else ''
    if name.endswith('.onnx.data') or suffix in BLOCK_EXT:
        return ['private or generated file type']
    if path == WRAPPER:
        return [] if hashlib.sha256(blob).hexdigest() == WRAPPER_SHA256 else ['wrapper digest mismatch']
    if b'\0' in blob:
        return ['unreviewed binary file']
    try:
        content = blob.decode('utf-8-sig')
    except UnicodeDecodeError:
        return ['non-UTF-8 file']
    return [label for label, pattern in CHECKS if pattern.search(content)]


def git(*args):
    return subprocess.run(['git', *args], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true', help='check every tracked index entry, including staged changes')
    args = parser.parse_args()
    try:
        entries = {}
        for item in git('ls-files', '--stage', '-z').split(b'\0'):
            if not item:
                continue
            meta, raw_path = item.split(b'\t', 1)
            mode, oid, stage = meta.decode('ascii').split()
            path = raw_path.decode('utf-8', 'surrogateescape')
            if stage != '0':
                print(f'{path}: unresolved index entry', file=sys.stderr)
                return 1
            entries[path] = (mode, oid)
        selected = set(entries) if args.all else {
            p.decode('utf-8', 'surrogateescape') for p in
            git('diff', '--cached', '--name-only', '--diff-filter=ACMRT', '-z').split(b'\0') if p
        }
        issues = 0
        for path in sorted(selected):
            if path not in entries:
                print(f'{path}: missing index entry', file=sys.stderr)
                issues += 1
                continue
            mode, oid = entries[path]
            for problem in check_blob(path, git('cat-file', 'blob', oid), mode):
                print(f'{path}: {problem}', file=sys.stderr)
                issues += 1
        if issues:
            print(f'Publication check failed: {issues} finding(s).', file=sys.stderr)
            return 1
        print(f'Publication check passed: {len(selected)} index file(s).')
        return 0
    except (subprocess.CalledProcessError, OSError, ValueError) as exc:
        print(f'Publication check could not complete: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
