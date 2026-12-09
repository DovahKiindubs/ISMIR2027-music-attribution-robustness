#!/usr/bin/env python3
"""Verify the released metadata and optionally restore query inputs to runtime paths.

Default: verify only. --restore copies the query manifest and frozen structure
JSON to datasets/AI_gen. It never overwrites a different existing file and does
not create a partial embedding cache from audit-only metadata.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-root', type=Path, default=ROOT / 'datasets/metadata')
    parser.add_argument('--dataset-root', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--restore', action='store_true')
    args = parser.parse_args()
    metadata = args.metadata_root.resolve()
    manifest = json.loads((metadata / 'checksums.json').read_text())
    for entry in manifest['files']:
        path = (metadata / entry['path']).resolve()
        if not path.is_relative_to(metadata):
            raise ValueError(f"metadata path outside release: {entry['path']}")
        if path.stat().st_size != entry['size_bytes'] or sha256(path) != entry['sha256']:
            raise ValueError(f'metadata checksum mismatch: {path}')
    print(f"Verified {len(manifest['files'])} metadata files.")
    if not args.restore:
        return
    source = metadata / 'AI_gen'
    files = [source / 'manifest.csv', *sorted((source / 'structure').rglob('*.json'))]
    copies = [(path, args.dataset_root / 'AI_gen' / path.relative_to(source)) for path in files]
    # Check all conflicts before making any writes.
    for src, dest in copies:
        if dest.exists() and (not dest.is_file() or sha256(src) != sha256(dest)):
            raise FileExistsError(f'refusing to overwrite different existing input: {dest}')
    for src, dest in copies:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(src, dest)
    print(f'Restored/verified {len(copies)} query manifest/structure files.')


if __name__ == '__main__':
    main()
