#!/usr/bin/env python3
"""Save runtime/package versions, Git identity and hashes of explicitly named files."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    result = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--hash-file', type=Path, action='append', default=[])
    args = parser.parse_args()
    hashes = {}
    for path in args.hash_file:
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''): digest.update(block)
        hashes[str(path)] = digest.hexdigest()
    packages = {d.metadata['Name']: d.version for d in distributions() if d.metadata['Name']}
    data = dict(recorded_at=datetime.now(timezone.utc).isoformat(),
                python=sys.version, platform=platform.platform(), git_commit=git('rev-parse', 'HEAD'),
                git_status=git('status', '--short'), submodules=git('ls-files', '-s', 'embedding'),
                packages=dict(sorted(packages.items())), sha256=hashes)
    try:
        import torch
        data['torch'] = dict(version=torch.__version__, cuda=torch.version.cuda,
                             cuda_available=torch.cuda.is_available(),
                             devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    except ImportError:
        data['torch'] = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__': main()
