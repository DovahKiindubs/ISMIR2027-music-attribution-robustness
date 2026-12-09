#!/usr/bin/env python3
import argparse
import re
import shlex
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable


AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a",
    ".aac",
    ".aif",
    ".aiff",
    ".wma",
}


def patch_natten_cuda_probe_for_cpu() -> None:
    """NATTEN 0.17.x may call CUDA APIs at import time even on CPU."""
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        Path(sys.prefix) / "lib" / py_ver / "site-packages" / "natten" / "utils" / "misc.py",
        Path("/usr/local/lib") / py_ver / "site-packages" / "natten" / "utils" / "misc.py",
    ]

    target = next((p for p in candidates if p.exists()), None)
    if target is None:
        return

    src = target.read_text(encoding="utf-8")
    if "if not torch.cuda.is_available()" in src:
        return

    pattern = (
        r"major,\s*minor\s*=\s*torch\.cuda\.get_device_capability\(device_index\)\n"
        r"\s*return\s+major\s*\*\s*10\s*\+\s*minor"
    )
    replacement = (
        "if not torch.cuda.is_available():\n"
        "        return 0\n"
        "    try:\n"
        "        major, minor = torch.cuda.get_device_capability(device_index)\n"
        "    except Exception:\n"
        "        return 0\n"
        "    return major * 10 + minor"
    )
    patched, count = re.subn(pattern, replacement, src, count=1)
    if count == 0:
        return

    try:
        target.write_text(patched, encoding="utf-8")
    except PermissionError:
        print(f"[allin1] skip natten CPU patch (permission denied): {target}")
        return

    print(f"[allin1] patched natten CPU import guard: {target}")


def parse_input_roots(input_paths: str) -> list[Path]:
    roots = [Path(p.strip()) for p in input_paths.split(",") if p.strip()]
    if not roots:
        raise ValueError("input-paths is empty")
    return roots


def collect_audio_files(roots: Iterable[Path]) -> list[Path]:
    audio_files: list[Path] = []
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Input path not found: {root}")

        if root.is_file():
            if root.suffix.lower() not in AUDIO_EXTENSIONS:
                raise RuntimeError(f"Unsupported audio extension: {root}")
            audio_files.append(root)
            continue

        if not root.is_dir():
            raise RuntimeError(f"Input path is neither file nor directory: {root}")

        audio_files.extend(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )

    return sorted(audio_files, key=lambda p: str(p))


def find_root_for_file(audio_path: Path, roots: Iterable[Path]) -> Path:
    for root in roots:
        try:
            audio_path.relative_to(root)
            return root
        except ValueError:
            continue
    raise RuntimeError(f"Cannot map {audio_path} to an input root")


def has_existing_result_json(audio_path: Path, output_dir: Path) -> bool:
    # Match only the exact expected JSON name. Prefix matching would treat
    # `Song.mp3` and `Song (1).mp3` as the same track when checking skips.
    direct = output_dir / f"{audio_path.stem}.json"
    return direct.exists()


def chunked(items: list[Path], batch_size: int) -> Iterable[list[Path]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def cleanup_dir(path_str: str) -> None:
    if not path_str:
        return
    path = Path(path_str)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def cleanup_temp_byproducts(args: argparse.Namespace) -> None:
    if args.keep_byproducts:
        return
    cleanup_dir(args.demix_dir)
    cleanup_dir(args.spec_dir)


def resolve_allin1_launcher() -> list[str]:
    cli = shutil.which("allin1")
    if cli:
        return [cli]

    # Fallback when shell PATH hides venv scripts: run module directly.
    probe = subprocess.call([sys.executable, "-c", "import allin1.cli"])
    if probe == 0:
        return [sys.executable, "-m", "allin1.cli"]

    raise RuntimeError(
        "allin1 not found. Install it in current env, e.g. "
        "`pip install \"git+https://github.com/mir-aidj/all-in-one.git@refs/pull/36/head\"`"
    )


def ensure_runtime(device: str) -> list[str]:
    launcher = resolve_allin1_launcher()

    # The NATTEN patch is only needed for CPU execution. In Docker we often run
    # as a non-root UID so site-packages may not be writable at runtime.
    if device == "cpu":
        patch_natten_cuda_probe_for_cpu()

    check_cmd = (
        "import torch, natten, natten.functional as F; "
        "print('[allin1] torch', torch.__version__); "
        "print('[allin1] cuda', torch.version.cuda, torch.cuda.is_available()); "
        "print('[allin1] natten', natten.__version__); "
        "required=('na1d_qk','na1d_av','na2d_qk','na2d_av'); "
        "missing=[x for x in required if not hasattr(F, x)]; "
        "print('[allin1] natten functional missing', missing); "
        "assert not missing, f'Incompatible natten API: {missing}'"
    )
    subprocess.check_call([sys.executable, "-c", check_cmd])

    if device == "cuda":
        cuda_ok = (
            subprocess.call(
                [
                    sys.executable,
                    "-c",
                    "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)",
                ]
            )
            == 0
        )
        if not cuda_ok:
            raise RuntimeError("device=cuda but torch.cuda.is_available() is False")

    return launcher


def build_common_args(args: argparse.Namespace, output_root: Path) -> list[str]:
    cmd = ["-m", args.model, "-d", args.device]
    if args.visualize:
        cmd += ["-v", "--viz-dir", str(output_root / "viz")]
    if args.sonify:
        cmd += ["-s", "--sonif-dir", str(output_root / "sonif")]
    if args.embed:
        cmd += ["-e"]
    if args.activ:
        cmd += ["-a"]
    if args.keep_byproducts:
        cmd += ["-k"]
    if args.demix_dir:
        cmd += ["--demix-dir", args.demix_dir]
    elif args.keep_byproducts:
        cmd += ["--demix-dir", str(output_root / "demix")]
    if args.spec_dir:
        cmd += ["--spec-dir", args.spec_dir]
    elif args.keep_byproducts:
        cmd += ["--spec-dir", str(output_root / "spec")]
    if args.no_multiprocess:
        cmd += ["--no-multiprocess"]
    if args.overwrite:
        cmd += ["--overwrite"]
    return cmd


def run(args: argparse.Namespace) -> None:
    input_roots = parse_input_roots(args.input_paths)
    output_root = Path(args.out_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    allin1_launcher = ensure_runtime(args.device)

    audio_files = collect_audio_files(input_roots)
    if args.max_files > 0:
        audio_files = audio_files[: args.max_files]

    if args.num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("shard_index must satisfy 0 <= shard_index < num_shards")
    if args.batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    if args.num_shards > 1:
        audio_files = audio_files[args.shard_index :: args.num_shards]

    if not audio_files:
        raise RuntimeError("No supported audio files found.")

    print(f"[allin1] input_roots={','.join(str(p) for p in input_roots)}")
    print(f"[allin1] out_dir={output_root}")
    print(f"[allin1] detected_audio_files={len(audio_files)}")
    print(
        f"[allin1] batch_size={args.batch_size} "
        f"num_shards={args.num_shards} shard_index={args.shard_index}"
    )
    for sample in audio_files[:10]:
        print(f"[allin1] sample={sample}")

    # Remove leftovers from previous interrupted runs for this shard. Each shard
    # uses its own temp directories, so this cleanup is isolated and safe.
    cleanup_temp_byproducts(args)

    common_args = build_common_args(args, output_root)
    total = len(audio_files)
    executed = 0
    skipped = 0
    failed = 0
    pending_by_output_dir: dict[Path, list[Path]] = defaultdict(list)

    for idx, audio_path in enumerate(audio_files, start=1):
        source_root = find_root_for_file(audio_path, input_roots)
        rel_path = audio_path.relative_to(source_root)
        file_output_dir = output_root / source_root.name / rel_path.parent
        file_output_dir.mkdir(parents=True, exist_ok=True)

        if args.skip_existing_json and not args.overwrite and has_existing_result_json(
            audio_path, file_output_dir
        ):
            skipped += 1
            print(f"[allin1] ({idx}/{total}) skipped existing json: {audio_path}")
            continue

        pending_by_output_dir[file_output_dir].append(audio_path)

    pending_files = sum(len(paths) for paths in pending_by_output_dir.values())
    batch_idx = 0
    total_batches = sum(
        (len(paths) + args.batch_size - 1) // args.batch_size
        for paths in pending_by_output_dir.values()
    )

    for file_output_dir, paths in pending_by_output_dir.items():
        for batch in chunked(paths, args.batch_size):
            batch_idx += 1
            cmd = [*allin1_launcher, *common_args, "-o", str(file_output_dir), *map(str, batch)]
            sample = batch[0]
            print(
                f"[allin1] batch ({batch_idx}/{total_batches}) "
                f"size={len(batch)} sample={sample}"
            )
            print(f"[allin1] running:", " ".join(shlex.quote(x) for x in cmd))

            if args.dry_run:
                continue

            try:
                subprocess.check_call(cmd)
                executed += len(batch)
            except subprocess.CalledProcessError:
                failed += len(batch)
                if not args.continue_on_error:
                    raise
                print(
                    "[allin1] batch failed, continue_on_error=True: "
                    f"out_dir={file_output_dir} size={len(batch)}"
                )
            finally:
                cleanup_temp_byproducts(args)

    print(
        f"[allin1] done. executed={executed}, skipped={skipped}, "
        f"failed={failed}, total={total}, pending={pending_files}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run allin1 on server without Modal.")
    parser.add_argument(
        "--input-paths",
        default="datasets/AI_gen,datasets/Artists",
        help="Comma-separated input roots.",
    )
    parser.add_argument("--out-dir", default="outputs/allin1_struct", help="Output root directory.")
    parser.add_argument("--model", default="harmonix-all")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--sonify", action="store_true")
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--activ", action="store_true")
    parser.add_argument("--keep-byproducts", action="store_true")
    parser.add_argument("--demix-dir", default="", help="Directory for demixed stems.")
    parser.add_argument("--spec-dir", default="", help="Directory for extracted spectrograms.")
    parser.add_argument("--no-multiprocess", action="store_true", default=True)
    parser.add_argument("--multiprocess", dest="no_multiprocess", action="store_false")
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--skip-existing-json", action="store_true", default=True)
    parser.add_argument("--no-skip-existing-json", dest="skip_existing_json", action="store_false")
    parser.add_argument("--continue-on-error", action="store_true", default=False)
    parser.add_argument("--max-files", type=int, default=0, help="For smoke test; 0 means no limit.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of files to pass to one allin1 invocation (default: 1).",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split sorted file list into N shards for parallel multi-GPU runs (default: 1).",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Zero-based shard index to process when num_shards > 1 (default: 0).",
    )
    parser.add_argument("--dry-run", action="store_true", default=False)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
