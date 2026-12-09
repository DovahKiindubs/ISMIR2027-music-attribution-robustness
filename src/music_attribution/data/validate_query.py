#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import struct
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def npy_shape_and_expected_size(path: Path) -> tuple[tuple[int, ...], int]:
    with path.open("rb") as handle:
        if handle.read(6) != b"\x93NUMPY":
            raise ValueError(f"invalid NPY magic: {path}")
        major, _minor = handle.read(2)
        if major == 1:
            header_size = struct.unpack("<H", handle.read(2))[0]
        elif major in {2, 3}:
            header_size = struct.unpack("<I", handle.read(4))[0]
        else:
            raise ValueError(f"unsupported NPY version {major}: {path}")
        header = ast.literal_eval(handle.read(header_size).decode("latin1").strip())
        data_offset = handle.tell()
    shape = tuple(int(value) for value in header["shape"])
    dtype = str(header["descr"])
    digits = "".join(character for character in dtype if character.isdigit())
    if not digits:
        raise ValueError(f"cannot determine NPY dtype size from {dtype!r}: {path}")
    expected_size = data_offset + math.prod(shape) * int(digits)
    return shape, expected_size


def validate(
    cache: Path,
    clap_segments: Path,
    *,
    expected_tracks: int,
    expected_segments: int,
    expected_dimension: int,
) -> None:
    embeddings = cache / "embeddings.npy"
    segments = cache / "segments.csv"
    metadata_path = cache / "metadata.json"
    for path in (embeddings, segments, metadata_path, clap_segments):
        if not path.is_file():
            raise FileNotFoundError(path)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_values = {
        "cache_version": 1,
        "encoder": "muq",
        "num_tracks": expected_tracks,
        "num_segments": expected_segments,
        "embedding_dimension": expected_dimension,
        "skipped_segments": 0,
        "target_sample_rate": 48_000,
        "encoder_native_sample_rate": 24_000,
        "encoder_resampler": "torchaudio.transforms.Resample",
        "encoder_resample_method": "sinc_interp_hann",
        "encoder_resample_lowpass_filter_width": 6,
        "encoder_resample_rolloff": 0.99,
    }
    mismatches = {
        key: {"expected": expected, "actual": metadata.get(key)}
        for key, expected in expected_values.items()
        if metadata.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"MuQ query metadata mismatch: {mismatches}")
    for field in ("encoder_checkpoint_revision", "encoder_checkpoint_sha256"):
        if not str(metadata.get(field, "")).strip():
            raise ValueError(f"MuQ query metadata missing provenance field: {field}")

    shape, expected_size = npy_shape_and_expected_size(embeddings)
    if shape != (expected_segments, expected_dimension):
        raise ValueError(
            f"MuQ embedding shape mismatch: expected "
            f"{(expected_segments, expected_dimension)}, got {shape}"
        )
    if embeddings.stat().st_size != expected_size:
        raise ValueError(
            f"truncated MuQ embedding matrix: expected {expected_size} bytes, "
            f"got {embeddings.stat().st_size}"
        )

    embedding_hash = sha256(embeddings)
    segment_hash = sha256(segments)
    if metadata.get("embeddings_sha256") != embedding_hash:
        raise ValueError("MuQ embeddings.npy SHA-256 does not match metadata.json")
    if metadata.get("segments_sha256") != segment_hash:
        raise ValueError("MuQ segments.csv SHA-256 does not match metadata.json")
    clap_segment_hash = sha256(clap_segments)
    if segment_hash != clap_segment_hash:
        raise ValueError(
            "MuQ and CLAP segments.csv differ; encoder replication requires "
            "identical segment identity, order, labels, and boundaries"
        )

    print(
        "[validate] MuQ query cache ok: "
        f"tracks={expected_tracks} segments={expected_segments} "
        f"dimension={expected_dimension} segments_sha256={segment_hash[:12]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--clap-segments", type=Path, required=True)
    parser.add_argument("--expected-tracks", type=int, default=100)
    parser.add_argument("--expected-segments", type=int, default=1043)
    parser.add_argument("--expected-dimension", type=int, default=1024)
    args = parser.parse_args()
    validate(
        args.cache,
        args.clap_segments,
        expected_tracks=args.expected_tracks,
        expected_segments=args.expected_segments,
        expected_dimension=args.expected_dimension,
    )


if __name__ == "__main__":
    main()
