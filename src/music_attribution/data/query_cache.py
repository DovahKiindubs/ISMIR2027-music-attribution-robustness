from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE_VERSION = 1
SEGMENT_FIELDS = [
    "row_index",
    "segment_id",
    "dataset_id",
    "track_id",
    "prompt_id",
    "generation_id",
    "genre_id",
    "genre",
    "style_anchor",
    "generation_version",
    "song_id",
    "source_title",
    "generated_title",
    "audio_relpath",
    "structure_relpath",
    "segment_idx",
    "label",
    "start_sec",
    "end_sec",
    "duration_sec",
]


@dataclass(frozen=True)
class QuerySegment:
    row_index: int
    segment_id: str
    dataset_id: str
    track_id: str
    prompt_id: str
    generation_id: str
    genre_id: str
    genre: str
    style_anchor: str
    generation_version: str
    song_id: str
    source_title: str
    generated_title: str
    audio_relpath: str
    structure_relpath: str
    segment_idx: int
    label: str
    start_sec: float
    end_sec: float
    duration_sec: float

    def as_csv_row(self) -> dict[str, object]:
        row = dict(vars(self))
        for field in ("start_sec", "end_sec", "duration_sec"):
            row[field] = f"{float(row[field]):.6f}"
        return row


@dataclass(frozen=True)
class QueryEmbeddingCache:
    directory: Path
    embeddings: np.ndarray
    segments: tuple[QuerySegment, ...]
    metadata: dict[str, object]

    @property
    def dimension(self) -> int:
        return int(self.embeddings.shape[1])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(
        np.asarray(vector, dtype=np.float32).reshape(-1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    norm = float(np.linalg.norm(clean))
    if norm == 0.0:
        raise ValueError("cannot normalize a zero embedding")
    return clean / norm


def _atomic_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent, text=True
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=SEGMENT_FIELDS,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def write_query_cache(
    directory: Path,
    *,
    embeddings: np.ndarray,
    segments: list[QuerySegment],
    metadata: dict[str, object],
    overwrite: bool,
) -> None:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"embeddings must be a 2-D matrix, got shape={matrix.shape}")
    if matrix.shape[0] != len(segments):
        raise ValueError(
            f"cache row mismatch: embeddings={matrix.shape[0]} segments={len(segments)}"
        )
    expected_indices = list(range(len(segments)))
    actual_indices = [segment.row_index for segment in segments]
    if actual_indices != expected_indices:
        raise ValueError("segment row_index values must be contiguous and ordered")

    directory.mkdir(parents=True, exist_ok=True)
    final_embeddings = directory / "embeddings.npy"
    final_segments = directory / "segments.csv"
    final_metadata = directory / "metadata.json"
    existing = [
        path
        for path in (final_embeddings, final_segments, final_metadata)
        if path.exists()
    ]
    if existing and not overwrite:
        raise FileExistsError(
            f"query cache already exists at {directory}; use --overwrite after validation"
        )

    with tempfile.NamedTemporaryFile(
        prefix=".embeddings.", suffix=".npy", dir=directory, delete=False
    ) as handle:
        temporary_embeddings = Path(handle.name)
        np.save(handle, matrix)
    try:
        os.replace(temporary_embeddings, final_embeddings)
    except Exception:
        temporary_embeddings.unlink(missing_ok=True)
        raise

    _atomic_csv(final_segments, (segment.as_csv_row() for segment in segments))

    complete_metadata = {
        **metadata,
        "cache_version": CACHE_VERSION,
        "num_segments": len(segments),
        "embedding_dimension": int(matrix.shape[1]),
        "embeddings_sha256": sha256_file(final_embeddings),
        "segments_sha256": sha256_file(final_segments),
    }
    temporary_metadata = final_metadata.with_name(f".{final_metadata.name}.tmp")
    temporary_metadata.write_text(
        json.dumps(complete_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_metadata, final_metadata)


def _parse_segment(row: dict[str, str]) -> QuerySegment:
    return QuerySegment(
        row_index=int(row["row_index"]),
        segment_id=row["segment_id"],
        dataset_id=row["dataset_id"],
        track_id=row["track_id"],
        prompt_id=row["prompt_id"],
        generation_id=row["generation_id"],
        genre_id=row["genre_id"],
        genre=row["genre"],
        style_anchor=row["style_anchor"],
        generation_version=row["generation_version"],
        song_id=row["song_id"],
        source_title=row["source_title"],
        generated_title=row["generated_title"],
        audio_relpath=row["audio_relpath"],
        structure_relpath=row["structure_relpath"],
        segment_idx=int(row["segment_idx"]),
        label=row["label"],
        start_sec=float(row["start_sec"]),
        end_sec=float(row["end_sec"]),
        duration_sec=float(row["duration_sec"]),
    )


def load_query_cache(
    directory: Path, *, verify_hashes: bool = True
) -> QueryEmbeddingCache:
    embeddings_path = directory / "embeddings.npy"
    segments_path = directory / "segments.csv"
    metadata_path = directory / "metadata.json"
    for path in (embeddings_path, segments_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"query cache file missing: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata.get("cache_version", -1)) != CACHE_VERSION:
        raise ValueError(f"unsupported query cache version in {metadata_path}")
    if verify_hashes:
        checks = {
            embeddings_path: metadata.get("embeddings_sha256"),
            segments_path: metadata.get("segments_sha256"),
        }
        for path, expected in checks.items():
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(f"query cache checksum mismatch: {path}")

    embeddings = np.load(embeddings_path, mmap_mode="r")
    if embeddings.ndim != 2:
        raise ValueError(f"query embedding matrix must be 2-D: {embeddings.shape}")
    with segments_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(SEGMENT_FIELDS).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"segments.csv missing columns: {sorted(missing)}")
        segments = tuple(_parse_segment(row) for row in reader)

    if embeddings.shape[0] != len(segments):
        raise ValueError(
            f"query cache row mismatch: embeddings={embeddings.shape[0]} "
            f"segments={len(segments)}"
        )
    if int(metadata.get("num_segments", -1)) != len(segments):
        raise ValueError("query cache metadata num_segments mismatch")
    if int(metadata.get("embedding_dimension", -1)) != embeddings.shape[1]:
        raise ValueError("query cache metadata embedding_dimension mismatch")
    for expected, segment in enumerate(segments):
        if segment.row_index != expected:
            raise ValueError("segments.csv row_index is not contiguous")

    return QueryEmbeddingCache(
        directory=directory,
        embeddings=embeddings,
        segments=segments,
        metadata=metadata,
    )
