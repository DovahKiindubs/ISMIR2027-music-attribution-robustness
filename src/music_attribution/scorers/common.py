from __future__ import annotations

import csv
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from music_attribution.data.query_cache import QuerySegment

IDENTITY_OUTPUT_FIELDS = [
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
    "segment_id",
    "segment_idx",
    "label",
    "start_sec",
    "end_sec",
    "duration_sec",
]


def identity_row(segment: QuerySegment) -> dict[str, object]:
    return {field: getattr(segment, field) for field in IDENTITY_OUTPUT_FIELDS}


def topk_indices(values: np.ndarray, k: int) -> np.ndarray:
    effective = min(max(int(k), 0), int(values.size))
    if effective == 0:
        return np.empty((0,), dtype=np.int64)
    partition = np.argpartition(-values, effective - 1)[:effective]
    return partition[np.argsort(-values[partition])]


def write_csv_atomic(
    path: Path,
    *,
    fields: list[str],
    rows: Iterable[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent, text=True
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fields,
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise
