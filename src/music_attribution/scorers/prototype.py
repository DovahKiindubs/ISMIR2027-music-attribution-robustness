from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from music_attribution.data.query_cache import QueryEmbeddingCache
from music_attribution.scorers.common import (
    IDENTITY_OUTPUT_FIELDS,
    identity_row,
    topk_indices,
    write_csv_atomic,
)


@dataclass(frozen=True)
class PrototypePack:
    label: str
    matrix: np.ndarray
    artists: tuple[str, ...]
    num_segments: np.ndarray


def load_prototype_cache(directory: Path) -> dict[str, PrototypePack]:
    index_path = directory / "index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"prototype index missing: {index_path}")

    packs: dict[str, PrototypePack] = {}
    with index_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            label = row["label"].strip().lower()
            matrix_path = directory / row["emb_path"]
            artists_path = directory / row["artists_path"]
            matrix = np.asarray(np.load(matrix_path, mmap_mode="r"), dtype=np.float32)
            artists: list[str] = []
            counts: list[int] = []
            with artists_path.open("r", encoding="utf-8", newline="") as artist_handle:
                for artist_row in csv.DictReader(artist_handle):
                    artists.append(artist_row["artist"])
                    counts.append(int(artist_row.get("num_segments", "0")))
            if matrix.ndim != 2 or matrix.shape[0] != len(artists):
                raise ValueError(
                    f"prototype cache mismatch for label={label}: "
                    f"matrix={matrix.shape}, artists={len(artists)}"
                )
            packs[label] = PrototypePack(
                label=label,
                matrix=matrix,
                artists=tuple(artists),
                num_segments=np.asarray(counts, dtype=np.int64),
            )
    if not packs:
        raise ValueError(f"prototype cache contains no labels: {directory}")
    return packs


def score_prototypes(
    query_cache: QueryEmbeddingCache,
    prototype_cache: Path,
    output_dir: Path,
    *,
    top_k: int,
) -> tuple[int, int]:
    packs = load_prototype_cache(prototype_cache)
    prediction_rows: list[dict[str, object]] = []
    ranking_rows: list[dict[str, object]] = []
    skipped = 0

    for segment, embedding in zip(query_cache.segments, query_cache.embeddings):
        pack = packs.get(segment.label)
        if pack is None:
            skipped += 1
            continue
        if pack.matrix.shape[1] != embedding.shape[0]:
            raise ValueError(
                f"embedding dimension mismatch for label={segment.label}: "
                f"query={embedding.shape[0]} prototype={pack.matrix.shape[1]}"
            )
        scores = pack.matrix @ np.asarray(embedding, dtype=np.float32)
        order = topk_indices(scores, top_k)
        base = identity_row(segment)
        for rank, index in enumerate(order, start=1):
            ranking_rows.append(
                {
                    **base,
                    "rank": rank,
                    "artist": pack.artists[int(index)],
                    "score": f"{float(scores[index]):.8f}",
                    "n_train": int(pack.num_segments[index]),
                    "num_artist_candidates": int(scores.size),
                }
            )

        best = int(order[0])
        second = int(order[1]) if order.size > 1 else -1
        third = int(order[2]) if order.size > 2 else -1
        second_score = float(scores[second]) if second >= 0 else float("nan")
        prediction_rows.append(
            {
                **base,
                "best_artist": pack.artists[best],
                "best_score": f"{float(scores[best]):.8f}",
                "second_artist": pack.artists[second] if second >= 0 else "",
                "second_score": f"{second_score:.8f}" if second >= 0 else "",
                "third_artist": pack.artists[third] if third >= 0 else "",
                "third_score": f"{float(scores[third]):.8f}" if third >= 0 else "",
                "margin": (
                    f"{float(scores[best] - second_score):.8f}" if second >= 0 else ""
                ),
                "num_artist_candidates": int(scores.size),
            }
        )

    prediction_fields = [
        *IDENTITY_OUTPUT_FIELDS,
        "best_artist",
        "best_score",
        "second_artist",
        "second_score",
        "third_artist",
        "third_score",
        "margin",
        "num_artist_candidates",
    ]
    ranking_fields = [
        *IDENTITY_OUTPUT_FIELDS,
        "rank",
        "artist",
        "score",
        "n_train",
        "num_artist_candidates",
    ]
    write_csv_atomic(
        output_dir / "segment_predictions.csv",
        fields=prediction_fields,
        rows=prediction_rows,
    )
    write_csv_atomic(
        output_dir / "segment_rankings.csv",
        fields=ranking_fields,
        rows=ranking_rows,
    )
    return len(prediction_rows), skipped
