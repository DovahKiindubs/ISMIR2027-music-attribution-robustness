from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


from music_attribution.config import find_project_root

ROOT = find_project_root()

from music_attribution.reference.muq import (  # noqa: E402
    LabelCacheChunk,
    merge_artist_label_cache_shards,
    normalize_rows,
    parse_labels,
    read_artist_label_cache_index,
    safe_stem,
)


PROTO_INDEX_FIELDS = ["label", "emb_path", "artists_path", "num_artists"]
PROTO_ARTIST_FIELDS = ["artist_idx", "artist", "num_segments"]


def load_db_cache(cache_dir: Path, allow_shards: bool) -> dict[str, list[LabelCacheChunk]]:
    label_to_cache = read_artist_label_cache_index(cache_dir)
    if label_to_cache:
        return label_to_cache
    shard_root = cache_dir / "shards"
    if allow_shards and shard_root.exists():
        print(f"[info] no top-level index.csv; merging shards under {shard_root}")
        return merge_artist_label_cache_shards(cache_dir)
    raise FileNotFoundError(
        f"db cache not found or empty at {cache_dir} "
        "(index.csv missing; pass --allow-shards to merge shard directories)"
    )


def build_prototypes_for_label(
    chunks: list[LabelCacheChunk],
    min_segments_per_artist: int,
) -> tuple[np.ndarray, list[tuple[str, int]]] | None:
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for chunk in chunks:
        arr = np.load(chunk.emb_path, mmap_mode="r")
        with chunk.meta_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if arr.shape[0] != len(rows):
            raise RuntimeError(
                f"Cache mismatch: embeddings={arr.shape[0]} metadata={len(rows)} "
                f"for {chunk.emb_path}"
            )
        for i, row in enumerate(rows):
            artist = (row.get("artist") or "").strip()
            if not artist:
                continue
            vec = np.asarray(arr[i], dtype=np.float64)
            prev = sums.get(artist)
            if prev is None:
                sums[artist] = vec.copy()
            else:
                prev += vec
            counts[artist] = counts.get(artist, 0) + 1

    kept = [
        (artist, counts[artist])
        for artist in sums
        if counts[artist] >= min_segments_per_artist
    ]
    if not kept:
        return None

    kept.sort(key=lambda x: (-x[1], x[0]))
    means = np.stack(
        [sums[a] / float(counts[a]) for a, _ in kept], axis=0
    ).astype(np.float64, copy=False)
    mat = normalize_rows(means).astype(np.float32, copy=False)
    return mat, kept


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Average artist-label segment embeddings from an existing db_label_cache "
            "into per-(artist, label) prototype vectors."
        )
    )
    parser.add_argument(
        "--db-cache-dir",
        required=True,
        help="Existing db_label_cache directory (output of build_artist_label_cache)",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for the prototype cache",
    )
    parser.add_argument(
        "--allow-shards",
        action="store_true",
        help="If index.csv missing, merge shards under <db-cache-dir>/shards first",
    )
    parser.add_argument(
        "--include-labels",
        default="",
        help="Comma-separated labels to include (default: all present in db cache)",
    )
    parser.add_argument(
        "--exclude-labels",
        default="",
        help="Comma-separated labels to exclude",
    )
    parser.add_argument(
        "--min-segments-per-artist",
        type=int,
        default=1,
        help="Drop (artist, label) prototypes with fewer than this many source segments",
    )
    args = parser.parse_args()

    db_cache_dir = Path(args.db_cache_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    include_labels = parse_labels(args.include_labels)
    exclude_labels = parse_labels(args.exclude_labels)

    if not db_cache_dir.exists():
        raise FileNotFoundError(f"db cache dir not found: {db_cache_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    label_to_cache = load_db_cache(db_cache_dir, allow_shards=args.allow_shards)
    print(f"[info] loaded db cache labels={len(label_to_cache)} from {db_cache_dir}")
    print(f"[info] min_segments_per_artist={args.min_segments_per_artist}")

    index_rows: list[dict[str, str]] = []
    total_artists = 0
    skipped_labels = 0
    for label in sorted(label_to_cache.keys()):
        if include_labels and label not in include_labels:
            continue
        if label in exclude_labels:
            continue

        result = build_prototypes_for_label(
            label_to_cache[label],
            min_segments_per_artist=args.min_segments_per_artist,
        )
        if result is None:
            skipped_labels += 1
            print(f"[warn] label={label} skipped (no qualifying artists)")
            continue
        mat, kept = result

        stem = safe_stem(label)
        emb_path = out_dir / f"{stem}.proto.npy"
        artists_path = out_dir / f"{stem}.artists.csv"
        np.save(emb_path, mat)
        with artists_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=PROTO_ARTIST_FIELDS)
            writer.writeheader()
            for i, (artist, n) in enumerate(kept):
                writer.writerow(
                    {"artist_idx": i, "artist": artist, "num_segments": n}
                )

        index_rows.append(
            {
                "label": label,
                "emb_path": emb_path.name,
                "artists_path": artists_path.name,
                "num_artists": str(mat.shape[0]),
            }
        )
        total_artists += int(mat.shape[0])
        print(
            f"[info] label={label} artists={mat.shape[0]} dim={mat.shape[1]} "
            f"segments_sum={sum(n for _, n in kept)}"
        )

    index_csv = out_dir / "index.csv"
    with index_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PROTO_INDEX_FIELDS)
        writer.writeheader()
        for row in index_rows:
            writer.writerow(row)

    print(
        f"[done] prototype cache written to {out_dir} "
        f"labels={len(index_rows)} artists_total={total_artists} "
        f"skipped_labels={skipped_labels}"
    )


if __name__ == "__main__":
    main()
