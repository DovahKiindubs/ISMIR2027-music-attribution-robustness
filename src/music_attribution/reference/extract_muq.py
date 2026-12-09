"""Extract MuQ embeddings for Last.fm structural segments.

This is the reference-embedding stage for a MuQ-based attribution scorer.  It
uses the same All-In-One structure JSON convention as the existing MuQ
pipeline and writes a label-indexed cache containing ``*.npy`` embeddings and
matching ``*.meta.csv`` metadata files.

Example::

    python -m music_attribution.reference.extract_muq \
        --artists-dir datasets/LastFM \
        --artists-struct-root outputs/allin1_struct/LastFM \
        --out-dir outputs/lastfm_muq_structure_embeddings

Build reference prototypes and GMMs with the music_attribution.reference
modules, then score frozen queries with music-attribution score-query.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


from music_attribution.config import find_project_root

ROOT = find_project_root()

from music_attribution.reference.muq import (  # noqa: E402
    MuQEmbedder,
    build_artist_label_cache,
    parse_labels,
    resolve_muq_module,
)


def _path(value: str | None, default: Path | None = None) -> Path | None:
    if value:
        return Path(value).expanduser().resolve()
    return default.resolve() if default is not None else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extract 24-kHz MuQ embeddings from Last.fm audio segments "
            "defined by All-In-One structure JSON files."
        )
    )
    parser.add_argument(
        "--artists-dir",
        required=True,
        help="Last.fm/Artists audio root containing files referenced by structure JSON",
    )
    parser.add_argument(
        "--artists-struct-root",
        required=True,
        help="All-In-One JSON root for the Last.fm/Artists corpus",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "outputs" / "lastfm_muq_structure_embeddings"),
        help="Output directory (default: outputs/lastfm_muq_structure_embeddings)",
    )
    parser.add_argument(
        "--artists-metadata-root",
        default=None,
        help="Optional metadata JSON root used to recover artist/track names",
    )
    parser.add_argument(
        "--artists-metadata-field",
        default="",
        help="Metadata artist field (default: auto-detect artist/artists)",
    )
    parser.add_argument(
        "--model",
        default="OpenMuQ/MuQ-large-msd-iter",
        help="MuQ checkpoint (default: OpenMuQ/MuQ-large-msd-iter)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device, e.g. cuda or cpu (default: auto-detect)",
    )
    parser.add_argument(
        "--target-sr",
        type=int,
        default=24_000,
        help="MuQ input sample rate; MuQ requires 24000 (default: 24000)",
    )
    parser.add_argument(
        "--include-labels",
        default="",
        help="Comma-separated structure labels to include (default: all)",
    )
    parser.add_argument(
        "--exclude-labels",
        default="start,end",
        help="Comma-separated labels to exclude (default: start,end)",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Discard an existing cache and extract all segments again",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Number of independent extraction shards (default: 1)",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Zero-based shard index (default: 0)",
    )
    parser.add_argument(
        "--shard-cache-name",
        default="",
        help="Optional shard directory name under <out-dir>/db_label_cache/shards",
    )
    args = parser.parse_args()

    if args.target_sr != 24_000:
        parser.error("MuQ requires --target-sr 24000")
    if args.num_shards < 1:
        parser.error("--num-shards must be >= 1")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, num_shards)")

    artists_dir = _path(args.artists_dir)
    artists_struct_root = _path(args.artists_struct_root)
    out_dir = _path(args.out_dir)
    metadata_root = _path(args.artists_metadata_root)
    assert artists_dir is not None
    assert artists_struct_root is not None
    assert out_dir is not None

    for path, name in (
        (artists_dir, "artists audio"),
        (artists_struct_root, "artists structure"),
    ):
        if not path.is_dir():
            parser.error(f"{name} directory does not exist: {path}")
    if metadata_root is not None and not metadata_root.is_dir():
        parser.error(f"metadata directory does not exist: {metadata_root}")

    resolve_muq_module(ROOT)
    include_labels = parse_labels(args.include_labels)
    exclude_labels = parse_labels(args.exclude_labels)
    cache_dir = out_dir / "db_label_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] MuQ model={args.model}")
    print(f"[info] device={args.device or 'auto'} target_sr={args.target_sr}")
    print(
        f"[info] include_labels={sorted(include_labels) if include_labels else '(all)'} "
        f"exclude_labels={sorted(exclude_labels)}"
    )
    if args.num_shards > 1:
        print(f"[info] shard={args.shard_index + 1}/{args.num_shards}")

    embedder = MuQEmbedder(device=args.device, model_name=args.model)
    build_artist_label_cache(
        embedder=embedder,
        struct_artists_root=artists_struct_root,
        artists_audio_root=artists_dir,
        cache_dir=cache_dir,
        include_labels=include_labels,
        exclude_labels=exclude_labels,
        target_sr=args.target_sr,
        rebuild_cache=args.rebuild_cache,
        artists_metadata_root=metadata_root,
        artists_metadata_field=args.artists_metadata_field,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        shard_cache_name=args.shard_cache_name,
    )
    print(f"[done] MuQ Last.fm cache: {cache_dir}")
    if args.num_shards > 1:
        print(
            "[next] After all shards finish, merge with "
            "merge_artist_label_cache_shards() or the existing MuQ pipeline."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
