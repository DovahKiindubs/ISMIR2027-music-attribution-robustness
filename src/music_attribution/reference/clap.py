from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import librosa
import numpy as np
import torch

from music_attribution.reference.muq import (
    ArtistSegmentMeta,
    MIN_SAFE_SAMPLES,
    Prediction,
    build_artist_label_cache,
    load_label_segment_db,
    merge_artist_label_cache_shards,
    load_structure_segments,
    parse_labels,
    rank_segment_matches,
    read_artist_label_cache_index,
    resolve_audio_for_json,
    shard_paths,
    write_topk_matches_csv,
    write_predictions_csv,
    write_summary_csv,
    normalize_rows,
)


def resolve_clap_module(root: Path) -> None:
    clap_src = root / "embedding" / "CLAP" / "src"
    if clap_src.exists():
        sys.path.insert(0, str(clap_src))


class CLAPEmbedder:
    def __init__(self, device: str | None, unsafe_weights: bool) -> None:
        if not hasattr(np.random, "integers"):
            np.random.integers = np.random.randint  # type: ignore[attr-defined]

        import laion_clap  # type: ignore

        numpy_scalars: list[object] = []
        try:
            numpy_scalars.append(np._core.multiarray.scalar)  # type: ignore[attr-defined]
        except Exception:
            pass
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=DeprecationWarning, message=r".*numpy.core.*"
            )
            try:
                numpy_scalars.append(np.core.multiarray.scalar)  # type: ignore[attr-defined]
            except Exception:
                pass

        if unsafe_weights:
            original_torch_load = torch.load

            def torch_load_unsafe(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original_torch_load(*args, **kwargs)

            torch.load = torch_load_unsafe  # type: ignore[assignment]

        self.model = laion_clap.CLAP_Module(enable_fusion=False, device=device)
        if numpy_scalars:
            try:
                with torch.serialization.safe_globals(numpy_scalars):
                    self.model.load_ckpt()
            except Exception:
                torch.serialization.add_safe_globals(numpy_scalars)
                self.model.load_ckpt()
        else:
            self.model.load_ckpt()

    def embed_waveform(self, wav: np.ndarray) -> np.ndarray:
        arr = wav.reshape(-1).astype(np.float32, copy=False)
        if arr.size < MIN_SAFE_SAMPLES:
            arr = np.pad(arr, (0, MIN_SAFE_SAMPLES - arr.size), mode="constant")
        emb = self.model.get_audio_embedding_from_data(x=[arr], use_tensor=False)
        if not isinstance(emb, np.ndarray):
            emb = np.asarray(emb)
        if emb.ndim == 2 and emb.shape[0] >= 1:
            return emb[0].astype(np.float32, copy=False)
        return emb.reshape(-1).astype(np.float32, copy=False)


def run_ai_query(
    *,
    embedder: CLAPEmbedder,
    ai_dir: Path,
    struct_ai_root: Path,
    out_dir: Path,
    label_segment_db: dict[str, list[tuple[np.ndarray, list[ArtistSegmentMeta]]]],
    include_labels: set[str],
    exclude_labels: set[str],
    ai_groups_filter: set[str],
    target_sr: int,
    top_k_matches: int,
    num_shards: int,
    shard_index: int,
    shard_output_name: str,
) -> None:
    all_ai_json_files = sorted(struct_ai_root.rglob("*.json"))
    ai_json_files = shard_paths(all_ai_json_files, num_shards, shard_index)
    if num_shards > 1:
        print(
            f"[info] AI structure json files: {len(ai_json_files)} "
            f"(shard {shard_index + 1}/{num_shards}, total={len(all_ai_json_files)})"
        )
    else:
        print(f"[info] AI structure json files: {len(ai_json_files)}")

    all_preds: list[Prediction] = []
    topk_rows: list[dict[str, object]] = []
    processed_tracks = 0
    processed_segments = 0
    skipped_tracks = 0
    skipped_segments = 0

    for t, struct_json in enumerate(ai_json_files, start=1):
        rel = struct_json.relative_to(struct_ai_root)
        if len(rel.parts) < 2:
            skipped_tracks += 1
            continue
        ai_group = rel.parts[0]
        if ai_groups_filter and ai_group.lower() not in ai_groups_filter:
            continue
        ai_track = struct_json.stem
        audio_path = resolve_audio_for_json(struct_json, struct_ai_root, ai_dir)
        if audio_path is None:
            skipped_tracks += 1
            if skipped_tracks <= 20:
                print(f"[warn] missing AI audio for {struct_json}")
            continue

        segments = load_structure_segments(
            struct_json, include_labels=include_labels, exclude_labels=exclude_labels
        )
        if not segments:
            skipped_tracks += 1
            continue

        wav, _ = librosa.load(audio_path, sr=target_sr, mono=True)
        if wav.size == 0:
            skipped_tracks += 1
            continue

        track_preds: list[Prediction] = []
        for seg in segments:
            start = max(0, int(round(seg.start_sec * target_sr)))
            end = min(wav.shape[0], int(round(seg.end_sec * target_sr)))
            if end <= start:
                skipped_segments += 1
                continue
            piece = wav[start:end]
            if piece.size == 0:
                skipped_segments += 1
                continue
            try:
                emb = embedder.embed_waveform(piece).astype(np.float64, copy=False)
            except Exception as exc:
                skipped_segments += 1
                if skipped_segments <= 20:
                    print(
                        f"[warn] AI segment embedding failed: group={ai_group} file={audio_path.name} "
                        f"label={seg.label} err={exc}"
                    )
                continue
            emb = normalize_rows(emb.reshape(1, -1))[0]
            ranked_matches, n_cands = rank_segment_matches(
                emb=emb,
                label=seg.label,
                label_segment_db=label_segment_db,
                top_k=max(1, int(top_k_matches)),
            )
            for rank, (meta, score) in enumerate(ranked_matches, start=1):
                topk_rows.append(
                    {
                        "ai_group": ai_group,
                        "ai_track": ai_track,
                        "segment_idx": seg.idx,
                        "label": seg.label,
                        "start_sec": f"{seg.start_sec:.4f}",
                        "end_sec": f"{seg.end_sec:.4f}",
                        "rank": rank,
                        "artist": meta.artist,
                        "track": meta.track,
                        "audio_relpath": meta.audio_relpath,
                        "match_segment_idx": meta.segment_idx,
                        "match_start_sec": f"{meta.start_sec:.4f}",
                        "match_end_sec": f"{meta.end_sec:.4f}",
                        "score": f"{score:.6f}",
                        "num_label_candidates": n_cands,
                    }
                )

            best_meta: ArtistSegmentMeta | None = None
            second_meta: ArtistSegmentMeta | None = None
            third_meta: ArtistSegmentMeta | None = None
            best_score = float("nan")
            second_score = float("nan")
            third_score = float("nan")
            if len(ranked_matches) >= 1:
                best_meta, best_score = ranked_matches[0]
            if len(ranked_matches) >= 2:
                second_meta, second_score = ranked_matches[1]
            if len(ranked_matches) >= 3:
                third_meta, third_score = ranked_matches[2]

            if best_meta is None:
                best_artist = "NO_MATCH_LABEL"
                best_track = ""
                best_audio_relpath = ""
                best_match_segment_idx = -1
                best_match_start_sec = float("nan")
                best_match_end_sec = float("nan")
            else:
                best_artist = best_meta.artist
                best_track = best_meta.track
                best_audio_relpath = best_meta.audio_relpath
                best_match_segment_idx = best_meta.segment_idx
                best_match_start_sec = best_meta.start_sec
                best_match_end_sec = best_meta.end_sec

            if second_meta is None:
                second_artist = "NO_MATCH_LABEL"
                second_track = ""
                second_audio_relpath = ""
                second_match_segment_idx = -1
                second_match_start_sec = float("nan")
                second_match_end_sec = float("nan")
            else:
                second_artist = second_meta.artist
                second_track = second_meta.track
                second_audio_relpath = second_meta.audio_relpath
                second_match_segment_idx = second_meta.segment_idx
                second_match_start_sec = second_meta.start_sec
                second_match_end_sec = second_meta.end_sec

            if third_meta is None:
                third_artist = "NO_MATCH_LABEL"
                third_track = ""
                third_audio_relpath = ""
                third_match_segment_idx = -1
                third_match_start_sec = float("nan")
                third_match_end_sec = float("nan")
            else:
                third_artist = third_meta.artist
                third_track = third_meta.track
                third_audio_relpath = third_meta.audio_relpath
                third_match_segment_idx = third_meta.segment_idx
                third_match_start_sec = third_meta.start_sec
                third_match_end_sec = third_meta.end_sec

            pred = Prediction(
                ai_group=ai_group,
                ai_track=ai_track,
                segment_idx=seg.idx,
                label=seg.label,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                duration_sec=seg.end_sec - seg.start_sec,
                best_artist=best_artist,
                best_track=best_track,
                best_audio_relpath=best_audio_relpath,
                best_match_segment_idx=best_match_segment_idx,
                best_match_start_sec=best_match_start_sec,
                best_match_end_sec=best_match_end_sec,
                best_score=best_score,
                second_artist=second_artist,
                second_track=second_track,
                second_audio_relpath=second_audio_relpath,
                second_match_segment_idx=second_match_segment_idx,
                second_match_start_sec=second_match_start_sec,
                second_match_end_sec=second_match_end_sec,
                second_score=second_score,
                third_artist=third_artist,
                third_track=third_track,
                third_audio_relpath=third_audio_relpath,
                third_match_segment_idx=third_match_segment_idx,
                third_match_start_sec=third_match_start_sec,
                third_match_end_sec=third_match_end_sec,
                third_score=third_score,
                margin=(best_score - second_score)
                if np.isfinite(best_score) and np.isfinite(second_score)
                else float("nan"),
                num_label_candidates=n_cands,
            )
            track_preds.append(pred)
            all_preds.append(pred)

        if track_preds:
            processed_tracks += 1
            processed_segments += len(track_preds)

        if t % 20 == 0:
            print(
                f"[progress] AI json {t}/{len(ai_json_files)} "
                f"processed_tracks={processed_tracks} segments={processed_segments}"
            )

    if num_shards > 1 or shard_output_name:
        shard_name = shard_output_name or f"shard_{shard_index:02d}_of_{num_shards:02d}"
        out_base = out_dir / "query_shards" / shard_name
    else:
        out_base = out_dir

    pred_csv = out_base / "segment_label_artist_predictions.csv"
    topk_csv = out_base / "segment_label_artist_topk_matches.csv"
    summary_csv = out_base / "track_label_artist_summary.csv"
    write_predictions_csv(all_preds, pred_csv)
    write_topk_matches_csv(topk_rows, topk_csv)
    write_summary_csv(all_preds, summary_csv)

    print(f"[done] predictions csv: {pred_csv}")
    print(f"[done] top-k matches csv: {topk_csv}")
    print(f"[done] summary csv: {summary_csv}")
    print(
        f"[done] processed_tracks={processed_tracks}, processed_segments={processed_segments}, "
        f"skipped_tracks={skipped_tracks}, skipped_segments={skipped_segments}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Use allin1 structure JSON to cut sections, then compare AI_gen vs Artists with CLAP "
            "using label-constrained cosine matching (intro->intro, chorus->chorus, etc)."
        )
    )
    parser.add_argument("--ai-dir", default=None, help="AI_gen audio root (default: datasets/AI_gen)")
    parser.add_argument(
        "--artists-dir", default=None, help="Artists audio root (default: datasets/Artists)"
    )
    parser.add_argument(
        "--ai-struct-root",
        default=None,
        help="AI structure root (default: <struct-dir>/AI_gen)",
    )
    parser.add_argument(
        "--artists-struct-root",
        default=None,
        help="Artists structure root (default: <struct-dir>/Artists)",
    )
    parser.add_argument(
        "--artists-metadata-root",
        default=None,
        help="Optional metadata root for flat Artists datasets, e.g. lastfm metadata/",
    )
    parser.add_argument(
        "--artists-metadata-field",
        default="",
        help="Artist field in metadata JSON (default: auto-detect artist/artists)",
    )
    parser.add_argument(
        "--struct-dir",
        default=None,
        help="allin1 structure root containing AI_gen/Artists (default: outputs/allin1_struct)",
    )
    parser.add_argument("--out-dir", default=None, help="Output directory")
    parser.add_argument(
        "--db-cache-dir",
        default=None,
        help="Override db cache directory (default: <out-dir>/db_label_cache)",
    )
    parser.add_argument(
        "--mode",
        default="all",
        choices=["all", "build-db", "merge-db", "query-ai"],
        help="Run full pipeline, only build db cache, merge shard caches, or only query AI",
    )
    parser.add_argument("--device", default=None, help="Torch device")
    parser.add_argument(
        "--target-sr", type=int, default=48000, help="Resample rate for CLAP (default: 48k)"
    )
    parser.add_argument(
        "--include-labels",
        default="",
        help="Comma-separated labels to include (default: include all except excluded)",
    )
    parser.add_argument(
        "--exclude-labels",
        default="start,end",
        help="Comma-separated labels to exclude (default: start,end)",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Rebuild Artists label cache even if cache files already exist",
    )
    parser.add_argument(
        "--ai-groups",
        default="",
        help="Comma-separated AI_gen subfolders to run, e.g. 'Linkin Park,Daft Punk' (default: all)",
    )
    parser.add_argument(
        "--top-k-matches",
        type=int,
        default=20,
        help="Number of top matching Artists segments to save per AI segment (default: 20)",
    )
    parser.add_argument(
        "--unsafe-weights",
        action="store_true",
        help=(
            "Force torch.load(weights_only=False). Use only if you trust the checkpoint source."
        ),
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of shards for db/query work splitting (default: 1)",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="0-based shard index for db/query work splitting (default: 0)",
    )
    parser.add_argument(
        "--shard-cache-name",
        default="",
        help="Optional shard cache directory name under db_label_cache/shards/",
    )
    args = parser.parse_args()

    from music_attribution.config import find_project_root

    root = find_project_root()
    resolve_clap_module(root)

    if args.mode == "all" and (args.num_shards != 1 or args.shard_index != 0 or args.shard_cache_name):
        raise ValueError("--mode all only supports the default single-shard settings")

    ai_dir = Path(args.ai_dir).expanduser().resolve() if args.ai_dir else root / "datasets" / "AI_gen"
    artists_dir = (
        Path(args.artists_dir).expanduser().resolve()
        if args.artists_dir
        else root / "datasets" / "Artists"
    )
    struct_dir = (
        Path(args.struct_dir).expanduser().resolve()
        if args.struct_dir
        else root / "outputs" / "allin1_struct"
    )
    struct_ai_root = (
        Path(args.ai_struct_root).expanduser().resolve()
        if args.ai_struct_root
        else struct_dir / "AI_gen"
    )
    struct_artists_root = (
        Path(args.artists_struct_root).expanduser().resolve()
        if args.artists_struct_root
        else struct_dir / "Artists"
    )
    artists_metadata_root = (
        Path(args.artists_metadata_root).expanduser().resolve()
        if args.artists_metadata_root
        else None
    )
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else root / "outputs" / "ai_gen_vs_artists_clap_structure_label"
    )
    cache_dir = (
        Path(args.db_cache_dir).expanduser().resolve()
        if args.db_cache_dir
        else out_dir / "db_label_cache"
    )

    include_labels = parse_labels(args.include_labels)
    exclude_labels = parse_labels(args.exclude_labels)
    ai_groups_filter = parse_labels(args.ai_groups)
    print(f"[info] mode={args.mode}")
    print(f"[info] include_labels={sorted(include_labels) if include_labels else '(all)'}")
    print(f"[info] exclude_labels={sorted(exclude_labels)}")
    if ai_groups_filter:
        print(f"[info] ai_groups_filter={sorted(ai_groups_filter)}")
    if args.num_shards > 1:
        print(
            f"[info] shard={args.shard_index + 1}/{args.num_shards} "
            f"name={args.shard_cache_name or '(default)'}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in {"all", "build-db"}:
        for p, name in [
            (artists_dir, "Artists audio"),
            (struct_artists_root, "Artists structure"),
        ]:
            if not p.exists():
                raise FileNotFoundError(f"{name} directory not found: {p}")
        if artists_metadata_root is not None and not artists_metadata_root.exists():
            raise FileNotFoundError(f"Artists metadata directory not found: {artists_metadata_root}")

        embedder = CLAPEmbedder(args.device, args.unsafe_weights)
        label_to_cache = build_artist_label_cache(
            embedder=embedder,
            struct_artists_root=struct_artists_root,
            artists_audio_root=artists_dir,
            cache_dir=cache_dir,
            include_labels=include_labels,
            exclude_labels=exclude_labels,
            target_sr=args.target_sr,
            rebuild_cache=args.rebuild_cache,
            artists_metadata_root=artists_metadata_root,
            artists_metadata_field=args.artists_metadata_field,
            num_shards=args.num_shards,
            shard_index=args.shard_index,
            shard_cache_name=args.shard_cache_name,
        )
        if args.mode == "build-db":
            print(f"[done] build-db labels={len(label_to_cache)}")
            return
    elif args.mode == "merge-db":
        label_to_cache = merge_artist_label_cache_shards(cache_dir)
        print(f"[done] merge-db labels={len(label_to_cache)}")
        return

    if args.mode in {"all", "query-ai"}:
        for p, name in [
            (ai_dir, "AI_gen audio"),
            (struct_ai_root, "AI_gen structure"),
        ]:
            if not p.exists():
                raise FileNotFoundError(f"{name} directory not found: {p}")

        if args.mode == "query-ai":
            label_to_cache = read_artist_label_cache_index(cache_dir)
            if not label_to_cache:
                raise FileNotFoundError(f"db cache not found or empty: {cache_dir}")
            embedder = CLAPEmbedder(args.device, args.unsafe_weights)

        label_segment_db = load_label_segment_db(label_to_cache)
        print(
            f"[info] loaded db labels={len(label_segment_db)} "
            f"segments={sum(chunk[0].shape[0] for items in label_segment_db.values() for chunk in items)}"
        )
        run_ai_query(
            embedder=embedder,
            ai_dir=ai_dir,
            struct_ai_root=struct_ai_root,
            out_dir=out_dir,
            label_segment_db=label_segment_db,
            include_labels=include_labels,
            exclude_labels=exclude_labels,
            ai_groups_filter=ai_groups_filter,
            target_sr=args.target_sr,
            top_k_matches=args.top_k_matches,
            num_shards=args.num_shards if args.mode == "query-ai" else 1,
            shard_index=args.shard_index if args.mode == "query-ai" else 0,
            shard_output_name=args.shard_cache_name if args.mode == "query-ai" else "",
        )
        return


if __name__ == "__main__":
    main()
