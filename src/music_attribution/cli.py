from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from music_attribution.config import ExperimentPaths
from music_attribution.data.query_cache import load_query_cache, sha256_file


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _add_shared_paths(parser: argparse.ArgumentParser, paths: ExperimentPaths) -> None:
    parser.add_argument("--query-cache", type=_path, default=paths.query_cache)


def _write_run_metadata(output_dir: Path, values: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run.json").write_text(
        json.dumps(values, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _git_commit(project_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def command_extract(args: argparse.Namespace) -> None:
    from music_attribution.extract import extract_query_embeddings

    if args.encoder == "clap":
        from music_attribution.encoders.clap import CLAPAudioEncoder

        encoder = CLAPAudioEncoder(
            project_root=args.project_root,
            device=args.device,
            unsafe_weights=args.unsafe_weights,
        )
        target_sample_rate = args.target_sample_rate or 48_000
    else:
        from music_attribution.encoders.muq import MuQAudioEncoder

        target_sample_rate = args.target_sample_rate or 48_000
        encoder = MuQAudioEncoder(
            project_root=args.project_root,
            device=args.device,
            model_name=args.muq_model,
            revision=args.muq_revision,
            input_sample_rate=target_sample_rate,
        )
    tracks, segments = extract_query_embeddings(
        encoder=encoder,
        audio_root=args.audio_root,
        structure_root=args.structure_root,
        identity_index=args.identity_index,
        output_dir=args.query_cache,
        target_sample_rate=target_sample_rate,
        crop_seed=args.crop_seed,
        include_labels=args.include_labels,
        exclude_labels=args.exclude_labels,
        overwrite=args.overwrite,
        git_commit=_git_commit(args.project_root),
        max_tracks=args.max_tracks,
    )
    print(
        f"[done] query cache={args.query_cache} tracks={tracks} segments={segments}",
        flush=True,
    )


def command_score(args: argparse.Namespace) -> None:
    cache = load_query_cache(args.query_cache, verify_hashes=not args.skip_hash_check)
    output_dir = args.output_dir
    if args.scorer == "proto":
        from music_attribution.scorers.prototype import score_prototypes

        scored, skipped = score_prototypes(
            cache,
            args.reference_cache,
            output_dir,
            top_k=args.top_k,
        )
        scorer_metadata: dict[str, object] = {"scorer": "prototype"}
    else:
        from music_attribution.scorers.gmm import score_gmms

        scored, skipped, covariance_type = score_gmms(
            cache,
            args.reference_cache,
            output_dir,
            top_k=args.top_k,
            posterior_temperature=args.posterior_temperature,
        )
        scorer_metadata = {
            "scorer": "gmm",
            "covariance_type": covariance_type,
            "posterior_temperature": args.posterior_temperature,
        }

    if cache.metadata.get("encoder") == "muq":
        from music_attribution.data.provenance import query_provenance

        scorer_metadata["query_provenance"] = query_provenance(
            cache.metadata, sha256_file(args.query_cache / "metadata.json")
        )
        scorer_metadata["predictions_sha256"] = sha256_file(output_dir / "segment_predictions.csv")
        scorer_metadata["rankings_sha256"] = sha256_file(output_dir / "segment_rankings.csv")

    _write_run_metadata(
        output_dir,
        {
            **scorer_metadata,
            "query_cache": str(args.query_cache),
            "query_metadata_sha256": sha256_file(args.query_cache / "metadata.json"),
            "reference_cache": str(args.reference_cache),
            "reference_index_sha256": sha256_file(args.reference_cache / "index.csv"),
            "top_k": args.top_k,
            "scored_segments": scored,
            "skipped_segments": skipped,
            "git_commit": _git_commit(ExperimentPaths.discover().root),
        },
    )
    print(
        f"[done] scorer={args.scorer} output={output_dir} "
        f"scored={scored} skipped={skipped}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    paths = ExperimentPaths.discover()
    parser = argparse.ArgumentParser(prog="music-attribution")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser(
        "extract-query",
        help="extract one frozen query embedding matrix for AI_gen segments",
    )
    extract.add_argument("--project-root", type=_path, default=paths.root)
    extract.add_argument("--audio-root", type=_path, default=paths.query_audio)
    extract.add_argument("--structure-root", type=_path, default=paths.query_structures)
    extract.add_argument("--identity-index", type=_path, default=paths.identity_index)
    _add_shared_paths(extract, paths)
    extract.add_argument("--encoder", choices=("clap", "muq"), default="clap")
    extract.add_argument("--device", default="cuda")
    extract.add_argument(
        "--target-sample-rate",
        type=int,
        default=None,
        help="waveform/FIR sample rate (default: 48000 for both encoders)",
    )
    extract.add_argument("--crop-seed", type=int, default=0)
    extract.add_argument("--include-labels", default="")
    extract.add_argument("--exclude-labels", default="start,end")
    extract.add_argument("--unsafe-weights", action="store_true")
    extract.add_argument("--muq-model", default="OpenMuQ/MuQ-large-msd-iter")
    extract.add_argument("--muq-revision", default=None)
    extract.add_argument("--overwrite", action="store_true")
    extract.add_argument(
        "--max-tracks",
        type=int,
        default=0,
        help="process only the first N tracks for a smoke test (0 means all)",
    )
    extract.set_defaults(func=command_extract)

    score = subparsers.add_parser(
        "score-query",
        help="score a frozen query embedding cache with a reference model",
    )
    _add_shared_paths(score, paths)
    score.add_argument("--scorer", choices=("proto", "gmm"), required=True)
    score.add_argument("--reference-cache", type=_path, required=True)
    score.add_argument("--output-dir", type=_path, required=True)
    score.add_argument("--top-k", type=int, default=500)
    score.add_argument("--posterior-temperature", type=float, default=10.0)
    score.add_argument("--skip-hash-check", action="store_true")
    score.set_defaults(func=command_score)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
