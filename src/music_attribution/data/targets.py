#!/usr/bin/env python3
"""Build a frozen encoder-local, scorer-local target manifest.

The three clean scorers must use the same query segments, but each scorer selects
targets from its own ranking.  One deterministic near target (raw rank 2--10) and
one far target (raw rank 100--500) are emitted per scorer and segment.  A stable
SHA-256 hash spreads choices across each rank interval without depending on Python's
random-number implementation.  Cross-scorer ranks are recorded when the selected
artist appears in the other scorer's saved top-K list.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from music_attribution.data.provenance import FIELDS, query_provenance


SCORERS = ("proto", "gmm_diag", "gmm_full")
IDENTITY_FIELDS = (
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
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scorer_directories(encoder: str) -> dict[str, str]:
    normalized = encoder.strip().lower()
    if normalized not in {"clap", "muq"}:
        raise ValueError(f"unsupported encoder: {encoder!r}")
    return {scorer: f"{normalized}_{scorer}" for scorer in SCORERS}


def _validate_identity(rows_by_scorer: dict[str, list[dict[str, str]]]) -> list[str]:
    reference = rows_by_scorer[SCORERS[0]]
    if not reference:
        raise ValueError("clean predictions are empty")
    ids = [row["segment_id"] for row in reference]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate segment_id in proto predictions")
    for scorer, rows in rows_by_scorer.items():
        scorer_ids = [row["segment_id"] for row in rows]
        if scorer_ids != ids:
            raise ValueError(
                f"segment identity/order mismatch for {scorer}: "
                "all scorers must contain the same segments in the same order"
            )
        for row in rows:
            for field in IDENTITY_FIELDS:
                # The detailed check is performed below against proto by segment.
                if field not in row:
                    raise ValueError(f"{scorer} predictions missing field {field}")
    for scorer, rows in rows_by_scorer.items():
        if scorer == SCORERS[0]:
            continue
        for left, right in zip(reference, rows):
            for field in IDENTITY_FIELDS:
                if left.get(field, "") != right.get(field, ""):
                    raise ValueError(
                        f"identity mismatch scorer={scorer} segment={left['segment_id']} "
                        f"field={field}"
                    )
    return ids


def _ranking_maps(
    rows: Iterable[dict[str, str]],
) -> tuple[dict[str, dict[str, tuple[int, float, int]]], dict[str, set[str]]]:
    """Return segment -> artist -> (rank, score, n_train) and candidate sets."""
    result: dict[str, dict[str, tuple[int, float, int]]] = defaultdict(dict)
    for row in rows:
        segment_id = row["segment_id"]
        artist = row["artist"]
        rank = int(row["rank"])
        score_key = "score" if "score" in row else "loglik"
        score = float(row[score_key])
        n_train = int(row.get("n_train", "0"))
        if artist in result[segment_id]:
            raise ValueError(f"duplicate artist in ranking: {segment_id} / {artist}")
        result[segment_id][artist] = (rank, score, n_train)
    return result, {sid: set(artists) for sid, artists in result.items()}


def build_manifest(
    *,
    clean_root: Path,
    output_path: Path,
    summary_path: Path,
    near_min: int = 2,
    near_max: int = 10,
    far_min: int = 100,
    far_max: int = 500,
    selection_seed: str = "E02-v1",
    encoder: str = "clap",
    target_classes: tuple[str, ...] = ("near", "far"),
) -> dict[str, object]:
    encoder = encoder.strip().lower()
    invalid_classes = set(target_classes) - {"near", "far"}
    if not target_classes or invalid_classes:
        raise ValueError(f"invalid target classes: {target_classes!r}")
    scorer_directories = _scorer_directories(encoder)
    frozen = None
    prediction_rows: dict[str, list[dict[str, str]]] = {}
    ranking_rows: dict[str, list[dict[str, str]]] = {}
    for scorer in SCORERS:
        directory = clean_root / scorer_directories[scorer]
        prediction_rows[scorer] = _read_csv(directory / "segment_predictions.csv")
        ranking_rows[scorer] = _read_csv(directory / "segment_rankings.csv")
        if encoder == "muq":
            run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
            provenance = run.get("query_provenance", {})
            current = query_provenance(provenance, run.get("query_metadata_sha256", ""))
            for key, filename in (("predictions_sha256", "segment_predictions.csv"),
                                  ("rankings_sha256", "segment_rankings.csv")):
                if run.get(key) != _sha256(directory / filename):
                    raise ValueError(f"MuQ clean output hash mismatch: {directory / filename}")
            if frozen is not None and frozen != current:
                raise ValueError("MuQ scorers must share the same frozen query provenance")
            frozen = current

    segment_ids = _validate_identity(prediction_rows)
    predictions = {
        scorer: {row["segment_id"]: row for row in rows}
        for scorer, rows in prediction_rows.items()
    }
    rankings = {}
    for scorer in SCORERS:
        rankings[scorer], _ = _ranking_maps(ranking_rows[scorer])
        if set(rankings[scorer]) != set(segment_ids):
            raise ValueError(f"ranking segment set mismatch for {scorer}")

    output_fields = [
        *IDENTITY_FIELDS,
        *(FIELDS if encoder == "muq" else ()),
        "target_scorer",
        "target_class",
        "target_artist",
        "eligibility",
        "exclusion_reason",
        "candidate_count",
        "selection_index",
        "target_clean_rank",
        "target_clean_score",
        "target_to_leader_margin",
        "target_n_train",
        "proto_clean_rank",
        "proto_target_score",
        "proto_top1_artist",
        "proto_top1_score",
        "proto_clean_margin",
        "proto_n_train",
        "gmm_diag_clean_rank",
        "gmm_diag_target_score",
        "gmm_diag_top1_artist",
        "gmm_diag_top1_score",
        "gmm_diag_clean_margin",
        "gmm_diag_n_train",
        "gmm_full_clean_rank",
        "gmm_full_target_score",
        "gmm_full_top1_artist",
        "gmm_full_top1_score",
        "gmm_full_clean_margin",
        "gmm_full_n_train",
    ]
    manifest_rows: list[dict[str, object]] = []
    summary: dict[str, dict[str, dict[str, int]]] = {
        scorer: {
            target_class: {"total": 0, "eligible": 0, "excluded": 0}
            for target_class in target_classes
        }
        for scorer in SCORERS
    }
    exclusion_counts: dict[str, dict[str, dict[str, int]]] = {
        scorer: {target_class: defaultdict(int) for target_class in target_classes}
        for scorer in SCORERS
    }

    for segment_id in segment_ids:
        base = {field: predictions["proto"][segment_id][field] for field in IDENTITY_FIELDS}
        for target_scorer in SCORERS:
            scorer_ranking = rankings[target_scorer][segment_id]
            ranges = {
                "near": (near_min, near_max),
                "far": (far_min, far_max),
            }
            for target_class in target_classes:
                lo, hi = ranges[target_class]
                summary[target_scorer][target_class]["total"] += 1
                candidates = sorted(
                    (
                        (rank, artist, score, n_train)
                        for artist, (rank, score, n_train) in scorer_ranking.items()
                        if lo <= rank <= hi
                    ),
                    key=lambda item: (item[0], item[1]),
                )
                if candidates:
                    digest = hashlib.sha256(
                        f"{selection_seed}\0{target_scorer}\0{target_class}\0{segment_id}".encode("utf-8")
                    ).digest()
                    selection_index = int.from_bytes(digest[:8], "big") % len(candidates)
                    target_rank, target_artist, target_score, target_n_train = candidates[selection_index]
                    eligibility = "eligible"
                    exclusion_reason = ""
                    summary[target_scorer][target_class]["eligible"] += 1
                else:
                    selection_index = ""
                    target_rank = ""
                    target_artist = ""
                    target_score = ""
                    target_n_train = ""
                    eligibility = "excluded"
                    exclusion_reason = f"no_{target_scorer}_rank_{lo}_{hi}"
                    summary[target_scorer][target_class]["excluded"] += 1
                    exclusion_counts[target_scorer][target_class][exclusion_reason] += 1

                row: dict[str, object] = {
                    **base,
                    **(frozen or {}),
                    "target_scorer": target_scorer,
                    "target_class": target_class,
                    "target_artist": target_artist,
                    "eligibility": eligibility,
                    "exclusion_reason": exclusion_reason,
                    "candidate_count": len(candidates),
                    "selection_index": selection_index,
                    "target_clean_rank": target_rank,
                    "target_clean_score": f"{target_score:.8f}" if candidates else "",
                    "target_to_leader_margin": (
                        f"{float(predictions[target_scorer][segment_id].get('best_score', predictions[target_scorer][segment_id].get('best_loglik', ''))) - float(target_score):.8f}"
                        if candidates
                        else ""
                    ),
                    "target_n_train": target_n_train,
                }
                for scorer in SCORERS:
                    pred = predictions[scorer][segment_id]
                    row[f"{scorer}_top1_artist"] = pred["best_artist"]
                    row[f"{scorer}_top1_score"] = pred.get("best_score", pred.get("best_loglik", ""))
                    row[f"{scorer}_clean_margin"] = pred.get("margin", "")
                    cross = rankings[scorer][segment_id].get(target_artist) if candidates else None
                    if cross is None:
                        row[f"{scorer}_clean_rank"] = ""
                        row[f"{scorer}_target_score"] = ""
                        row[f"{scorer}_n_train"] = ""
                    else:
                        rank, score, n_train = cross
                        row[f"{scorer}_clean_rank"] = rank
                        row[f"{scorer}_target_score"] = f"{score:.8f}"
                        row[f"{scorer}_n_train"] = n_train
                manifest_rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary_payload = {
        "protocol": {
            "encoder": encoder,
            "scorers": list(SCORERS),
            "target_classes": list(target_classes),
            "scorer_directories": scorer_directories,
            "target_scope": "scorer-local",
            "near_rank_range": [near_min, near_max],
            "far_rank_range": [far_min, far_max],
            "selection_seed": selection_seed,
            "target_selection": "SHA-256(selection_seed, target_scorer, target_class, segment_id) modulo scorer-local rank candidates",
        },
        "clean_root": str(clean_root),
        "clean_prediction_sha256": {
            scorer: _sha256(
                clean_root
                / scorer_directories[scorer]
                / "segment_predictions.csv"
            )
            for scorer in SCORERS
        },
        "clean_ranking_sha256": {
            scorer: _sha256(
                clean_root
                / scorer_directories[scorer]
                / "segment_rankings.csv"
            )
            for scorer in SCORERS
        },
        "num_segments": len(segment_ids),
        "num_manifest_rows": len(manifest_rows),
        "summary": summary,
        "exclusion_reasons": {
            scorer: {target_class: dict(counts) for target_class, counts in classes.items()}
            for scorer, classes in exclusion_counts.items()
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--near-min", type=int, default=2)
    parser.add_argument("--near-max", type=int, default=10)
    parser.add_argument("--far-min", type=int, default=100)
    parser.add_argument("--far-max", type=int, default=500)
    parser.add_argument("--selection-seed", default="E02-local-v2")
    parser.add_argument("--encoder", choices=("clap", "muq"), default="clap")
    parser.add_argument(
        "--target-classes",
        nargs="+",
        choices=("near", "far"),
        default=("near", "far"),
    )
    args = parser.parse_args()
    result = build_manifest(
        clean_root=args.clean_root,
        output_path=args.output,
        summary_path=args.summary,
        near_min=args.near_min,
        near_max=args.near_max,
        far_min=args.far_min,
        far_max=args.far_max,
        selection_seed=args.selection_seed,
        encoder=args.encoder,
        target_classes=tuple(args.target_classes),
    )
    for scorer in SCORERS:
        for target_class in args.target_classes:
            print(f"[{scorer}/{target_class}] {result['summary'][scorer][target_class]}")
    print(f"[done] manifest={args.output}")


if __name__ == "__main__":
    main()
