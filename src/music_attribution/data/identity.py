#!/usr/bin/env python3
"""Validate AI_gen identity and enrich ranking CSV files.

The legacy scoring scripts identify a query track with only ``ai_group`` and
``ai_track``. This tool creates a frozen
one-row-per-track identity index and injects those fields into ranking outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

AUDIO_EXTENSIONS = {".flac", ".m4a", ".mp3", ".ogg", ".wav"}
IDENTITY_FIELDS = [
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
]
INDEX_FIELDS = [
    *IDENTITY_FIELDS,
    "audio_sha256",
    "structure_sha256",
    "structure_hash_mode",
    "audio_stem",
]


@dataclass(frozen=True)
class TrackIdentity:
    values: dict[str, str]

    @property
    def audio_stem(self) -> str:
        return self.values["audio_stem"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_canonical_json(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(
        data,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def normalized_basename(value: str) -> str:
    return value.strip().replace("\\", "/").rsplit("/", 1)[-1]


def unique_by_stem(paths: Iterable[Path], kind: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}
    for path in paths:
        stem = path.stem
        if stem in result:
            duplicates.setdefault(stem, [result[stem]]).append(path)
        else:
            result[stem] = path
    if duplicates:
        details = "; ".join(
            f"{stem}: {', '.join(str(p) for p in values)}"
            for stem, values in sorted(duplicates.items())
        )
        raise ValueError(
            f"duplicate {kind} stems prevent stable identity mapping: {details}"
        )
    return result


def read_source_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"artist", "genre", "version", "song_id", "dataset_file"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest missing required columns: {sorted(missing)}")

        rows: dict[str, dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            basename = normalized_basename(row.get("dataset_file", ""))
            if not basename:
                raise ValueError(
                    f"manifest line {line_number} has an empty dataset_file"
                )
            stem = Path(basename).stem
            if stem in rows:
                raise ValueError(f"manifest has duplicate audio stem: {stem}")
            rows[stem] = {key: (value or "").strip() for key, value in row.items()}
    return rows


def prompt_id_from_stem(stem: str) -> str:
    match = re.match(r"^(\d+)_", stem)
    if not match:
        raise ValueError(f"cannot derive prompt_id from filename stem: {stem}")
    return f"prompt_{int(match.group(1)):03d}"


def version_from_row(row: dict[str, str], stem: str) -> str:
    raw = row.get("version", "")
    try:
        return f"{int(raw):02d}"
    except ValueError:
        match = re.search(r"_v(\d+)_", stem, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"cannot derive generation version for {stem}")
        return f"{int(match.group(1)):02d}"


def build_identity(
    *,
    audio_root: Path,
    structure_root: Path,
    manifest_path: Path,
    expected_tracks: int,
) -> list[TrackIdentity]:
    audio_paths = sorted(
        path
        for path in audio_root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    structure_paths = sorted(
        path for path in structure_root.rglob("*.json") if path.is_file()
    )

    audio_by_stem = unique_by_stem(audio_paths, "audio")
    structure_by_stem = unique_by_stem(structure_paths, "structure JSON")
    manifest_by_stem = read_source_manifest(manifest_path)

    if expected_tracks > 0:
        counts = {
            "audio": len(audio_by_stem),
            "structure": len(structure_by_stem),
            "manifest": len(manifest_by_stem),
        }
        wrong = {
            name: value for name, value in counts.items() if value != expected_tracks
        }
        if wrong:
            raise ValueError(
                f"expected {expected_tracks} tracks, observed "
                + ", ".join(f"{name}={value}" for name, value in counts.items())
            )

    stem_sets = {
        "audio": set(audio_by_stem),
        "structure": set(structure_by_stem),
        "manifest": set(manifest_by_stem),
    }
    union = set().union(*stem_sets.values())
    mismatches = []
    for name, stems in stem_sets.items():
        missing = sorted(union - stems)
        if missing:
            mismatches.append(f"{name} missing {len(missing)}: {missing[:5]}")
    if mismatches:
        raise ValueError("identity inputs are not one-to-one; " + "; ".join(mismatches))

    identities: list[TrackIdentity] = []
    track_ids: set[str] = set()
    generation_ids: set[str] = set()
    for stem in sorted(union):
        audio_path = audio_by_stem[stem]
        structure_path = structure_by_stem[stem]
        row = manifest_by_stem[stem]
        audio_rel = audio_path.relative_to(audio_root)
        structure_rel = structure_path.relative_to(structure_root)
        if audio_rel.with_suffix(".json") != structure_rel:
            raise ValueError(
                f"audio/structure relative paths differ for {stem}: "
                f"{audio_rel} vs {structure_rel}"
            )

        # Artist/genre membership belongs to metadata, not the directory layout.
        style_anchor = row["artist"]
        genre_id = row.get("genre_id") or (
            audio_rel.parts[0] if len(audio_rel.parts) > 1 else row["genre"]
        )

        prompt_id = prompt_id_from_stem(stem)
        version = version_from_row(row, stem)
        song_id = row["song_id"]
        if not song_id:
            raise ValueError(f"manifest song_id is empty for {stem}")
        track_id = song_id
        generation_id = f"{prompt_id}_v{version}"
        if track_id in track_ids:
            raise ValueError(f"duplicate track_id in manifest: {track_id}")
        if generation_id in generation_ids:
            raise ValueError(f"duplicate generation_id: {generation_id}")
        track_ids.add(track_id)
        generation_ids.add(generation_id)

        identities.append(
            TrackIdentity(
                {
                    "dataset_id": "AI_gen",
                    "track_id": track_id,
                    "prompt_id": prompt_id,
                    "generation_id": generation_id,
                    "genre_id": genre_id,
                    "genre": row["genre"],
                    "style_anchor": style_anchor,
                    "generation_version": version,
                    "song_id": song_id,
                    "source_title": row.get("source_title", ""),
                    "generated_title": row.get("generated_title", ""),
                    "audio_relpath": audio_rel.as_posix(),
                    "structure_relpath": structure_rel.as_posix(),
                    "audio_sha256": sha256_file(audio_path),
                    "structure_sha256": sha256_canonical_json(structure_path),
                    "structure_hash_mode": "canonical-json-v1",
                    "audio_stem": stem,
                }
            )
        )
    return identities


def write_csv_atomic(
    path: Path, fields: list[str], rows: Iterable[dict[str, str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent, text=True
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fields,
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def identity_rows(identities: Iterable[TrackIdentity]) -> list[dict[str, str]]:
    return [identity.values for identity in identities]


def ensure_identity_index(
    *,
    output_path: Path,
    identities: list[TrackIdentity],
    force: bool,
) -> None:
    new_rows = identity_rows(identities)
    if output_path.exists() and not force:
        with output_path.open("r", encoding="utf-8-sig", newline="") as handle:
            old_rows = list(csv.DictReader(handle))
        normalized_old = [
            {field: row.get(field, "") for field in INDEX_FIELDS} for row in old_rows
        ]
        normalized_new = [
            {field: row.get(field, "") for field in INDEX_FIELDS} for row in new_rows
        ]
        if normalized_old != normalized_new:
            raise ValueError(
                f"frozen identity index differs from current data: {output_path}; "
                "inspect the change and rerun with --force only if intentional"
            )
        print(f"[identity] frozen index unchanged: {output_path}")
        return

    write_csv_atomic(output_path, INDEX_FIELDS, new_rows)
    print(f"[identity] wrote frozen index: {output_path}")


def read_identity_index(path: Path) -> dict[str, TrackIdentity]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(INDEX_FIELDS).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"identity index missing columns: {sorted(missing)}")
        identities = [
            TrackIdentity(
                {field: (row.get(field) or "").strip() for field in INDEX_FIELDS}
            )
            for row in reader
        ]
    return {identity.audio_stem: identity for identity in identities}


def segment_id(identity: TrackIdentity, row: dict[str, str]) -> str:
    raw_index = (row.get("segment_idx") or "").strip()
    if not raw_index:
        return ""
    try:
        index = int(raw_index)
    except ValueError as exc:
        raise ValueError(
            f"invalid segment_idx={raw_index!r} for {identity.audio_stem}"
        ) from exc
    return f"{identity.values['track_id']}::seg_{index:04d}"


def enrich_csv(path: Path, identities: dict[str, TrackIdentity]) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        original_fields = list(reader.fieldnames or [])
        if "ai_track" not in original_fields:
            return 0
        rows = list(reader)

    enriched_rows: list[dict[str, str]] = []
    missing_tracks: set[str] = set()
    for row in rows:
        stem = (row.get("ai_track") or "").strip()
        identity = identities.get(stem)
        if identity is None:
            missing_tracks.add(stem)
            continue
        enriched = dict(row)
        for field in IDENTITY_FIELDS:
            enriched[field] = identity.values[field]
        enriched["segment_id"] = segment_id(identity, row)
        enriched_rows.append(enriched)

    if missing_tracks:
        raise ValueError(
            f"{path} contains tracks absent from the frozen identity index: "
            f"{sorted(missing_tracks)[:10]}"
        )

    identity_columns = [*IDENTITY_FIELDS, "segment_id"]
    output_fields = [
        *identity_columns,
        *(field for field in original_fields if field not in identity_columns),
    ]
    write_csv_atomic(path, output_fields, enriched_rows)
    print(f"[identity] enriched {path} rows={len(enriched_rows)}")
    return len(enriched_rows)


def command_prepare(args: argparse.Namespace) -> None:
    identities = build_identity(
        audio_root=args.audio_root.resolve(),
        structure_root=args.structure_root.resolve(),
        manifest_path=args.manifest.resolve(),
        expected_tracks=args.expected_tracks,
    )
    ensure_identity_index(
        output_path=args.output.resolve(),
        identities=identities,
        force=args.force,
    )
    print(
        f"[identity] validated tracks={len(identities)} "
        f"prompts={len({item.values['prompt_id'] for item in identities})}"
    )


def command_enrich(args: argparse.Namespace) -> None:
    identities = read_identity_index(args.identity_index.resolve())
    csv_paths = sorted(args.results_dir.resolve().rglob("*.csv"))
    enriched_files = 0
    enriched_rows = 0
    for path in csv_paths:
        count = enrich_csv(path, identities)
        if count:
            enriched_files += 1
            enriched_rows += count
    if enriched_files == 0:
        raise ValueError(
            f"no ranking CSV with an ai_track column found in {args.results_dir}"
        )
    print(f"[identity] enriched files={enriched_files} total_rows={enriched_rows}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare", help="validate inputs and freeze identity index"
    )
    prepare.add_argument("--audio-root", type=Path, required=True)
    prepare.add_argument("--structure-root", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--expected-tracks", type=int, default=100)
    prepare.add_argument("--force", action="store_true")
    prepare.set_defaults(func=command_prepare)

    enrich = subparsers.add_parser(
        "enrich", help="inject identity fields into ranking CSVs"
    )
    enrich.add_argument("--identity-index", type=Path, required=True)
    enrich.add_argument("--results-dir", type=Path, required=True)
    enrich.set_defaults(func=command_enrich)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
