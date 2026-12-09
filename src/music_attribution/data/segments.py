from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac")


@dataclass(frozen=True)
class StructureSegment:
    index: int
    label: str
    start_seconds: float
    end_seconds: float

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class TrackIdentity:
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
    audio_sha256: str
    structure_sha256: str
    audio_stem: str


IDENTITY_FIELDS = tuple(TrackIdentity.__dataclass_fields__)


def parse_label_set(value: str | None) -> set[str]:
    return {part.strip().lower() for part in (value or "").split(",") if part.strip()}


def load_structure_segments(
    path: Path,
    *,
    include_labels: set[str] | None = None,
    exclude_labels: set[str] | None = None,
) -> list[StructureSegment]:
    include = include_labels or set()
    exclude = exclude_labels or set()
    data = json.loads(path.read_text(encoding="utf-8"))
    segments: list[StructureSegment] = []
    for index, item in enumerate(data.get("segments", [])):
        try:
            label = str(item["label"]).strip().lower()
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start or label in exclude or (include and label not in include):
            continue
        segments.append(
            StructureSegment(
                index=index,
                label=label,
                start_seconds=start,
                end_seconds=end,
            )
        )
    return segments


def read_identity_index(path: Path) -> list[TrackIdentity]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(IDENTITY_FIELDS).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"identity index missing columns: {sorted(missing)}")
        rows = [
            TrackIdentity(
                **{field: (row.get(field) or "").strip() for field in IDENTITY_FIELDS}
            )
            for row in reader
        ]
    if not rows:
        raise ValueError(f"identity index is empty: {path}")
    track_ids = [row.track_id for row in rows]
    if len(track_ids) != len(set(track_ids)):
        raise ValueError(f"identity index contains duplicate track_id values: {path}")
    return rows


def resolve_audio_path(audio_root: Path, identity: TrackIdentity) -> Path:
    direct = audio_root / identity.audio_relpath
    if direct.is_file():
        return direct
    base = direct.with_suffix("")
    for extension in AUDIO_EXTENSIONS:
        candidate = Path(f"{base}{extension}")
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"audio not found for track_id={identity.track_id}: {direct}"
    )


def resolve_structure_path(structure_root: Path, identity: TrackIdentity) -> Path:
    path = structure_root / identity.structure_relpath
    if not path.is_file():
        raise FileNotFoundError(
            f"structure JSON not found for track_id={identity.track_id}: {path}"
        )
    return path
