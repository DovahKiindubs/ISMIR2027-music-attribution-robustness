from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch


AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac")
MIN_SAFE_SAMPLES = 2048
DB_CACHE_FLUSH_EVERY_JSON = 250
DB_CACHE_FLUSH_EVERY_SEGMENTS = 5000
CACHE_META_FIELDS = [
    "artist",
    "track",
    "audio_relpath",
    "segment_idx",
    "start_sec",
    "end_sec",
]


@dataclass
class StructSegment:
    idx: int
    label: str
    start_sec: float
    end_sec: float


@dataclass
class Prediction:
    ai_group: str
    ai_track: str
    segment_idx: int
    label: str
    start_sec: float
    end_sec: float
    duration_sec: float
    best_artist: str
    best_track: str
    best_audio_relpath: str
    best_match_segment_idx: int
    best_match_start_sec: float
    best_match_end_sec: float
    best_score: float
    second_artist: str
    second_track: str
    second_audio_relpath: str
    second_match_segment_idx: int
    second_match_start_sec: float
    second_match_end_sec: float
    second_score: float
    third_artist: str
    third_track: str
    third_audio_relpath: str
    third_match_segment_idx: int
    third_match_start_sec: float
    third_match_end_sec: float
    third_score: float
    margin: float
    num_label_candidates: int


@dataclass
class ArtistSegmentMeta:
    artist: str
    track: str
    audio_relpath: str
    segment_idx: int
    start_sec: float
    end_sec: float


@dataclass
class ArtistScore:
    artist: str
    score: float


@dataclass
class SegmentTopArtists:
    start_sec: float
    end_sec: float
    label: str
    top_artists: list[ArtistScore]


@dataclass
class LabelCacheChunk:
    emb_path: Path
    meta_path: Path
    num_segments: int


def resolve_muq_module(root: Path) -> None:
    muq_src = root / "embedding" / "MuQ" / "src"
    if muq_src.exists():
        sys.path.insert(0, str(muq_src))


def safe_stem(name: str) -> str:
    out = []
    for ch in name:
        if ch.isalnum() or ch in {"_", "-", "."}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "x"


def normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def parse_labels(value: str | None) -> set[str]:
    if not value:
        return set()
    out = set()
    for p in value.split(","):
        s = p.strip().lower()
        if s:
            out.add(s)
    return out


def load_structure_segments(
    json_path: Path,
    include_labels: set[str],
    exclude_labels: set[str],
) -> list[StructSegment]:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    raw_segments = data.get("segments", [])
    segments: list[StructSegment] = []
    for i, item in enumerate(raw_segments):
        try:
            label = str(item["label"]).strip().lower()
            start = float(item["start"])
            end = float(item["end"])
        except Exception:
            continue
        if end <= start:
            continue
        if label in exclude_labels:
            continue
        if include_labels and label not in include_labels:
            continue
        segments.append(StructSegment(idx=i, label=label, start_sec=start, end_sec=end))
    return segments


def resolve_audio_for_json(
    struct_json: Path,
    struct_root: Path,
    audio_root: Path,
) -> Path | None:
    rel = struct_json.relative_to(struct_root)
    rel_base = rel.with_suffix("")
    cand_base = audio_root / rel_base
    for ext in AUDIO_EXTS:
        p = Path(f"{cand_base}{ext}")
        if p.exists():
            return p

    parent = (audio_root / rel.parent)
    if not parent.exists():
        return None
    matches = sorted(
        p for p in parent.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS and p.stem == rel_base.name
    )
    if matches:
        return matches[0]
    return None


def _coerce_artist_name(value: object) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text or None

    if isinstance(value, dict):
        for key in ("name", "artist", "artist_name", "title"):
            name = _coerce_artist_name(value.get(key))
            if name:
                return name
        return None

    if isinstance(value, list):
        names: list[str] = []
        for item in value:
            name = _coerce_artist_name(item)
            if name and name not in names:
                names.append(name)
        if names:
            return " & ".join(names)
        return None

    return None


def load_artist_name_from_metadata(
    metadata_json: Path,
    artist_field: str,
) -> str | None:
    with metadata_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    keys: list[str] = []
    if artist_field:
        keys.append(artist_field)
    keys.extend(["artist", "artists", "artist_name", "artists_name"])

    seen: set[str] = set()
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        if isinstance(data, dict) and key in data:
            artist = _coerce_artist_name(data.get(key))
            if artist:
                return artist
    return None


def load_track_name_from_metadata(metadata_json: Path) -> str | None:
    with metadata_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    for key in ("name", "title", "track_name", "song_name"):
        if isinstance(data, dict) and key in data:
            track_name = _coerce_artist_name(data.get(key))
            if track_name:
                return track_name
    return None


def resolve_metadata_json_for_struct_json(
    struct_json: Path,
    struct_root: Path,
    metadata_root: Path | None,
) -> Path | None:
    if metadata_root is None:
        return None

    rel = struct_json.relative_to(struct_root)
    candidates: list[Path] = []
    for cand in [
        metadata_root / rel,
        metadata_root / rel.with_suffix(".json"),
        metadata_root / f"{struct_json.stem}.json",
    ]:
        if cand not in candidates:
            candidates.append(cand)

    for metadata_json in candidates:
        if metadata_json.exists():
            return metadata_json
    return None


def resolve_artist_name_for_struct_json(
    struct_json: Path,
    struct_root: Path,
    metadata_root: Path | None,
    metadata_artist_field: str,
) -> str | None:
    rel = struct_json.relative_to(struct_root)
    metadata_json = resolve_metadata_json_for_struct_json(struct_json, struct_root, metadata_root)
    if metadata_json is not None:
        artist = load_artist_name_from_metadata(metadata_json, metadata_artist_field)
        if artist:
            return artist

    if len(rel.parts) >= 2:
        return rel.parts[0]
    return None


def shard_paths(items: list[Path], num_shards: int, shard_index: int) -> list[Path]:
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(
            f"shard_index must be in [0, {num_shards - 1}], got {shard_index}"
        )
    if num_shards == 1:
        return items
    return items[shard_index::num_shards]


def resolve_label_cache_dir(
    cache_dir: Path,
    num_shards: int,
    shard_index: int,
    shard_cache_name: str,
) -> Path:
    if num_shards == 1 and not shard_cache_name:
        return cache_dir
    name = shard_cache_name or f"shard_{shard_index:02d}_of_{num_shards:02d}"
    return cache_dir / "shards" / name


def read_artist_label_cache_index(cache_dir: Path) -> dict[str, list[LabelCacheChunk]]:
    index_csv = cache_dir / "index.csv"
    if not index_csv.exists():
        return {}

    label_to_cache: dict[str, list[LabelCacheChunk]] = {}
    with index_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row["label"]
            emb_path = Path(row["emb_path"])
            meta_path = Path(row["meta_path"])
            if not emb_path.is_absolute():
                emb_path = (cache_dir / emb_path).resolve()
            if not meta_path.is_absolute():
                meta_path = (cache_dir / meta_path).resolve()
            if emb_path.exists() and meta_path.exists():
                try:
                    num_segments = int(row.get("num_segments", "0"))
                except Exception:
                    num_segments = 0
                label_to_cache.setdefault(label, []).append(
                    LabelCacheChunk(
                        emb_path=emb_path,
                        meta_path=meta_path,
                        num_segments=num_segments,
                    )
                )
    return label_to_cache


def merge_artist_label_cache_shards(cache_dir: Path) -> dict[str, list[LabelCacheChunk]]:
    shard_root = cache_dir / "shards"
    if not shard_root.exists():
        raise FileNotFoundError(f"Shard cache root not found: {shard_root}")

    shard_dirs = sorted(p for p in shard_root.iterdir() if p.is_dir() and (p / "index.csv").exists())
    if not shard_dirs:
        raise FileNotFoundError(f"No shard cache directories found under: {shard_root}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    for old in cache_dir.glob("*.npy"):
        old.unlink()
    for old in cache_dir.glob("*.meta.csv"):
        old.unlink()
    index_csv = cache_dir / "index.csv"
    if index_csv.exists():
        index_csv.unlink()

    label_sources: dict[str, list[LabelCacheChunk]] = {}
    for shard_dir in shard_dirs:
        for label, chunks in read_artist_label_cache_index(shard_dir).items():
            label_sources.setdefault(label, []).extend(chunks)

    index_rows: list[dict[str, str]] = []
    total_segments = 0
    for label in sorted(label_sources.keys()):
        for chunk in label_sources[label]:
            try:
                emb_rel = str(chunk.emb_path.relative_to(cache_dir))
            except ValueError:
                emb_rel = str(chunk.emb_path)
            try:
                meta_rel = str(chunk.meta_path.relative_to(cache_dir))
            except ValueError:
                meta_rel = str(chunk.meta_path)
            index_rows.append(
                {
                    "label": label,
                    "emb_path": emb_rel,
                    "meta_path": meta_rel,
                    "num_segments": str(chunk.num_segments),
                }
            )
            total_segments += int(chunk.num_segments)

    with index_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["label", "emb_path", "meta_path", "num_segments"]
        )
        writer.writeheader()
        for row in index_rows:
            writer.writerow(row)

    label_to_cache = read_artist_label_cache_index(cache_dir)
    print(
        f"[done] merged db cache shards={len(shard_dirs)} "
        f"labels={len(label_to_cache)} segments={total_segments}"
    )
    return label_to_cache


def discover_label_cache_chunks(
    cache_dir: Path,
    label_chunk_counts: dict[str, int],
) -> dict[str, list[LabelCacheChunk]]:
    label_to_cache: dict[str, list[LabelCacheChunk]] = {}
    for label in sorted(label_chunk_counts.keys()):
        chunk_total = max(0, int(label_chunk_counts.get(label, 0)))
        chunks: list[LabelCacheChunk] = []
        for chunk_idx in range(chunk_total):
            chunk_base = f"{safe_stem(label)}.chunk_{chunk_idx:06d}"
            emb_path = cache_dir / f"{chunk_base}.npy"
            meta_path = cache_dir / f"{chunk_base}.meta.csv"
            if not emb_path.exists() or not meta_path.exists():
                continue
            num_segments = int(np.load(emb_path, mmap_mode="r").shape[0])
            chunks.append(
                LabelCacheChunk(
                    emb_path=emb_path.resolve(),
                    meta_path=meta_path.resolve(),
                    num_segments=num_segments,
                )
            )
        if chunks:
            label_to_cache[label] = chunks
    return label_to_cache


class MuQEmbedder:
    def __init__(self, device: str | None, model_name: str) -> None:
        from muq import MuQ  # type: ignore

        torch.set_grad_enabled(False)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MuQ.from_pretrained(model_name).to(self.device).eval()

    def embed_waveform(self, wav: np.ndarray) -> np.ndarray:
        if wav.ndim != 1:
            wav = wav.reshape(-1)
        if wav.size < MIN_SAFE_SAMPLES:
            wav = np.pad(wav, (0, MIN_SAFE_SAMPLES - wav.size), mode="constant")
        wav_tensor = torch.tensor(wav, dtype=torch.float32).unsqueeze(0).to(self.device)
        output = self.model(wav_tensor, output_hidden_states=False)
        pooled = output.last_hidden_state.mean(dim=1)
        return pooled.squeeze(0).detach().cpu().numpy()


def build_artist_label_cache(
    embedder: MuQEmbedder,
    struct_artists_root: Path,
    artists_audio_root: Path,
    cache_dir: Path,
    include_labels: set[str],
    exclude_labels: set[str],
    target_sr: int,
    rebuild_cache: bool,
    artists_metadata_root: Path | None = None,
    artists_metadata_field: str = "",
    num_shards: int = 1,
    shard_index: int = 0,
    shard_cache_name: str = "",
) -> dict[str, list[LabelCacheChunk]]:
    cache_dir = resolve_label_cache_dir(cache_dir, num_shards, shard_index, shard_cache_name)
    index_csv = cache_dir / "index.csv"
    progress_json = cache_dir / ".build_progress.json"
    if rebuild_cache and cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not rebuild_cache:
        if progress_json.exists():
            print(f"[info] resume partial cache from {cache_dir}")
        else:
            label_to_cache = read_artist_label_cache_index(cache_dir)
            if label_to_cache:
                total_files = len(label_to_cache)
                print(
                    f"[info] reuse cache from {cache_dir} "
                    f"(labels={len(label_to_cache)}, label files={total_files})"
                )
                return label_to_cache
            partial_files = list(cache_dir.glob("*.npy")) + list(cache_dir.glob("*.meta.csv"))
            if partial_files:
                print(f"[warn] clearing incomplete cache files under {cache_dir}")
                for path in partial_files:
                    path.unlink()

    label_emb_rows: dict[str, list[np.ndarray]] = {}
    label_meta_rows: dict[str, list[dict[str, str]]] = {}
    all_json_files = sorted(struct_artists_root.rglob("*.json"))
    json_files = shard_paths(all_json_files, num_shards, shard_index)
    if num_shards > 1:
        print(
            f"[info] building artist label cache from {len(json_files)} structure json files "
            f"(shard {shard_index + 1}/{num_shards}, total={len(all_json_files)})"
        )
    else:
        print(f"[info] building artist label cache from {len(json_files)} structure json files")

    progress_state: dict[str, object] = {}
    label_counts: dict[str, int] = {}
    label_chunk_counts: dict[str, int] = {}
    resume_json_index = 0
    processed_tracks = 0
    skipped_json = 0
    skipped_segments = 0
    total_segments = 0
    buffered_segments = 0
    if progress_json.exists():
        progress_state = json.loads(progress_json.read_text(encoding="utf-8"))
        resume_json_index = min(
            max(int(progress_state.get("next_json_index", 0)), 0),
            len(json_files),
        )
        processed_tracks = int(progress_state.get("processed_tracks", 0))
        skipped_json = int(progress_state.get("skipped_json", 0))
        skipped_segments = int(progress_state.get("skipped_segments", 0))
        total_segments = int(progress_state.get("total_segments", 0))
        raw_counts = progress_state.get("label_counts", {})
        if isinstance(raw_counts, dict):
            label_counts = {str(k): int(v) for k, v in raw_counts.items()}
        raw_chunk_counts = progress_state.get("label_chunk_counts", {})
        if isinstance(raw_chunk_counts, dict):
            label_chunk_counts = {str(k): int(v) for k, v in raw_chunk_counts.items()}
        print(
            f"[info] resuming db cache shard at json {resume_json_index}/{len(json_files)} "
            f"tracks={processed_tracks} segments={total_segments}"
        )

    def flush_partial_cache(next_json_index: int) -> None:
        nonlocal buffered_segments, label_emb_rows, label_meta_rows, label_counts, label_chunk_counts
        if not label_emb_rows:
            progress_json.write_text(
                json.dumps(
                    {
                        "next_json_index": next_json_index,
                        "processed_tracks": processed_tracks,
                        "skipped_json": skipped_json,
                        "skipped_segments": skipped_segments,
                        "total_segments": total_segments,
                        "label_counts": label_counts,
                        "label_chunk_counts": label_chunk_counts,
                    },
                    ensure_ascii=True,
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            return

        for label in sorted(label_emb_rows.keys()):
            embs = label_emb_rows[label]
            meta_rows = label_meta_rows[label]
            if not embs or not meta_rows:
                continue
            if len(embs) != len(meta_rows):
                raise RuntimeError(
                    f"Internal cache mismatch for label={label}: "
                    f"embeddings={len(embs)} metadata={len(meta_rows)}"
                )

            arr_new = np.stack(embs, axis=0).astype(np.float64, copy=False)
            arr_new = normalize_rows(arr_new).astype(np.float32, copy=False)
            chunk_idx = label_chunk_counts.get(label, 0)
            chunk_base = f"{safe_stem(label)}.chunk_{chunk_idx:06d}"
            emb_path = cache_dir / f"{chunk_base}.npy"
            meta_path = cache_dir / f"{chunk_base}.meta.csv"

            np.save(emb_path, arr_new)
            with meta_path.open("w", encoding="utf-8", newline="") as mf:
                writer = csv.DictWriter(mf, fieldnames=CACHE_META_FIELDS)
                writer.writeheader()
                for row in meta_rows:
                    writer.writerow(row)

            label_counts[label] = label_counts.get(label, 0) + arr_new.shape[0]
            label_chunk_counts[label] = chunk_idx + 1

        label_emb_rows = {}
        label_meta_rows = {}
        buffered_segments = 0
        progress_json.write_text(
            json.dumps(
                {
                    "next_json_index": next_json_index,
                    "processed_tracks": processed_tracks,
                    "skipped_json": skipped_json,
                    "skipped_segments": skipped_segments,
                    "total_segments": total_segments,
                    "label_counts": label_counts,
                    "label_chunk_counts": label_chunk_counts,
                },
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        print(
            f"[checkpoint] db json {next_json_index}/{len(json_files)} "
            f"processed_tracks={processed_tracks} segments={total_segments}"
        )

    for j, struct_json in enumerate(json_files[resume_json_index:], start=resume_json_index + 1):
        metadata_json = resolve_metadata_json_for_struct_json(
            struct_json=struct_json,
            struct_root=struct_artists_root,
            metadata_root=artists_metadata_root,
        )
        artist = resolve_artist_name_for_struct_json(
            struct_json=struct_json,
            struct_root=struct_artists_root,
            metadata_root=artists_metadata_root,
            metadata_artist_field=artists_metadata_field,
        )
        if not artist:
            skipped_json += 1
            if skipped_json <= 20:
                print(f"[warn] artist metadata missing for structure json: {struct_json}")
            continue
        audio_path = resolve_audio_for_json(struct_json, struct_artists_root, artists_audio_root)
        if audio_path is None:
            skipped_json += 1
            if skipped_json <= 20:
                print(f"[warn] audio missing for structure json: {struct_json}")
            continue
        track_name = ""
        if metadata_json is not None:
            track_name = load_track_name_from_metadata(metadata_json) or ""
        elif artists_metadata_root is None:
            track_name = audio_path.stem

        segments = load_structure_segments(
            struct_json, include_labels=include_labels, exclude_labels=exclude_labels
        )
        if not segments:
            continue

        wav, _ = librosa.load(audio_path, sr=target_sr, mono=True)
        if wav.size == 0:
            continue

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
                emb = embedder.embed_waveform(piece)
            except Exception as exc:
                skipped_segments += 1
                if skipped_segments <= 20:
                    print(
                        f"[warn] db segment embedding failed: artist={artist} file={audio_path.name} "
                        f"label={seg.label} err={exc}"
                    )
                continue
            label_emb_rows.setdefault(seg.label, []).append(emb)
            label_meta_rows.setdefault(seg.label, []).append(
                {
                    "artist": artist,
                    "track": track_name,
                    "audio_relpath": str(audio_path.relative_to(artists_audio_root)),
                    "segment_idx": str(seg.idx),
                    "start_sec": f"{seg.start_sec:.6f}",
                    "end_sec": f"{seg.end_sec:.6f}",
                }
            )
            total_segments += 1
            buffered_segments += 1

        processed_tracks += 1
        if j % 50 == 0:
            print(
                f"[progress] db json {j}/{len(json_files)} "
                f"processed_tracks={processed_tracks} segments={total_segments}"
            )
        if j % DB_CACHE_FLUSH_EVERY_JSON == 0 or buffered_segments >= DB_CACHE_FLUSH_EVERY_SEGMENTS:
            flush_partial_cache(next_json_index=j)

    flush_partial_cache(next_json_index=len(json_files))

    label_to_cache = discover_label_cache_chunks(cache_dir, label_chunk_counts)
    index_rows: list[dict[str, str]] = []
    for label in sorted(label_to_cache.keys()):
        for chunk in label_to_cache[label]:
            try:
                emb_rel = str(chunk.emb_path.relative_to(cache_dir))
            except ValueError:
                emb_rel = str(chunk.emb_path)
            try:
                meta_rel = str(chunk.meta_path.relative_to(cache_dir))
            except ValueError:
                meta_rel = str(chunk.meta_path)
            index_rows.append(
                {
                    "label": label,
                    "emb_path": emb_rel,
                    "meta_path": meta_rel,
                    "num_segments": str(chunk.num_segments),
                }
            )

    with index_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["label", "emb_path", "meta_path", "num_segments"]
        )
        writer.writeheader()
        for row in index_rows:
            writer.writerow(row)
    if progress_json.exists():
        progress_json.unlink()

    print(
        f"[done] db cache built labels={len(label_to_cache)} "
        f"label files={len(index_rows)} tracks={processed_tracks} "
        f"segments={total_segments} skipped_json={skipped_json} skipped_segments={skipped_segments}"
    )
    return label_to_cache


def load_label_segment_db(
    label_to_cache: dict[str, list[LabelCacheChunk]],
) -> dict[str, list[tuple[np.ndarray, list[ArtistSegmentMeta]]]]:
    db: dict[str, list[tuple[np.ndarray, list[ArtistSegmentMeta]]]] = {}
    for label, chunks in label_to_cache.items():
        chunk_items: list[tuple[np.ndarray, list[ArtistSegmentMeta]]] = []
        for chunk in chunks:
            arr = np.load(chunk.emb_path, mmap_mode="r")
            metas: list[ArtistSegmentMeta] = []
            with chunk.meta_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    metas.append(
                        ArtistSegmentMeta(
                            artist=row["artist"],
                            track=row["track"],
                            audio_relpath=row["audio_relpath"],
                            segment_idx=int(row["segment_idx"]),
                            start_sec=float(row["start_sec"]),
                            end_sec=float(row["end_sec"]),
                        )
                    )
            if arr.shape[0] != len(metas):
                raise RuntimeError(
                    f"Cache mismatch for label={label}: embeddings={arr.shape[0]} metadata={len(metas)}"
                )
            chunk_items.append((arr, metas))
        if chunk_items:
            db[label] = chunk_items
    return db


def rank_segment_matches(
    emb: np.ndarray,
    label: str,
    label_segment_db: dict[str, list[tuple[np.ndarray, list[ArtistSegmentMeta]]]],
    top_k: int,
) -> tuple[list[tuple[ArtistSegmentMeta, float]], int]:
    items = label_segment_db.get(label)
    if not items:
        return [], 0
    total_candidates = 0
    candidates: list[tuple[ArtistSegmentMeta, float]] = []
    for db_emb, metas in items:
        sim = db_emb @ emb
        if sim.size == 0:
            continue
        total_candidates += int(sim.size)
        k_eff = max(1, min(top_k, int(sim.size)))
        rank_idx = np.argsort(-sim)[:k_eff]
        for i in rank_idx:
            idx = int(i)
            candidates.append((metas[idx], float(sim[idx])))
    if not candidates:
        return [], total_candidates
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[:top_k], total_candidates


def match_segment(
    emb: np.ndarray,
    label: str,
    label_segment_db: dict[str, list[tuple[np.ndarray, list[ArtistSegmentMeta]]]],
) -> tuple[
    ArtistSegmentMeta | None,
    float,
    ArtistSegmentMeta | None,
    float,
    ArtistSegmentMeta | None,
    float,
    int,
    list[ArtistScore],
]:
    items = label_segment_db.get(label)
    if not items:
        return None, float("nan"), None, float("nan"), None, float("nan"), 0, []

    # Top artists are ranked by their best matching segment score under the same label.
    artist_best: dict[str, float] = {}
    top_segments: list[tuple[ArtistSegmentMeta, float]] = []
    total_candidates = 0
    for db_emb, metas in items:
        sim = db_emb @ emb
        if sim.size == 0:
            continue
        total_candidates += int(sim.size)
        for i, meta in enumerate(metas):
            score = float(sim[i])
            prev = artist_best.get(meta.artist)
            if prev is None or score > prev:
                artist_best[meta.artist] = score
        k_eff = max(1, min(3, int(sim.size)))
        rank_idx = np.argsort(-sim)[:k_eff]
        for i in rank_idx:
            idx = int(i)
            top_segments.append((metas[idx], float(sim[idx])))
    if not top_segments:
        return None, float("nan"), None, float("nan"), None, float("nan"), 0, []
    top_artists = [
        ArtistScore(artist=a, score=s)
        for a, s in sorted(artist_best.items(), key=lambda kv: kv[1], reverse=True)[:3]
    ]
    top_segments.sort(key=lambda x: x[1], reverse=True)
    top_segments = top_segments[:3]

    best_meta: ArtistSegmentMeta | None = None
    second_meta: ArtistSegmentMeta | None = None
    third_meta: ArtistSegmentMeta | None = None
    best_score = float("nan")
    second_score = float("nan")
    third_score = float("nan")

    if len(top_segments) >= 1:
        best_meta, best_score = top_segments[0]
    if len(top_segments) >= 2:
        second_meta, second_score = top_segments[1]
    if len(top_segments) >= 3:
        third_meta, third_score = top_segments[2]

    return (
        best_meta,
        best_score,
        second_meta,
        second_score,
        third_meta,
        third_score,
        total_candidates,
        top_artists,
    )


def plot_track_timeline(preds: list[Prediction], out_path: Path) -> None:
    if not preds:
        return
    artists = sorted({p.best_artist for p in preds if p.best_artist != "NO_MATCH_LABEL"})
    if not artists:
        artists = ["NO_MATCH_LABEL"]
    cmap = plt.get_cmap("tab20")
    color_map = {a: cmap(i % 20) for i, a in enumerate(artists)}
    color_map.setdefault("NO_MATCH_LABEL", (0.7, 0.7, 0.7, 1.0))

    centers = [(p.start_sec + p.end_sec) / 2.0 for p in preds]
    best_scores = [p.best_score if np.isfinite(p.best_score) else 0.0 for p in preds]
    margins = [p.margin if np.isfinite(p.margin) else 0.0 for p in preds]

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(14, 5), dpi=180, gridspec_kw={"height_ratios": [1, 2]}, sharex=True
    )
    for p in preds:
        ax_top.broken_barh(
            [(p.start_sec, p.duration_sec)],
            (0, 1),
            facecolors=color_map.get(p.best_artist, color_map["NO_MATCH_LABEL"]),
            edgecolors="none",
        )
        if p.duration_sec >= 5:
            ax_top.text(
                p.start_sec + p.duration_sec * 0.5,
                0.5,
                p.label,
                ha="center",
                va="center",
                fontsize=6,
                color="white",
            )

    ax_top.set_yticks([])
    ax_top.set_ylabel("Pred Artist")
    ax_top.set_title(f"{preds[0].ai_group} / {preds[0].ai_track}")

    ax_bottom.plot(centers, best_scores, marker="o", ms=3, lw=1.0, label="top1 cosine")
    ax_bottom.plot(centers, margins, marker="x", ms=3, lw=1.0, label="margin(top1-top2)")
    ax_bottom.set_ylim(-1.0, 1.0)
    ax_bottom.set_xlabel("Time (sec)")
    ax_bottom.set_ylabel("Score")
    ax_bottom.grid(alpha=0.2)
    ax_bottom.legend(loc="lower right", fontsize=7, frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    m = total // 60
    s = total % 60
    return f"{m:02d}:{s:02d}"


def plot_track_top3_artist_lines(
    ai_group: str,
    ai_track: str,
    points: list[SegmentTopArtists],
    out_path: Path,
) -> None:
    if not points:
        return

    points = sorted(points, key=lambda x: (x.start_sec, x.end_sec))
    centers = [(p.start_sec + p.end_sec) * 0.5 for p in points]
    artists = sorted({x.artist for p in points for x in p.top_artists if x.artist != "NO_MATCH_LABEL"})
    if not artists:
        return

    score_series = {a: np.full((len(points),), np.nan, dtype=np.float64) for a in artists}
    for i, p in enumerate(points):
        for a in p.top_artists[:3]:
            if a.artist in score_series and np.isfinite(a.score):
                score_series[a.artist][i] = a.score

    fig, ax = plt.subplots(figsize=(15, 5), dpi=180)
    min_seen_score: float | None = None
    for artist in artists:
        ys = score_series[artist]
        if not np.isfinite(ys).any():
            continue
        artist_min = float(np.nanmin(ys))
        if min_seen_score is None or artist_min < min_seen_score:
            min_seen_score = artist_min
        ax.plot(centers, ys, marker="o", ms=3, lw=1.2, label=artist)

    if min_seen_score is None:
        return

    n = len(points)
    if n <= 18:
        tick_idx = list(range(n))
    else:
        step = max(1, n // 18)
        tick_idx = list(range(0, n, step))
        if tick_idx[-1] != n - 1:
            tick_idx.append(n - 1)

    tick_x = [centers[i] for i in tick_idx]
    tick_labels = [f"{format_mmss(centers[i])} {points[i].label}" for i in tick_idx]
    ax.set_xticks(tick_x)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7)
    y_min = max(-1.0, min(1.0, float(min_seen_score)))
    if y_min >= 1.0:
        y_min = 0.99
    ax.set_ylim(y_min, 1.0)
    ax.set_xlabel("Song timeline (time + section label)")
    ax.set_ylabel("Cosine similarity")
    ax.set_title(f"Top-3 artists per section: {ai_group} / {ai_track}")
    ax.grid(alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _segment_top3_weights(
    top_artists: list[ArtistScore],
) -> list[tuple[str, float]]:
    rows = [
        (a.artist, float(a.score))
        for a in top_artists[:3]
        if a.artist != "NO_MATCH_LABEL" and np.isfinite(a.score)
    ]
    if not rows:
        return []
    scores = np.array([x[1] for x in rows], dtype=np.float64)
    shifted = scores - float(scores.min())
    denom = float(shifted.sum())
    if denom <= 1e-12:
        weights = np.full((len(rows),), 1.0 / len(rows), dtype=np.float64)
    else:
        weights = shifted / denom
    return [(rows[i][0], float(weights[i])) for i in range(len(rows))]


def plot_track_top3_composition(
    ai_group: str,
    ai_track: str,
    points: list[SegmentTopArtists],
    out_path: Path,
    max_legend_artists: int = 10,
) -> None:
    if not points:
        return

    points = sorted(points, key=lambda x: (x.start_sec, x.end_sec))
    centers = np.array([(p.start_sec + p.end_sec) * 0.5 for p in points], dtype=np.float64)
    widths = np.array([max(0.01, p.end_sec - p.start_sec) * 0.92 for p in points], dtype=np.float64)

    seg_weights: list[list[tuple[str, float]]] = []
    artist_total: dict[str, float] = {}
    for p in points:
        w = _segment_top3_weights(p.top_artists)
        seg_weights.append(w)
        for artist, val in w:
            artist_total[artist] = artist_total.get(artist, 0.0) + val

    if not artist_total:
        return

    selected_artists = [
        a for a, _ in sorted(artist_total.items(), key=lambda kv: kv[1], reverse=True)[:max_legend_artists]
    ]
    has_other = len(artist_total) > len(selected_artists)
    artists = selected_artists + (["OTHER"] if has_other else [])

    mat = np.zeros((len(points), len(artists)), dtype=np.float64)
    a2i = {a: i for i, a in enumerate(artists)}
    other_idx = a2i.get("OTHER", -1)
    for i, w in enumerate(seg_weights):
        for artist, val in w:
            j = a2i.get(artist, other_idx)
            if j >= 0:
                mat[i, j] += val

    fig, ax = plt.subplots(figsize=(15, 4.8), dpi=180)
    bottom = np.zeros((len(points),), dtype=np.float64)
    for j, artist in enumerate(artists):
        vals = mat[:, j]
        if not np.any(vals > 0):
            continue
        ax.bar(
            centers,
            vals,
            width=widths,
            bottom=bottom,
            align="center",
            label=artist,
            linewidth=0.0,
        )
        bottom += vals

    n = len(points)
    if n <= 18:
        tick_idx = list(range(n))
    else:
        step = max(1, n // 18)
        tick_idx = list(range(0, n, step))
        if tick_idx[-1] != n - 1:
            tick_idx.append(n - 1)

    tick_x = [float(centers[i]) for i in tick_idx]
    tick_labels = [f"{format_mmss(float(centers[i]))} {points[i].label}" for i in tick_idx]
    ax.set_xticks(tick_x)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Song timeline (time + section label)")
    ax.set_ylabel("Within-segment top3 composition")
    ax.set_title(f"Top-3 artist composition by section: {ai_group} / {ai_track}")
    ax.grid(alpha=0.2, axis="y")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_label_artist_matrix(preds: list[Prediction], out_path: Path, top_n: int = 25) -> None:
    if not preds:
        return
    labels = sorted({p.label for p in preds})
    artist_counts: dict[str, int] = {}
    for p in preds:
        if p.best_artist == "NO_MATCH_LABEL":
            continue
        artist_counts[p.best_artist] = artist_counts.get(p.best_artist, 0) + 1
    artists = [
        a for a, _ in sorted(artist_counts.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    ]
    if not artists:
        return

    l2i = {l: i for i, l in enumerate(labels)}
    a2i = {a: i for i, a in enumerate(artists)}
    mat = np.zeros((len(labels), len(artists)), dtype=np.float64)
    label_counts = np.zeros((len(labels),), dtype=np.float64)
    for p in preds:
        li = l2i[p.label]
        label_counts[li] += 1.0
        ai = a2i.get(p.best_artist)
        if ai is not None:
            mat[li, ai] += 1.0
    for i in range(len(labels)):
        if label_counts[i] > 0:
            mat[i, :] /= label_counts[i]

    fig_w = max(10.0, min(22.0, 0.45 * len(artists) + 4))
    fig_h = max(4.0, min(12.0, 0.7 * len(labels) + 2))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=max(0.2, float(mat.max())), cmap="viridis")
    ax.set_xticks(np.arange(len(artists)))
    ax.set_xticklabels(artists, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Matched artist (top-N)")
    ax.set_ylabel("Section label")
    ax.set_title("Label-constrained artist match share")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Segment share")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def write_predictions_csv(preds: list[Prediction], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "ai_group",
        "ai_track",
        "segment_idx",
        "label",
        "start_sec",
        "end_sec",
        "duration_sec",
        "best_artist",
        "best_track",
        "best_audio_relpath",
        "best_match_segment_idx",
        "best_match_start_sec",
        "best_match_end_sec",
        "best_score",
        "second_artist",
        "second_track",
        "second_audio_relpath",
        "second_match_segment_idx",
        "second_match_start_sec",
        "second_match_end_sec",
        "second_score",
        "third_artist",
        "third_track",
        "third_audio_relpath",
        "third_match_segment_idx",
        "third_match_start_sec",
        "third_match_end_sec",
        "third_score",
        "margin",
        "num_label_candidates",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for p in preds:
            writer.writerow(
                {
                    "ai_group": p.ai_group,
                    "ai_track": p.ai_track,
                    "segment_idx": p.segment_idx,
                    "label": p.label,
                    "start_sec": f"{p.start_sec:.4f}",
                    "end_sec": f"{p.end_sec:.4f}",
                    "duration_sec": f"{p.duration_sec:.4f}",
                    "best_artist": p.best_artist,
                    "best_track": p.best_track,
                    "best_audio_relpath": p.best_audio_relpath,
                    "best_match_segment_idx": p.best_match_segment_idx,
                    "best_match_start_sec": (
                        f"{p.best_match_start_sec:.4f}"
                        if np.isfinite(p.best_match_start_sec)
                        else ""
                    ),
                    "best_match_end_sec": (
                        f"{p.best_match_end_sec:.4f}"
                        if np.isfinite(p.best_match_end_sec)
                        else ""
                    ),
                    "best_score": f"{p.best_score:.6f}" if np.isfinite(p.best_score) else "",
                    "second_artist": p.second_artist,
                    "second_track": p.second_track,
                    "second_audio_relpath": p.second_audio_relpath,
                    "second_match_segment_idx": p.second_match_segment_idx,
                    "second_match_start_sec": (
                        f"{p.second_match_start_sec:.4f}"
                        if np.isfinite(p.second_match_start_sec)
                        else ""
                    ),
                    "second_match_end_sec": (
                        f"{p.second_match_end_sec:.4f}"
                        if np.isfinite(p.second_match_end_sec)
                        else ""
                    ),
                    "second_score": f"{p.second_score:.6f}" if np.isfinite(p.second_score) else "",
                    "third_artist": p.third_artist,
                    "third_track": p.third_track,
                    "third_audio_relpath": p.third_audio_relpath,
                    "third_match_segment_idx": p.third_match_segment_idx,
                    "third_match_start_sec": (
                        f"{p.third_match_start_sec:.4f}"
                        if np.isfinite(p.third_match_start_sec)
                        else ""
                    ),
                    "third_match_end_sec": (
                        f"{p.third_match_end_sec:.4f}"
                        if np.isfinite(p.third_match_end_sec)
                        else ""
                    ),
                    "third_score": f"{p.third_score:.6f}" if np.isfinite(p.third_score) else "",
                    "margin": f"{p.margin:.6f}" if np.isfinite(p.margin) else "",
                    "num_label_candidates": p.num_label_candidates,
                }
            )


def write_topk_matches_csv(rows: list[dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "ai_group",
        "ai_track",
        "segment_idx",
        "label",
        "start_sec",
        "end_sec",
        "rank",
        "artist",
        "track",
        "audio_relpath",
        "match_segment_idx",
        "match_start_sec",
        "match_end_sec",
        "score",
        "num_label_candidates",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary_csv(preds: list[Prediction], out_path: Path) -> None:
    key_stats: dict[tuple[str, str, str, str], list[float]] = {}
    key_margins: dict[tuple[str, str, str, str], list[float]] = {}
    for p in preds:
        key = (p.ai_group, p.ai_track, p.label, p.best_artist)
        if np.isfinite(p.best_score):
            key_stats.setdefault(key, []).append(p.best_score)
        if np.isfinite(p.margin):
            key_margins.setdefault(key, []).append(p.margin)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "ai_group",
        "ai_track",
        "label",
        "best_artist",
        "num_segments",
        "mean_best_score",
        "mean_margin",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key in sorted(key_stats.keys()):
            scores = key_stats.get(key, [])
            margins = key_margins.get(key, [])
            writer.writerow(
                {
                    "ai_group": key[0],
                    "ai_track": key[1],
                    "label": key[2],
                    "best_artist": key[3],
                    "num_segments": len(scores),
                    "mean_best_score": f"{float(np.mean(scores)):.6f}" if scores else "",
                    "mean_margin": f"{float(np.mean(margins)):.6f}" if margins else "",
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Use allin1 structure JSON to cut sections, then compare AI_gen vs Artists with MuQ "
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
    parser.add_argument("--device", default=None, help="Torch device")
    parser.add_argument("--model", default="OpenMuQ/MuQ-large-msd-iter", help="MuQ model name")
    parser.add_argument("--target-sr", type=int, default=24000, help="Resample rate")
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
    args = parser.parse_args()

    from music_attribution.config import find_project_root

    root = find_project_root()
    resolve_muq_module(root)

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
        else root / "outputs" / "ai_gen_vs_artists_muq_structure_label"
    )
    cache_dir = out_dir / "db_label_cache"
    for p, name in [
        (ai_dir, "AI_gen audio"),
        (artists_dir, "Artists audio"),
        (struct_ai_root, "AI_gen structure"),
        (struct_artists_root, "Artists structure"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"{name} directory not found: {p}")
    if artists_metadata_root is not None and not artists_metadata_root.exists():
        raise FileNotFoundError(f"Artists metadata directory not found: {artists_metadata_root}")

    include_labels = parse_labels(args.include_labels)
    exclude_labels = parse_labels(args.exclude_labels)
    ai_groups_filter = parse_labels(args.ai_groups)
    print(f"[info] include_labels={sorted(include_labels) if include_labels else '(all)'}")
    print(f"[info] exclude_labels={sorted(exclude_labels)}")
    if ai_groups_filter:
        print(f"[info] ai_groups_filter={sorted(ai_groups_filter)}")

    out_dir.mkdir(parents=True, exist_ok=True)

    embedder = MuQEmbedder(args.device, args.model)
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
    )
    label_segment_db = load_label_segment_db(label_to_cache)
    print(
        f"[info] loaded db labels={len(label_segment_db)} "
        f"segments={sum(chunk[0].shape[0] for items in label_segment_db.values() for chunk in items)}"
    )

    ai_json_files = sorted(struct_ai_root.rglob("*.json"))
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

        wav, _ = librosa.load(audio_path, sr=args.target_sr, mono=True)
        if wav.size == 0:
            skipped_tracks += 1
            continue

        track_preds: list[Prediction] = []
        for seg in segments:
            start = max(0, int(round(seg.start_sec * args.target_sr)))
            end = min(wav.shape[0], int(round(seg.end_sec * args.target_sr)))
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
                top_k=max(1, int(args.top_k_matches)),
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

    if not all_preds:
        raise RuntimeError("No predictions generated. Check structure json and audio mappings.")

    pred_csv = out_dir / "segment_label_artist_predictions.csv"
    topk_csv = out_dir / "segment_label_artist_topk_matches.csv"
    summary_csv = out_dir / "track_label_artist_summary.csv"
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


if __name__ == "__main__":
    main()
