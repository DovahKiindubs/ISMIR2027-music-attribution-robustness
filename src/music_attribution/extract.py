from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

import numpy as np

from music_attribution.data.query_cache import (
    QuerySegment,
    normalize_vector,
    sha256_file,
    write_query_cache,
)
from music_attribution.data.segments import (
    load_structure_segments,
    parse_label_set,
    read_identity_index,
    resolve_audio_path,
    resolve_structure_path,
)


class AudioEncoder(Protocol):
    name: str
    checkpoint_name: str
    checkpoint_sha256: str
    dimension: int
    device: str

    def embed_waveform(self, waveform: np.ndarray) -> np.ndarray: ...


@contextmanager
def numpy_seed(seed: int):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def extract_query_embeddings(
    *,
    encoder: AudioEncoder,
    audio_root: Path,
    structure_root: Path,
    identity_index: Path,
    output_dir: Path,
    target_sample_rate: int,
    crop_seed: int,
    include_labels: str,
    exclude_labels: str,
    overwrite: bool,
    git_commit: str,
    max_tracks: int,
) -> tuple[int, int]:
    import librosa

    identities = read_identity_index(identity_index)
    total_identity_tracks = len(identities)
    if max_tracks > 0:
        identities = identities[:max_tracks]
    include = parse_label_set(include_labels)
    exclude = parse_label_set(exclude_labels)
    embeddings: list[np.ndarray] = []
    records: list[QuerySegment] = []
    skipped_segments = 0
    label_counts: Counter[str] = Counter()
    total_duration_seconds = 0.0

    for track_number, identity in enumerate(identities, start=1):
        audio_path = resolve_audio_path(audio_root, identity)
        structure_path = resolve_structure_path(structure_root, identity)
        waveform, _ = librosa.load(audio_path, sr=target_sample_rate, mono=True)
        if waveform.size == 0:
            raise ValueError(f"decoded empty audio: {audio_path}")

        segments = load_structure_segments(
            structure_path,
            include_labels=include,
            exclude_labels=exclude,
        )
        for segment in segments:
            start_sample = max(0, round(segment.start_seconds * target_sample_rate))
            end_sample = min(
                waveform.shape[0],
                round(segment.end_seconds * target_sample_rate),
            )
            if end_sample <= start_sample:
                skipped_segments += 1
                continue
            piece = waveform[start_sample:end_sample]
            if piece.size == 0:
                skipped_segments += 1
                continue

            with numpy_seed(crop_seed):
                embedding = normalize_vector(encoder.embed_waveform(piece))
            row_index = len(records)
            embeddings.append(embedding)
            label_counts[segment.label] += 1
            total_duration_seconds += segment.duration_seconds
            records.append(
                QuerySegment(
                    row_index=row_index,
                    segment_id=f"{identity.track_id}::seg_{segment.index:04d}",
                    dataset_id=identity.dataset_id,
                    track_id=identity.track_id,
                    prompt_id=identity.prompt_id,
                    generation_id=identity.generation_id,
                    genre_id=identity.genre_id,
                    genre=identity.genre,
                    style_anchor=identity.style_anchor,
                    generation_version=identity.generation_version,
                    song_id=identity.song_id,
                    source_title=identity.source_title,
                    generated_title=identity.generated_title,
                    audio_relpath=identity.audio_relpath,
                    structure_relpath=identity.structure_relpath,
                    segment_idx=segment.index,
                    label=segment.label,
                    start_sec=segment.start_seconds,
                    end_sec=segment.end_seconds,
                    duration_sec=segment.duration_seconds,
                )
            )

        if track_number % 10 == 0 or track_number == len(identities):
            print(
                f"[extract] tracks={track_number}/{len(identities)} "
                f"segments={len(records)} skipped={skipped_segments}",
                flush=True,
            )

    if not embeddings:
        raise RuntimeError("no query embeddings were generated")
    matrix = np.stack(embeddings, axis=0).astype(np.float32, copy=False)
    write_query_cache(
        output_dir,
        embeddings=matrix,
        segments=records,
        metadata={
            "encoder": encoder.name,
            "encoder_checkpoint": encoder.checkpoint_name,
            "encoder_checkpoint_revision": getattr(
                encoder, "checkpoint_revision", ""
            ),
            "encoder_checkpoint_sha256": encoder.checkpoint_sha256,
            "encoder_device": encoder.device,
            "encoder_native_sample_rate": getattr(
                encoder, "native_sample_rate", target_sample_rate
            ),
            "encoder_resampler": getattr(encoder, "resampler_name", ""),
            "encoder_resample_method": getattr(encoder, "resample_method", ""),
            "encoder_resample_lowpass_filter_width": getattr(
                encoder, "resample_lowpass_filter_width", ""
            ),
            "encoder_resample_rolloff": getattr(
                encoder, "resample_rolloff", ""
            ),
            "encoder_runtime_torch": getattr(encoder, "runtime_torch", ""),
            "encoder_runtime_torchaudio": getattr(
                encoder, "runtime_torchaudio", ""
            ),
            "encoder_runtime_transformers": getattr(
                encoder, "runtime_transformers", ""
            ),
            "target_sample_rate": target_sample_rate,
            "crop_seed": crop_seed,
            "include_labels": sorted(include),
            "exclude_labels": sorted(exclude),
            "identity_index": str(identity_index),
            "identity_index_sha256": sha256_file(identity_index),
            "audio_root": str(audio_root),
            "structure_root": str(structure_root),
            "num_tracks": len(identities),
            "total_identity_tracks": total_identity_tracks,
            "max_tracks": max_tracks,
            "skipped_segments": skipped_segments,
            "label_counts": dict(sorted(label_counts.items())),
            "total_segment_duration_seconds": total_duration_seconds,
            "git_commit": git_commit,
        },
        overwrite=overwrite,
    )
    return len(identities), len(records)
