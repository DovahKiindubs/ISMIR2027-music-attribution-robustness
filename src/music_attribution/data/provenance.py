"""Portable query identity carried from clean scoring to MuQ attacks."""
from __future__ import annotations

FIELDS = (
    "encoder", "encoder_checkpoint", "encoder_checkpoint_revision",
    "encoder_checkpoint_sha256", "target_sample_rate",
    "encoder_native_sample_rate", "encoder_resampler",
    "encoder_resample_method", "encoder_resample_lowpass_filter_width",
    "encoder_resample_rolloff", "query_metadata_sha256",
)


def query_provenance(metadata: dict, metadata_sha256: str) -> dict[str, str]:
    values = {**metadata, "query_metadata_sha256": metadata_sha256}
    result = {key: str(values.get(key, "")) for key in FIELDS}
    if any(not result[key] or result[key] == "None" for key in FIELDS):
        raise ValueError("incomplete MuQ query provenance; regenerate clean scores/targets")
    if result["encoder"] != "muq":
        raise ValueError("MuQ query provenance requires encoder=muq")
    if result["encoder_checkpoint_revision"] == "unknown":
        raise ValueError("MuQ query checkpoint revision must be resolved")
    return result


def manifest_provenance(rows: list[dict]) -> dict[str, str]:
    if not rows:
        raise ValueError("empty MuQ manifest")
    frozen = query_provenance(rows[0], rows[0].get("query_metadata_sha256", ""))
    for row in rows[1:]:
        if query_provenance(row, row.get("query_metadata_sha256", "")) != frozen:
            raise ValueError("MuQ manifest mixes query/checkpoint provenance")
    return frozen


def check_attack_provenance(frozen: dict[str, str], embedder, sample_rate: int) -> None:
    wrapper = embedder.wrapper
    actual = {
        "encoder_checkpoint_revision": embedder.checkpoint_revision,
        "encoder_checkpoint_sha256": embedder.checkpoint_sha256,
        "target_sample_rate": sample_rate,
        "encoder_native_sample_rate": wrapper.native_sample_rate,
        "encoder_resampler": wrapper.resampler_name,
        "encoder_resample_method": wrapper.resample_method,
        "encoder_resample_lowpass_filter_width": wrapper.resample_lowpass_filter_width,
        "encoder_resample_rolloff": wrapper.resample_rolloff,
    }
    mismatches = {key: (frozen[key], str(value)) for key, value in actual.items()
                  if frozen[key] != str(value)}
    if mismatches:
        raise ValueError(f"attack differs from frozen MuQ query provenance: {mismatches}")
