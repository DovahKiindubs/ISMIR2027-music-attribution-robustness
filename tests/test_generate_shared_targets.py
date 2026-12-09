from __future__ import annotations

import csv
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from music_attribution.data.targets import (
    IDENTITY_FIELDS,
    SCORERS,
    _scorer_directories,
    build_manifest,
)
from music_attribution.data.validate_query import validate


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_float32_npy(path: Path, shape: tuple[int, ...]) -> None:
    header = repr({"descr": "<f4", "fortran_order": False, "shape": shape})
    prefix_size = 6 + 2 + 2
    padding = 16 - ((prefix_size + len(header) + 1) % 16)
    encoded = (header + " " * padding + "\n").encode("latin1")
    size = 1
    for dimension in shape:
        size *= dimension
    path.write_bytes(
        b"\x93NUMPY"
        + bytes((1, 0))
        + struct.pack("<H", len(encoded))
        + encoded
        + b"\0" * (size * 4)
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_provenance():
    return {
        "encoder": "muq", "encoder_checkpoint": "OpenMuQ/MuQ-large-msd-iter",
        "encoder_checkpoint_revision": "a" * 40,
        "encoder_checkpoint_sha256": "b" * 64,
        "query_metadata_sha256": "c" * 64,
        "target_sample_rate": "48000", "encoder_native_sample_rate": "24000",
        "encoder_resampler": "torchaudio.transforms.Resample",
        "encoder_resample_method": "sinc_interp_hann",
        "encoder_resample_lowpass_filter_width": "6",
        "encoder_resample_rolloff": "0.99",
    }


def write_muq_run(directory):
    provenance = frozen_provenance()
    (directory / "run.json").write_text(json.dumps({
        "query_provenance": provenance,
        "query_metadata_sha256": provenance["query_metadata_sha256"],
        "predictions_sha256": file_sha256(directory / "segment_predictions.csv"),
        "rankings_sha256": file_sha256(directory / "segment_rankings.csv"),
    }))


class GenerateSharedTargetsTest(unittest.TestCase):
    def test_clap_manifest_retains_legacy_bytes(self):
        # Golden digest from the pre-MuQ generator with these inputs.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = {key: "value" for key in IDENTITY_FIELDS}
            base["segment_id"] = "track::seg_0001"
            for scorer in SCORERS:
                directory = root / f"clap_{scorer}"
                write_csv(directory / "segment_predictions.csv", [
                    dict(base, best_artist="A", best_score="1", margin=".1")])
                write_csv(directory / "segment_rankings.csv", [
                    dict(base, rank=str(i), artist=artist, score=str(1-i/1000), n_train="10")
                    for i, artist in [(1, "A"), (2, "B"), (100, "C")]])
            build_manifest(clean_root=root, output_path=root / "targets.csv",
                           summary_path=root / "summary.json", selection_seed="E02-local-v2")
            self.assertEqual(file_sha256(root / "targets.csv"),
                "59544559be3cc4e1a29c1da7d17069ac670f9608269a01974206de37420d8ad2")

    def test_clap_directory_defaults_remain_supported(self) -> None:
        self.assertEqual(
            _scorer_directories("clap"),
            {
                "proto": "clap_proto",
                "gmm_diag": "clap_gmm_diag",
                "gmm_full": "clap_gmm_full",
            },
        )

    def test_muq_uses_encoder_local_rankings(self) -> None:
        identity = {
            "dataset_id": "AI_gen",
            "track_id": "track-1",
            "prompt_id": "prompt-1",
            "generation_id": "generation-1",
            "genre_id": "genre-1",
            "genre": "genre",
            "style_anchor": "anchor",
            "generation_version": "1",
            "song_id": "song-1",
            "source_title": "source",
            "generated_title": "generated",
            "audio_relpath": "genre/track.wav",
            "structure_relpath": "genre/track.json",
            "segment_id": "track-1::seg_0001",
            "segment_idx": "1",
            "label": "chorus",
            "start_sec": "0.0",
            "end_sec": "10.0",
            "duration_sec": "10.0",
        }
        self.assertEqual(set(identity), set(IDENTITY_FIELDS))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clean_root = root / "clean"
            for scorer_index, scorer in enumerate(SCORERS):
                prediction = {
                    **identity,
                    "best_artist": f"artist_{scorer_index:02d}_001",
                    "best_score": "1.0",
                    "margin": "0.1",
                }
                rankings = [
                    {
                        **identity,
                        "rank": str(rank),
                        "artist": f"artist_{scorer_index:02d}_{rank:03d}",
                        "score": f"{1.0 - rank / 1000.0:.6f}",
                        "n_train": str(10 + rank),
                    }
                    for rank in range(1, 501)
                ]
                directory = clean_root / f"muq_{scorer}"
                write_csv(directory / "segment_predictions.csv", [prediction])
                write_csv(directory / "segment_rankings.csv", rankings)
                write_muq_run(directory)

            output = root / "E06_muq_targets.csv"
            summary = root / "E06_muq_targets.summary.json"
            payload = build_manifest(
                clean_root=clean_root,
                output_path=output,
                summary_path=summary,
                selection_seed="E06-test",
                encoder="muq",
            )

            with output.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6)
            self.assertEqual({row["encoder"] for row in rows}, {"muq"})
            for row in rows:
                self.assertEqual({key: row[key] for key in frozen_provenance()}, frozen_provenance())
            self.assertEqual({row["eligibility"] for row in rows}, {"eligible"})
            for row in rows:
                rank = int(row["target_clean_rank"])
                if row["target_class"] == "near":
                    self.assertLessEqual(2, rank)
                    self.assertLessEqual(rank, 10)
                else:
                    self.assertLessEqual(100, rank)
                    self.assertLessEqual(rank, 500)

            self.assertEqual(payload["protocol"]["encoder"], "muq")
            self.assertEqual(
                payload["protocol"]["scorer_directories"]["gmm_full"],
                "muq_gmm_full",
            )
            self.assertEqual(json.loads(summary.read_text())["num_manifest_rows"], 6)

            near_output = root / "E06_muq_near_targets.csv"
            near_summary = root / "E06_muq_near_targets.summary.json"
            near_payload = build_manifest(
                clean_root=clean_root,
                output_path=near_output,
                summary_path=near_summary,
                selection_seed="E06-test",
                encoder="muq",
                target_classes=("near",),
            )
            with near_output.open("r", encoding="utf-8", newline="") as handle:
                near_rows = list(csv.DictReader(handle))
            self.assertEqual(len(near_rows), 3)
            self.assertEqual({row["target_class"] for row in near_rows}, {"near"})
            self.assertEqual(near_payload["protocol"]["target_classes"], ["near"])

            # Identical segment IDs must not hide rankings from a different query.
            run_path = clean_root / "muq_gmm_full/run.json"
            original = run_path.read_text()
            run = json.loads(original)
            run["query_provenance"]["encoder_checkpoint_sha256"] = "d" * 64
            run_path.write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError, "same frozen query"):
                build_manifest(clean_root=clean_root, output_path=output,
                               summary_path=summary, encoder="muq")
            run_path.write_text(original)
            rankings_path = clean_root / "muq_gmm_full/segment_rankings.csv"
            rankings_path.write_text(rankings_path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                build_manifest(clean_root=clean_root, output_path=output,
                               summary_path=summary, encoder="muq")


class MuQQueryValidationTest(unittest.TestCase):
    def make_cache(self, root: Path) -> tuple[Path, Path]:
        cache = root / "cache"
        cache.mkdir()
        embeddings = cache / "embeddings.npy"
        write_float32_npy(embeddings, (1, 2))
        segments = cache / "segments.csv"
        segments.write_text("row_index,segment_id\n0,track::seg_0001\n", encoding="utf-8")
        clap_segments = root / "clap_segments.csv"
        clap_segments.write_bytes(segments.read_bytes())
        metadata = {
            "cache_version": 1,
            "encoder": "muq",
            "num_tracks": 1,
            "num_segments": 1,
            "embedding_dimension": 2,
            "skipped_segments": 0,
            "target_sample_rate": 48_000,
            "encoder_native_sample_rate": 24_000,
            "encoder_resampler": "torchaudio.transforms.Resample",
            "encoder_resample_method": "sinc_interp_hann",
            "encoder_resample_lowpass_filter_width": 6,
            "encoder_resample_rolloff": 0.99,
            "encoder_checkpoint_revision": "revision-1",
            "encoder_checkpoint_sha256": "a" * 64,
            "encoder_runtime_torch": "2.5.1+cu121",
            "encoder_runtime_torchaudio": "2.5.1+cu121",
            "encoder_runtime_transformers": "4.57.6",
            "embeddings_sha256": file_sha256(embeddings),
            "segments_sha256": file_sha256(segments),
        }
        (cache / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        return cache, clap_segments

    def test_valid_cache_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            cache, clap_segments = self.make_cache(Path(temporary))
            validate(
                cache,
                clap_segments,
                expected_tracks=1,
                expected_segments=1,
                expected_dimension=2,
            )

    def test_truncated_embedding_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            cache, clap_segments = self.make_cache(Path(temporary))
            embeddings = cache / "embeddings.npy"
            embeddings.write_bytes(embeddings.read_bytes()[:-4])
            metadata_path = cache / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["embeddings_sha256"] = file_sha256(embeddings)
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "truncated"):
                validate(
                    cache,
                    clap_segments,
                    expected_tracks=1,
                    expected_segments=1,
                    expected_dimension=2,
                )


if __name__ == "__main__":
    unittest.main()
