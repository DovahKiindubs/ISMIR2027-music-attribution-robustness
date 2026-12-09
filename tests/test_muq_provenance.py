import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from music_attribution.data.provenance import check_attack_provenance, manifest_provenance
from test_generate_shared_targets import frozen_provenance


class MuQProvenanceTest(unittest.TestCase):
    def test_missing_or_mixed_manifest_provenance_is_rejected(self):
        frozen = frozen_provenance()
        self.assertEqual(manifest_provenance([frozen, frozen]), frozen)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            manifest_provenance([{"encoder": "muq"}])
        with self.assertRaisesRegex(ValueError, "mixes"):
            manifest_provenance([frozen, {**frozen, "query_metadata_sha256": "d" * 64}])

    def test_changed_weights_revision_or_preprocessing_rejected(self):
        frozen = frozen_provenance()
        embedder = SimpleNamespace(
            checkpoint_revision=frozen["encoder_checkpoint_revision"],
            checkpoint_sha256=frozen["encoder_checkpoint_sha256"],
            wrapper=SimpleNamespace(native_sample_rate=24000,
                resampler_name="torchaudio.transforms.Resample",
                resample_method="sinc_interp_hann", resample_lowpass_filter_width=6,
                resample_rolloff=0.99, runtime_torch="2.5.1+cu121",
                runtime_torchaudio="2.5.1+cu121", runtime_transformers="4.57.6"))
        check_attack_provenance(frozen, embedder, 48000)
        for field in ("encoder_checkpoint_sha256", "encoder_checkpoint_revision",
                      "target_sample_rate", "encoder_resample_rolloff"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "frozen MuQ query"):
                check_attack_provenance({**frozen, field: "different"}, embedder, 48000)
