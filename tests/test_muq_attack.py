import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from music_attribution.attacks.budgeted import build_embedder
from test_generate_shared_targets import frozen_provenance


class MuQAttackBindingTest(unittest.TestCase):
    def setUp(self):
        frozen = frozen_provenance()
        self.args = SimpleNamespace(encoder="muq", device="cpu", target_sr=48000,
            muq_model=frozen["encoder_checkpoint"], muq_revision=None,
            query_provenance=frozen)
        self.embedder = SimpleNamespace(
            checkpoint_revision=frozen["encoder_checkpoint_revision"],
            checkpoint_sha256=frozen["encoder_checkpoint_sha256"],
            wrapper=SimpleNamespace(native_sample_rate=24000,
                resampler_name="torchaudio.transforms.Resample",
                resample_method="sinc_interp_hann", resample_lowpass_filter_width=6,
                resample_rolloff=0.99, runtime_torch="2.5.1+cu121",
                runtime_torchaudio="2.5.1+cu121", runtime_transformers="4.57.6"))

    def test_default_loads_frozen_revision(self):
        with patch("music_attribution.encoders.muq.GradientMuQ", return_value=self.embedder) as load:
            self.assertIs(build_embedder(self.args, None), self.embedder)
            self.assertEqual(load.call_args.kwargs["revision"],
                             self.args.query_provenance["encoder_checkpoint_revision"])

    def test_explicit_different_revision_is_rejected(self):
        self.args.muq_revision = "other-revision"
        self.embedder.checkpoint_revision = "d" * 40
        with patch("music_attribution.encoders.muq.GradientMuQ", return_value=self.embedder):
            with self.assertRaisesRegex(ValueError, "frozen MuQ query"):
                build_embedder(self.args, None)

    def test_same_rank_would_not_allow_changed_weights(self):
        self.embedder.checkpoint_sha256 = "d" * 64
        with patch("music_attribution.encoders.muq.GradientMuQ", return_value=self.embedder):
            with self.assertRaisesRegex(ValueError, "encoder_checkpoint_sha256"):
                build_embedder(self.args, None)
