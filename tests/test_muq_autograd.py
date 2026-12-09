"""CPU regression for persistent tensors created by clean MuQ forwards.

Use a small cached backbone to exercise the real adapter without downloading
weights. The cache has the same lifetime as Conformer rotary embeddings.
"""
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from music_attribution.encoders.muq import (
    MuQAudioEncoder,
    configure_transformers_compatibility,
)


class Features:
    def to(self, device):
        return self

    def __call__(self, x):
        return torch.stack((x, x.square(), x.sin(), x.cos()), dim=1)


class CachedBackbone:
    def __init__(self):
        self.preprocessor_melspec_2048 = Features()
        self.stat = {"melspec_2048_mean": 0.1, "melspec_2048_std": 2.0}
        self.cache = None

    def encoder(self, features, **kwargs):
        hidden = features.transpose(1, 2)
        if self.cache is None or self.cache.shape[0] != hidden.shape[1]:
            self.cache = torch.arange(hidden.shape[1], dtype=hidden.dtype).cos()[:, None]
        result = hidden * self.cache
        return None, (result,), None


class CleanModel:
    def __init__(self):
        self.model = CachedBackbone()

    def __call__(self, x, **kwargs):
        features = self.model.preprocessor_melspec_2048(x)[..., :-1]
        features = (features - 0.1) / 2.0
        _, hidden, _ = self.model.encoder(features)
        return SimpleNamespace(last_hidden_state=hidden[-1])


class MuQAutogradTest(unittest.TestCase):
    def test_recent_transformers_config_is_completed(self):
        config = SimpleNamespace()
        model = SimpleNamespace(model=SimpleNamespace(
            conformer=SimpleNamespace(config=config)))
        configure_transformers_compatibility(model)
        self.assertEqual(config._attn_implementation, "eager")

    def test_clean_then_differentiable_forward_and_backward(self):
        adapter = MuQAudioEncoder.__new__(MuQAudioEncoder)
        adapter.torch_device = torch.device("cpu")
        adapter.resampler = None
        adapter.dimension = 4
        adapter.model = CleanModel()
        for length in (2200, 2600, 2600):
            waveform = np.linspace(-0.8, 0.6, length, dtype=np.float32)
            clean = adapter.embed_waveform(waveform)
            x = torch.tensor(waveform, requires_grad=True)
            embedding = adapter.embed_tensor(x)
            np.testing.assert_allclose(embedding.detach().numpy(), clean / np.linalg.norm(clean),
                                       atol=2e-6, rtol=2e-5)
            embedding[0].backward()
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0)
            self.assertFalse(torch.is_inference(adapter.model.model.cache))
