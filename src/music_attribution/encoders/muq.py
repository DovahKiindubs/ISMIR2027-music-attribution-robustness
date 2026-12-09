from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np


MIN_SAFE_SAMPLES = 2048
MUQ_SAMPLE_RATE = 24_000
DEFAULT_MUQ_MODEL = "OpenMuQ/MuQ-large-msd-iter"
RESAMPLE_METHOD = "sinc_interp_hann"
RESAMPLE_LOWPASS_FILTER_WIDTH = 6
RESAMPLE_ROLLOFF = 0.99


def configure_transformers_compatibility(model) -> None:
    """Fill config fields MuQ's EasyDict lacks in recent Transformers."""
    conformer = getattr(getattr(model, "model", None), "conformer", None)
    config = getattr(conformer, "config", None)
    if config is None:
        raise RuntimeError("loaded MuQ model has no Conformer configuration")
    if getattr(config, "_attn_implementation", None) is None:
        config._attn_implementation = "eager"


def register_local_muq(project_root: Path) -> None:
    source = project_root / "embedding" / "MuQ" / "src"
    if not source.is_dir():
        raise FileNotFoundError(f"local MuQ source directory not found: {source}")
    source_text = str(source)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _content_id(path: Path) -> str:
    resolved_name = path.resolve().name.lower()
    if len(resolved_name) == 64 and all(c in "0123456789abcdef" for c in resolved_name):
        return resolved_name
    return _sha256(path)


def _checkpoint_bundle_sha256(snapshot: Path) -> str:
    weights = sorted(
        path
        for pattern in ("*.safetensors", "*.bin", "*.pt", "*.pth")
        for path in snapshot.rglob(pattern)
        if path.is_file()
    )
    if not weights:
        raise FileNotFoundError(f"no MuQ weight file found under checkpoint: {snapshot}")
    digest = hashlib.sha256()
    for path in weights:
        digest.update(path.relative_to(snapshot).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(_content_id(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _resolve_checkpoint(model_name: str, revision: str | None) -> tuple[Path, str]:
    local = Path(model_name).expanduser()
    if local.is_dir():
        if revision:
            raise ValueError("--muq-revision cannot be used with a local MuQ checkpoint")
        return local.resolve(), "local"

    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(repo_id=model_name, revision=revision or None)
    ).resolve()
    resolved_revision = (
        snapshot.name if snapshot.parent.name == "snapshots" else (revision or "unknown")
    )
    return snapshot, resolved_revision


class MuQAudioEncoder:
    """MuQ adapter shared by frozen query extraction and white-box attacks."""

    name = "muq"
    dimension = 1024

    def __init__(
        self,
        *,
        project_root: Path,
        device: str | None,
        model_name: str = DEFAULT_MUQ_MODEL,
        revision: str | None = None,
        input_sample_rate: int = MUQ_SAMPLE_RATE,
    ) -> None:
        register_local_muq(project_root)
        import torch
        import torchaudio
        import transformers
        from muq import MuQ  # type: ignore

        requested_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

        snapshot, resolved_revision = _resolve_checkpoint(model_name, revision)
        self.checkpoint_name = model_name
        self.checkpoint_revision = resolved_revision
        self.checkpoint_sha256 = _checkpoint_bundle_sha256(snapshot)
        self.checkpoint_path = snapshot
        self.torch_device = torch.device(requested_device)
        self.device = str(self.torch_device)
        self.input_sample_rate = int(input_sample_rate)
        self.native_sample_rate = MUQ_SAMPLE_RATE
        self.resampler_name = "torchaudio.transforms.Resample"
        self.resample_method = RESAMPLE_METHOD
        self.resample_lowpass_filter_width = RESAMPLE_LOWPASS_FILTER_WIDTH
        self.resample_rolloff = RESAMPLE_ROLLOFF
        if self.input_sample_rate <= 0:
            raise ValueError("input_sample_rate must be positive")
        self.resampler = (
            torchaudio.transforms.Resample(
                orig_freq=self.input_sample_rate,
                new_freq=self.native_sample_rate,
                resampling_method=self.resample_method,
                lowpass_filter_width=self.resample_lowpass_filter_width,
                rolloff=self.resample_rolloff,
            ).to(self.torch_device)
            if self.input_sample_rate != self.native_sample_rate
            else None
        )
        self.model = MuQ.from_pretrained(str(snapshot)).to(self.torch_device).eval()
        configure_transformers_compatibility(self.model)
        self.runtime_torch = torch.__version__
        self.runtime_torchaudio = torchaudio.__version__
        self.runtime_transformers = transformers.__version__
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def _waveform_tensor(self, waveform):
        import torch
        import torch.nn.functional as F

        if isinstance(waveform, np.ndarray):
            tensor = torch.as_tensor(waveform, dtype=torch.float32, device=self.torch_device)
        else:
            tensor = waveform.to(self.torch_device, dtype=torch.float32)
        tensor = tensor.reshape(-1)
        if self.resampler is not None:
            tensor = self.resampler(tensor)
        if tensor.numel() < MIN_SAFE_SAMPLES:
            tensor = F.pad(tensor, (0, MIN_SAFE_SAMPLES - int(tensor.numel())))
        return tensor

    def embed_waveform(self, waveform: np.ndarray) -> np.ndarray:
        import torch

        tensor = self._waveform_tensor(waveform)
        # Conformer caches rotary embeddings, and MelSTFT.to() moves buffers.
        # These tensors must remain usable by a subsequent autograd forward.
        with torch.no_grad():
            output = self.model(tensor.unsqueeze(0), output_hidden_states=False)
            pooled = output.last_hidden_state.mean(dim=1)[0]
        embedding = pooled.detach().cpu().numpy().astype(np.float32, copy=False)
        if embedding.shape != (self.dimension,):
            raise ValueError(
                f"unexpected MuQ embedding shape: {embedding.shape} "
                f"(expected {(self.dimension,)})"
            )
        return embedding

    def embed_tensor(self, waveform):
        """Return a normalized MuQ embedding while preserving waveform gradients.

        MuQ's public preprocessing helpers use ``torch.no_grad``. This method
        performs the same operations directly so the FIR waveform remains in
        the autograd graph while the frozen model parameters stay gradient-free.
        """
        import torch
        import torch.nn.functional as F

        tensor = self._waveform_tensor(waveform)
        backbone = self.model.model
        feature_layer = backbone.preprocessor_melspec_2048.to(self.torch_device)
        features = feature_layer(tensor.unsqueeze(0).float())[..., :-1]
        mean = torch.as_tensor(
            backbone.stat["melspec_2048_mean"],
            dtype=features.dtype,
            device=features.device,
        )
        std = torch.as_tensor(
            backbone.stat["melspec_2048_std"],
            dtype=features.dtype,
            device=features.device,
        )
        features = (features - mean) / std
        _, hidden_states, _ = backbone.encoder(
            features,
            attention_mask=None,
            is_features_only=True,
        )
        pooled = hidden_states[-1].mean(dim=1)[0]
        if pooled.shape != (self.dimension,):
            raise ValueError(
                f"unexpected differentiable MuQ embedding shape: {tuple(pooled.shape)}"
            )
        return F.normalize(pooled, dim=-1)


class GradientMuQ:
    """Attack-facing MuQ wrapper with matching NumPy and tensor interfaces."""

    def __init__(
        self,
        *,
        project_root: Path,
        device: str | None,
        model_name: str = DEFAULT_MUQ_MODEL,
        revision: str | None = None,
        input_sample_rate: int = MUQ_SAMPLE_RATE,
    ) -> None:
        self.wrapper = MuQAudioEncoder(
            project_root=project_root,
            device=device,
            model_name=model_name,
            revision=revision,
            input_sample_rate=input_sample_rate,
        )
        self.model = self.wrapper.model
        self.device = self.wrapper.torch_device
        self.checkpoint_name = self.wrapper.checkpoint_name
        self.checkpoint_revision = self.wrapper.checkpoint_revision
        self.checkpoint_sha256 = self.wrapper.checkpoint_sha256

    def embed_numpy(self, waveform: np.ndarray, crop_seed: int | None = None) -> np.ndarray:
        del crop_seed
        embedding = self.wrapper.embed_waveform(waveform)
        norm = float(np.linalg.norm(embedding))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("zero or invalid MuQ embedding")
        return (embedding / norm).astype(np.float32, copy=False)

    def embed_tensor(self, waveform, crop_seed: int | None = None):
        del crop_seed
        return self.wrapper.embed_tensor(waveform)

    def assert_forward_equivalence(
        self,
        waveform: np.ndarray,
        *,
        atol: float = 2e-5,
        rtol: float = 2e-4,
    ) -> None:
        import torch

        expected = self.embed_numpy(waveform)
        with torch.no_grad():
            actual = self.embed_tensor(
                torch.as_tensor(waveform, dtype=torch.float32, device=self.device)
            ).detach().cpu().numpy()
        if not np.allclose(expected, actual, atol=atol, rtol=rtol):
            max_error = float(np.max(np.abs(expected - actual)))
            raise RuntimeError(
                "differentiable MuQ forward does not match the official clean forward: "
                f"max_abs_error={max_error:.3e}"
            )
