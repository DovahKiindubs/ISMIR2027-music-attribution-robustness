from __future__ import annotations

import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np

MIN_SAFE_SAMPLES = 2048


def register_local_clap(project_root: Path) -> None:
    source = project_root / "embedding" / "CLAP" / "src"
    if not source.is_dir():
        raise FileNotFoundError(f"local CLAP source directory not found: {source}")
    source_text = str(source)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CLAPAudioEncoder:
    """Thin adapter around the repository's LAION-CLAP checkpoint."""

    name = "laion-clap"
    checkpoint_name = "630k-audioset-best.pt"
    dimension = 512

    def __init__(
        self,
        *,
        project_root: Path,
        device: str | None,
        unsafe_weights: bool,
    ) -> None:
        register_local_clap(project_root)
        import laion_clap  # type: ignore
        import torch

        if not hasattr(np.random, "integers"):
            np.random.integers = np.random.randint  # type: ignore[attr-defined]

        numpy_scalars: list[object] = []
        try:
            numpy_scalars.append(np._core.multiarray.scalar)  # type: ignore[attr-defined]
        except AttributeError:
            pass
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=DeprecationWarning, message=r".*numpy.core.*"
            )
            try:
                numpy_scalars.append(np.core.multiarray.scalar)  # type: ignore[attr-defined]
            except AttributeError:
                pass

        if unsafe_weights:
            original_torch_load = torch.load

            def torch_load_unsafe(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original_torch_load(*args, **kwargs)

            torch.load = torch_load_unsafe  # type: ignore[assignment]

        requested_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is false"
            )

        torch.set_grad_enabled(False)
        self.device = requested_device
        self.model = laion_clap.CLAP_Module(
            enable_fusion=False, device=requested_device
        )
        if numpy_scalars:
            with torch.serialization.safe_globals(numpy_scalars):
                self.model.load_ckpt()
        else:
            self.model.load_ckpt()
        checkpoint_path = (
            Path(laion_clap.__file__).resolve().parent / self.checkpoint_name
        )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"loaded CLAP checkpoint is not present: {checkpoint_path}"
            )
        self.checkpoint_sha256 = _sha256(checkpoint_path)

    def embed_waveform(self, waveform: np.ndarray) -> np.ndarray:
        array = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if array.size < MIN_SAFE_SAMPLES:
            array = np.pad(array, (0, MIN_SAFE_SAMPLES - array.size), mode="constant")
        embedding = self.model.get_audio_embedding_from_data(
            x=[array], use_tensor=False
        )
        output = np.asarray(embedding, dtype=np.float32)
        if output.ndim == 2 and output.shape[0] >= 1:
            output = output[0]
        output = output.reshape(-1)
        if output.shape[0] != self.dimension:
            raise ValueError(
                f"unexpected CLAP embedding dimension: {output.shape[0]} "
                f"(expected {self.dimension})"
            )
        return output
