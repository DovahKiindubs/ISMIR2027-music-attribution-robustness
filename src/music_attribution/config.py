from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    explicit = os.environ.get("MUSIC_ATTRIBUTION_ROOT")
    origins = [Path(explicit)] if explicit else [start or Path.cwd()]
    if start is None and not explicit:
        origins.append(Path(__file__).resolve().parent)
    for origin in origins:
        current = origin.expanduser().resolve()
        for candidate in (current, *current.parents):
            if ((candidate / "pyproject.toml").is_file()
                    and (candidate / "src/music_attribution").is_dir()
                    and (candidate / "experiments/robustness_v2").is_dir()):
                return candidate
    raise RuntimeError("cannot locate research checkout; set MUSIC_ATTRIBUTION_ROOT")


@dataclass(frozen=True)
class ExperimentPaths:
    root: Path

    @classmethod
    def discover(cls, start: Path | None = None) -> ExperimentPaths:
        return cls(root=find_project_root(start))

    @property
    def query_audio(self) -> Path:
        return self.root / "datasets" / "AI_gen" / "audios"

    @property
    def query_structures(self) -> Path:
        return self.root / "datasets" / "AI_gen" / "structure"

    @property
    def source_manifest(self) -> Path:
        return self.root / "datasets" / "AI_gen" / "manifest.csv"

    @property
    def identity_index(self) -> Path:
        return (
            self.root
            / "experiments"
            / "robustness_v2"
            / "manifests"
            / "ai_gen_identity.csv"
        )

    @property
    def lastfm_root(self) -> Path:
        return self.root / "datasets" / "last_fm"

    @property
    def lastfm_embeddings(self) -> Path:
        return self.lastfm_root / "embeddings"

    @property
    def mean_prototypes(self) -> Path:
        return self.lastfm_root / "mean_prototype"

    @property
    def gmm_diag(self) -> Path:
        return self.lastfm_root / "gmm_diag_prototype"

    @property
    def gmm_full(self) -> Path:
        return self.lastfm_root / "gmm_full_prototype"

    @property
    def query_cache(self) -> Path:
        # Preserve the cache used by the frozen CLAP/MuQ launchers.
        return self.root / "datasets" / "AI_gen" / "embeddings"

    @property
    def clean_results(self) -> Path:
        return self.root / "outputs" / "robustness_v2" / "clean"
