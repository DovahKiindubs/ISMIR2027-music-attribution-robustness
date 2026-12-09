from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from music_attribution.data.query_cache import QueryEmbeddingCache
from music_attribution.scorers.common import (
    IDENTITY_OUTPUT_FIELDS,
    identity_row,
    topk_indices,
    write_csv_atomic,
)


@dataclass(frozen=True)
class PCAModel:
    mean: np.ndarray
    components: np.ndarray
    explained_variance: np.ndarray
    whiten: bool

    def transform(self, vector: np.ndarray) -> np.ndarray:
        projected = (
            np.asarray(vector, dtype=np.float64) - self.mean
        ) @ self.components.T
        if self.whiten:
            projected = projected / np.sqrt(self.explained_variance + 1e-12)
        return projected


@dataclass(frozen=True)
class GMMPack:
    label: str
    artists: tuple[str, ...]
    n_train: np.ndarray
    components_per_artist: np.ndarray
    log_weights: np.ndarray
    means: np.ndarray
    precision: np.ndarray
    log_normalizer: np.ndarray

    @property
    def covariance_type(self) -> str:
        return "full" if self.precision.ndim == 4 else "diag"


def load_pca(directory: Path) -> PCAModel:
    path = directory / "pca.npz"
    if not path.is_file():
        raise FileNotFoundError(f"GMM PCA cache missing: {path}")
    with np.load(path) as data:
        return PCAModel(
            mean=np.asarray(data["mean"], dtype=np.float64),
            components=np.asarray(data["components"], dtype=np.float64),
            explained_variance=np.asarray(data["explained_variance"], dtype=np.float64),
            whiten=bool(data["whiten"]),
        )


def _prepare_pack(
    *,
    label: str,
    artists: tuple[str, ...],
    weights: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
    components_per_artist: np.ndarray,
    n_train: np.ndarray,
) -> GMMPack:
    artist_count, max_components = weights.shape
    dimension = means.shape[-1]
    if len(artists) != artist_count:
        raise ValueError(
            f"GMM artist mismatch for label={label}: "
            f"models={artist_count} artists={len(artists)}"
        )
    mask = np.arange(max_components)[None, :] < components_per_artist[:, None]
    safe_weights = np.where(mask, np.maximum(weights, 1e-300), 1.0)
    log_weights = np.where(mask, np.log(safe_weights), -np.inf)

    if variances.ndim == 4:
        signs, log_determinants = np.linalg.slogdet(variances)
        if np.any((signs <= 0) & mask):
            raise ValueError(f"non-positive full covariance for label={label}")
        log_normalizer = -0.5 * (dimension * np.log(2.0 * np.pi) + log_determinants)
        log_normalizer = np.where(mask, log_normalizer, 0.0)
        precision = np.linalg.inv(variances)
    elif variances.ndim == 3:
        safe_variances = np.where(
            mask[..., None],
            np.maximum(variances, 1e-12),
            1.0,
        )
        log_normalizer = -0.5 * np.log(2.0 * np.pi * safe_variances).sum(axis=-1)
        log_normalizer = np.where(mask, log_normalizer, 0.0)
        precision = 1.0 / safe_variances
    else:
        raise ValueError(
            f"unsupported covariance shape for label={label}: {variances.shape}"
        )

    return GMMPack(
        label=label,
        artists=artists,
        n_train=n_train,
        components_per_artist=components_per_artist,
        log_weights=log_weights,
        means=means,
        precision=precision,
        log_normalizer=log_normalizer,
    )


def load_gmm_cache(directory: Path) -> tuple[PCAModel, dict[str, GMMPack]]:
    pca = load_pca(directory)
    index_path = directory / "index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"GMM index missing: {index_path}")
    packs: dict[str, GMMPack] = {}
    with index_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            label = row["label"].strip().lower()
            artists_path = directory / row["artists_path"]
            model_path = directory / row["gmm_path"]
            with artists_path.open("r", encoding="utf-8", newline="") as artist_handle:
                artists = tuple(
                    item["artist"] for item in csv.DictReader(artist_handle)
                )
            with np.load(model_path) as data:
                pack = _prepare_pack(
                    label=label,
                    artists=artists,
                    weights=np.asarray(data["weights"], dtype=np.float64),
                    means=np.asarray(data["means"], dtype=np.float64),
                    variances=np.asarray(data["variances"], dtype=np.float64),
                    components_per_artist=np.asarray(data["K"], dtype=np.int64),
                    n_train=np.asarray(data["n_train"], dtype=np.int64),
                )
            packs[label] = pack
    if not packs:
        raise ValueError(f"GMM cache contains no labels: {directory}")
    return pca, packs


def score_gmm(pack: GMMPack, projected: np.ndarray) -> np.ndarray:
    difference = projected[None, None, :] - pack.means
    if pack.precision.ndim == 4:
        mahalanobis = np.einsum(
            "aki,akij,akj->ak",
            difference,
            pack.precision,
            difference,
        )
    else:
        mahalanobis = (difference * difference * pack.precision).sum(axis=-1)
    component_log_likelihood = pack.log_normalizer - 0.5 * mahalanobis
    return logsumexp(pack.log_weights + component_log_likelihood, axis=-1)


def score_gmms(
    query_cache: QueryEmbeddingCache,
    gmm_cache: Path,
    output_dir: Path,
    *,
    top_k: int,
    posterior_temperature: float,
) -> tuple[int, int, str]:
    if posterior_temperature <= 0:
        raise ValueError("posterior_temperature must be positive")
    pca, packs = load_gmm_cache(gmm_cache)
    prediction_rows: list[dict[str, object]] = []
    ranking_rows: list[dict[str, object]] = []
    skipped = 0
    covariance_types = {pack.covariance_type for pack in packs.values()}
    covariance_type = ",".join(sorted(covariance_types))

    for segment, embedding in zip(query_cache.segments, query_cache.embeddings):
        pack = packs.get(segment.label)
        if pack is None:
            skipped += 1
            continue
        projected = pca.transform(embedding)
        likelihoods = score_gmm(pack, projected)
        posterior = np.exp(
            likelihoods / posterior_temperature
            - logsumexp(likelihoods / posterior_temperature)
        )
        order = topk_indices(likelihoods, top_k)
        base = identity_row(segment)
        for rank, index in enumerate(order, start=1):
            ranking_rows.append(
                {
                    **base,
                    "rank": rank,
                    "artist": pack.artists[int(index)],
                    "loglik": f"{float(likelihoods[index]):.8f}",
                    "posterior": f"{float(posterior[index]):.8f}",
                    "n_train": int(pack.n_train[index]),
                    "k_components": int(pack.components_per_artist[index]),
                    "num_artist_candidates": int(likelihoods.size),
                }
            )

        best = int(order[0])
        second = int(order[1]) if order.size > 1 else -1
        third = int(order[2]) if order.size > 2 else -1
        second_likelihood = float(likelihoods[second]) if second >= 0 else float("nan")
        prediction_rows.append(
            {
                **base,
                "best_artist": pack.artists[best],
                "best_loglik": f"{float(likelihoods[best]):.8f}",
                "best_posterior": f"{float(posterior[best]):.8f}",
                "second_artist": pack.artists[second] if second >= 0 else "",
                "second_loglik": (f"{second_likelihood:.8f}" if second >= 0 else ""),
                "third_artist": pack.artists[third] if third >= 0 else "",
                "third_loglik": (
                    f"{float(likelihoods[third]):.8f}" if third >= 0 else ""
                ),
                "margin": (
                    f"{float(likelihoods[best] - second_likelihood):.8f}"
                    if second >= 0
                    else ""
                ),
                "num_artist_candidates": int(likelihoods.size),
            }
        )

    prediction_fields = [
        *IDENTITY_OUTPUT_FIELDS,
        "best_artist",
        "best_loglik",
        "best_posterior",
        "second_artist",
        "second_loglik",
        "third_artist",
        "third_loglik",
        "margin",
        "num_artist_candidates",
    ]
    ranking_fields = [
        *IDENTITY_OUTPUT_FIELDS,
        "rank",
        "artist",
        "loglik",
        "posterior",
        "n_train",
        "k_components",
        "num_artist_candidates",
    ]
    write_csv_atomic(
        output_dir / "segment_predictions.csv",
        fields=prediction_fields,
        rows=prediction_rows,
    )
    write_csv_atomic(
        output_dir / "segment_rankings.csv",
        fields=ranking_fields,
        rows=ranking_rows,
    )
    return len(prediction_rows), skipped, covariance_type
