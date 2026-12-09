"""Fit per-(artist, label) Gaussian Mixture Models on cached embeddings.

Reuses an existing CLAP or MuQ ``db_label_cache`` as input. For each
(artist, label) cell with enough samples it:

  1. Projects the cached embeddings through a single shared PCA (fit on all kept
     segments pooled across labels and artists) — keeps the basis consistent for
     real and AI inputs.
  2. Fits a diagonal- or full-covariance Gaussian Mixture with K chosen from a
     small candidate set (default {1, 2, 3, 4}) by BIC.

Persists the PCA, per-label GMM packs (one .npz per label), an `index.csv`, and
a `summary.csv` so the matching script can score AI_gen segments.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture



from music_attribution.reference.muq import (  # noqa: E402
    LabelCacheChunk,
    merge_artist_label_cache_shards,
    parse_labels,
    read_artist_label_cache_index,
    safe_stem,
)


GMM_INDEX_FIELDS = ["label", "gmm_path", "artists_path", "num_artists"]
GMM_ARTIST_FIELDS = [
    "artist_idx",
    "artist",
    "num_segments",
    "k_components",
    "bic",
]
GMM_SUMMARY_FIELDS = [
    "label",
    "artist",
    "num_segments",
    "k_components",
    "bic",
]


@dataclass
class CellRecord:
    label: str
    artist: str
    rows: np.ndarray  # (n, D) raw cached embeddings


def load_db_cache(
    cache_dir: Path, allow_shards: bool
) -> dict[str, list[LabelCacheChunk]]:
    label_to_cache = read_artist_label_cache_index(cache_dir)
    if label_to_cache:
        return label_to_cache
    shard_root = cache_dir / "shards"
    if allow_shards and shard_root.exists():
        print(f"[info] no top-level index.csv; merging shards under {shard_root}")
        return merge_artist_label_cache_shards(cache_dir)
    raise FileNotFoundError(
        f"db cache not found or empty at {cache_dir} "
        "(index.csv missing; pass --allow-shards to merge shard directories)"
    )


def collect_cells(
    label_to_cache: dict[str, list[LabelCacheChunk]],
    include_labels: set[str],
    exclude_labels: set[str],
    min_segments_per_artist: int,
) -> list[CellRecord]:
    """Gather (label, artist) → embedding rows for every qualifying cell."""
    cells: list[CellRecord] = []
    for label in sorted(label_to_cache.keys()):
        if include_labels and label not in include_labels:
            continue
        if label in exclude_labels:
            continue

        per_artist: dict[str, list[np.ndarray]] = {}
        for chunk in label_to_cache[label]:
            arr = np.load(chunk.emb_path, mmap_mode="r")
            with chunk.meta_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            if arr.shape[0] != len(rows):
                raise RuntimeError(
                    f"Cache mismatch: embeddings={arr.shape[0]} metadata={len(rows)} "
                    f"for {chunk.emb_path}"
                )
            for i, row in enumerate(rows):
                artist = (row.get("artist") or "").strip()
                if not artist:
                    continue
                per_artist.setdefault(artist, []).append(
                    np.asarray(arr[i], dtype=np.float64)
                )

        for artist, vecs in per_artist.items():
            if len(vecs) < min_segments_per_artist:
                continue
            mat = np.stack(vecs, axis=0).astype(np.float64, copy=False)
            cells.append(CellRecord(label=label, artist=artist, rows=mat))
    return cells


def fit_global_pca(cells: list[CellRecord], pca_dim: int, seed: int) -> PCA:
    """Fit one PCA on the union of every cell's embeddings (whitened)."""
    if not cells:
        raise RuntimeError("no qualifying (artist, label) cells to fit PCA on")

    pool = np.vstack([c.rows for c in cells])
    n_samples, n_features = pool.shape
    target_dim = min(pca_dim, n_features, max(1, n_samples - 1))
    if target_dim < pca_dim:
        print(
            f"[warn] requested pca_dim={pca_dim} reduced to {target_dim} "
            f"(samples={n_samples} features={n_features})"
        )
    pca = PCA(n_components=target_dim, whiten=True, random_state=seed)
    pca.fit(pool)
    print(
        f"[info] global PCA: in_dim={n_features} out_dim={target_dim} "
        f"explained_variance_ratio_sum={float(pca.explained_variance_ratio_.sum()):.4f} "
        f"trained_on={n_samples} segments across {len(cells)} cells"
    )
    return pca


def _fit_one_cell(
    x_pca: np.ndarray,
    k_candidates: list[int],
    covariance_type: str,
    reg_covar: float,
    n_init: int,
    max_iter: int,
    seed: int,
) -> dict[str, object]:
    """Fit GMM with K chosen by BIC. Returns a plain dict (picklable, no sklearn objects)."""
    n_samples = int(x_pca.shape[0])
    feasible_ks = [k for k in k_candidates if 1 <= k <= n_samples]
    if not feasible_ks:
        feasible_ks = [1]

    best: dict[str, object] | None = None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
        for k in feasible_ks:
            gmm = GaussianMixture(
                n_components=k,
                covariance_type=covariance_type,
                reg_covar=reg_covar,
                n_init=n_init,
                max_iter=max_iter,
                random_state=seed,
                init_params="kmeans",
            )
            try:
                gmm.fit(x_pca)
                bic = float(gmm.bic(x_pca))
            except Exception:
                continue
            if best is None or bic < float(best["bic"]):
                best = {
                    "k": int(gmm.n_components),
                    "bic": bic,
                    "weights": gmm.weights_.astype(np.float32, copy=False),
                    "means": gmm.means_.astype(np.float32, copy=False),
                    "variances": gmm.covariances_.astype(np.float32, copy=False),
                }
    if best is None:
        raise RuntimeError(f"no GMM converged for cell with n_samples={n_samples}")
    return best


def _fit_one_cell_worker(
    x_pca: np.ndarray,
    k_candidates: list[int],
    covariance_type: str,
    reg_covar: float,
    n_init: int,
    max_iter: int,
    seed: int,
) -> dict[str, object]:
    """Worker entry point. Caps BLAS threads to 1 so process-level joblib parallelism
    is not undermined by per-process BLAS oversubscription."""
    try:
        from threadpoolctl import threadpool_limits  # type: ignore
    except ImportError:
        threadpool_limits = None
    if threadpool_limits is not None:
        with threadpool_limits(limits=1):
            return _fit_one_cell(
                x_pca,
                k_candidates,
                covariance_type,
                reg_covar,
                n_init,
                max_iter,
                seed,
            )
    # Fallback: env vars (read once at numpy import; effective only if the worker
    # process was just spawned and numpy not yet imported by joblib's loader).
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    return _fit_one_cell(
        x_pca,
        k_candidates,
        covariance_type,
        reg_covar,
        n_init,
        max_iter,
        seed,
    )


def pack_label_gmms(
    pca_dim: int,
    fits: list[tuple[str, int, dict[str, object]]],
) -> dict[str, np.ndarray]:
    """Concatenate per-artist GMM params into padded arrays for one label.

    `fits` is a list of (artist, n_train, fit_dict), where fit_dict is what
    `_fit_one_cell` returns: {k, bic, weights, means, variances}.
    For full covariance, variances shape is (k, D, D); padded slots are identity.
    """
    a = len(fits)
    k_max = max(int(f[2]["k"]) for f in fits)

    # Detect covariance shape from first fit
    sample_cov = np.asarray(fits[0][2]["variances"])
    is_full = sample_cov.ndim == 3  # (k, D, D)

    weights = np.zeros((a, k_max), dtype=np.float32)
    means = np.zeros((a, k_max, pca_dim), dtype=np.float32)
    if is_full:
        # Padded slots initialised as identity so they stay invertible
        variances = np.tile(np.eye(pca_dim, dtype=np.float32), (a, k_max, 1, 1))
    else:
        variances = np.ones((a, k_max, pca_dim), dtype=np.float32)
    k_arr = np.zeros((a,), dtype=np.int32)
    n_arr = np.zeros((a,), dtype=np.int32)
    bic_arr = np.zeros((a,), dtype=np.float64)

    for i, (artist, n_train, fit) in enumerate(fits):
        k = int(fit["k"])
        k_arr[i] = k
        n_arr[i] = int(n_train)
        bic_arr[i] = float(fit["bic"])
        weights[i, :k] = np.asarray(fit["weights"], dtype=np.float32)
        means[i, :k, :] = np.asarray(fit["means"], dtype=np.float32)
        if is_full:
            variances[i, :k, :, :] = np.asarray(fit["variances"], dtype=np.float32)
        else:
            variances[i, :k, :] = np.asarray(fit["variances"], dtype=np.float32)
        _ = artist  # name lives in artists.csv

    return {
        "weights": weights,
        "means": means,
        "variances": variances,
        "K": k_arr,
        "n_train": n_arr,
        "bic": bic_arr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-cache-dir",
        required=True,
        help="Existing CLAP or MuQ db_label_cache directory",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for the GMM cache",
    )
    parser.add_argument(
        "--allow-shards",
        action="store_true",
        help="If index.csv missing, merge shards under <db-cache-dir>/shards first",
    )
    parser.add_argument(
        "--include-labels",
        default="",
        help="Comma-separated labels to include (default: all present in db cache)",
    )
    parser.add_argument(
        "--exclude-labels",
        default="",
        help="Comma-separated labels to exclude",
    )
    parser.add_argument(
        "--min-segments-per-artist",
        type=int,
        default=10,
        help="Drop (artist, label) cells with fewer than this many segments (default: 10)",
    )
    parser.add_argument(
        "--pca-dim",
        type=int,
        default=64,
        help="Target PCA dimensionality (default: 64)",
    )
    parser.add_argument(
        "--k-candidates",
        default="1,2,3,4",
        help="Candidate K values for GMM, comma-separated (default: 1,2,3,4)",
    )
    parser.add_argument(
        "--covariance-type",
        choices=("diag", "full"),
        default="diag",
        help="GMM covariance parameterization (default: diag)",
    )
    parser.add_argument(
        "--reg-covar",
        type=float,
        default=1e-4,
        help="Regularization added to covariance diagonals (default: 1e-4)",
    )
    parser.add_argument(
        "--gmm-n-init",
        type=int,
        default=3,
        help="Number of EM restarts per K (default: 3)",
    )
    parser.add_argument(
        "--gmm-max-iter",
        type=int,
        default=200,
        help="Max EM iterations per fit (default: 200)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help=(
            "Parallel worker count for cell-level GMM fitting via joblib. "
            "-1 uses all available cores (respects cgroup CPU limits). Default: -1."
        ),
    )

    args = parser.parse_args()

    db_cache_dir = Path(args.db_cache_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not db_cache_dir.exists():
        raise FileNotFoundError(f"db cache dir not found: {db_cache_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    include_labels = parse_labels(args.include_labels)
    exclude_labels = parse_labels(args.exclude_labels)
    k_candidates = sorted({int(x) for x in args.k_candidates.split(",") if x.strip()})
    if not k_candidates or any(k < 1 for k in k_candidates):
        raise ValueError(
            f"--k-candidates must be positive ints, got {args.k_candidates}"
        )

    print(f"[info] db_cache_dir={db_cache_dir}")
    print(f"[info] out_dir={out_dir}")
    print(f"[info] min_segments_per_artist={args.min_segments_per_artist}")
    print(f"[info] pca_dim={args.pca_dim} k_candidates={k_candidates}")
    print(
        f"[info] covariance_type={args.covariance_type} "
        f"reg_covar={args.reg_covar} n_init={args.gmm_n_init} "
        f"max_iter={args.gmm_max_iter}"
    )
    print(f"[info] joblib n_jobs={args.n_jobs}")

    label_to_cache = load_db_cache(db_cache_dir, allow_shards=args.allow_shards)
    print(f"[info] loaded db cache labels={len(label_to_cache)}")

    cells = collect_cells(
        label_to_cache,
        include_labels=include_labels,
        exclude_labels=exclude_labels,
        min_segments_per_artist=args.min_segments_per_artist,
    )
    if not cells:
        raise RuntimeError(
            "no (artist, label) cells satisfied min-segments-per-artist; "
            "lower the threshold or check the db cache"
        )
    print(f"[info] qualifying (artist, label) cells: {len(cells)}")

    pca = fit_global_pca(cells, pca_dim=args.pca_dim, seed=args.seed)
    pca_dim_eff = int(pca.n_components_)

    pca_path = out_dir / "pca.npz"
    np.savez(
        pca_path,
        mean=pca.mean_.astype(np.float64, copy=False),
        components=pca.components_.astype(np.float64, copy=False),
        explained_variance=pca.explained_variance_.astype(np.float64, copy=False),
        whiten=np.asarray(True),
        covariance_type=np.asarray(args.covariance_type),
        n_components=np.int64(pca_dim_eff),
        in_dim=np.int64(pca.mean_.shape[0]),
    )
    print(f"[info] saved PCA → {pca_path}")

    # Project every cell once in the parent — full BLAS multithreading helps
    # the big matmul. Drop the original 512-d rows afterward to free memory.
    print(f"[info] projecting {len(cells)} cells through PCA into {pca_dim_eff}-d")
    for c in cells:
        c.rows = pca.transform(c.rows).astype(np.float64, copy=False)

    # Fit all cells in parallel via joblib. Workers cap BLAS to 1 thread.
    print(f"[info] fitting {len(cells)} GMMs in parallel (n_jobs={args.n_jobs})")
    fit_results: list[dict[str, object] | None] = Parallel(
        n_jobs=args.n_jobs,
        backend="loky",
        verbose=10,
    )(
        delayed(_fit_one_cell_worker)(
            c.rows,
            k_candidates,
            args.covariance_type,
            args.reg_covar,
            args.gmm_n_init,
            args.gmm_max_iter,
            args.seed,
        )
        for c in cells
    )

    # Group fit results by label, preserving artist sort order.
    label_to_entries: dict[str, list[tuple[str, int, dict[str, object]]]] = {}
    summary_rows: list[dict[str, object]] = []
    skipped = 0
    for cell, fit in zip(cells, fit_results):
        if fit is None:
            skipped += 1
            print(
                f"[warn] skipping label={cell.label} artist={cell.artist} (fit returned None)"
            )
            continue
        label_to_entries.setdefault(cell.label, []).append(
            (cell.artist, int(cell.rows.shape[0]), fit)
        )

    index_rows: list[dict[str, str]] = []
    total_artists = 0

    for label in sorted(label_to_entries.keys()):
        entries = sorted(label_to_entries[label], key=lambda e: e[0])
        if not entries:
            print(f"[warn] label={label} produced no fitted GMMs, skipping label")
            continue

        pack = pack_label_gmms(pca_dim_eff, entries)
        stem = safe_stem(label)
        gmm_path = out_dir / f"{stem}.gmm.npz"
        artists_path = out_dir / f"{stem}.artists.csv"
        np.savez(gmm_path, **pack)
        with artists_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=GMM_ARTIST_FIELDS)
            writer.writeheader()
            for i, (artist, n_train, fit) in enumerate(entries):
                k_chosen = int(fit["k"])
                bic = float(fit["bic"])
                writer.writerow(
                    {
                        "artist_idx": i,
                        "artist": artist,
                        "num_segments": n_train,
                        "k_components": k_chosen,
                        "bic": f"{bic:.6f}",
                    }
                )
                summary_rows.append(
                    {
                        "label": label,
                        "artist": artist,
                        "num_segments": n_train,
                        "k_components": k_chosen,
                        "bic": f"{bic:.6f}",
                    }
                )

        index_rows.append(
            {
                "label": label,
                "gmm_path": gmm_path.name,
                "artists_path": artists_path.name,
                "num_artists": str(len(entries)),
            }
        )
        total_artists += len(entries)
        k_max = int(pack["K"].max())
        print(
            f"[info] label={label} artists={len(entries)} pca_dim={pca_dim_eff} "
            f"k_max={k_max}"
        )

    if skipped:
        print(f"[warn] skipped {skipped} cells due to fit failure")

    index_csv = out_dir / "index.csv"
    with index_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GMM_INDEX_FIELDS)
        writer.writeheader()
        for row in index_rows:
            writer.writerow(row)

    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GMM_SUMMARY_FIELDS)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    print(
        f"[done] GMM cache written to {out_dir} "
        f"labels={len(index_rows)} artists_total={total_artists}"
    )


if __name__ == "__main__":
    main()
