"""Targeted adversarial FIR-filter attack against CLAP-GMM attribution.

For one AI track:
  1. For each segment, scan that segment's GMM top-10 list.
  2. Randomly pick one artist from ranks 2-10 as that segment's target
     (or use --target-artist to override for all segments).
  3. Fit an INDEPENDENT FIR filter that pushes the chosen target artist to
     rank-1 of that segment's GMM loglik ranking.

Loss is a *loglik* margin (analogous to the proto-targeted cosine margin):

    margin_loss = ReLU(ll_others_max - ll_target + epsilon)

We optimise on raw loglik (not posterior) because rank-based attribution
flips at ll_target == ll_top1, and loglik gradients are non-saturating
(unlike softmax/posterior, which collapse to zero near one-hot states).

Each segment has its own target artist and its own kernel. Output is saved
per-segment plus a track-level summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import logsumexp as sp_logsumexp

try:
    import soundfile as sf
except Exception:
    sf = None

from music_attribution.config import find_project_root

ROOT = find_project_root()

from music_attribution.reference.clap import CLAPEmbedder, resolve_clap_module  # noqa: E402
from music_attribution.reference.muq import resolve_audio_for_json  # noqa: E402
from music_attribution.analysis.frequency_response import frequency_response, write_response_csv, write_response_svg  # noqa: E402

MIN_SAFE_SAMPLES = 2048


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def safe_stem(name: str) -> str:
    out = []
    for ch in name:
        if ch.isalnum() or ch in {"_", "-", "."}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "x"


def normalize_vec(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = float(np.linalg.norm(x))
    return x / n if n > 0 and np.isfinite(n) else np.zeros_like(x)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def numpy_seed(seed: int | None):
    if seed is None:
        yield
        return
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


# ---------------------------------------------------------------------------
# PCA model
# ---------------------------------------------------------------------------


@dataclass
class PCAModel:
    mean: np.ndarray
    components: np.ndarray  # (n_components, in_dim)
    explained_variance: np.ndarray
    whiten: bool

    def transform(self, x: np.ndarray) -> np.ndarray:
        single = x.ndim == 1
        m = x.reshape(1, -1) if single else x
        out = (m - self.mean) @ self.components.T
        if self.whiten:
            out = out / np.sqrt(self.explained_variance + 1e-12)
        return out[0] if single else out

    def transform_tensor(self, x: torch.Tensor) -> torch.Tensor:
        device, dtype = x.device, x.dtype
        mean = torch.tensor(self.mean, dtype=dtype, device=device)
        comp = torch.tensor(self.components, dtype=dtype, device=device)
        out = (x - mean) @ comp.T
        if self.whiten:
            ev = torch.tensor(self.explained_variance, dtype=dtype, device=device)
            out = out / torch.sqrt(ev + 1e-12)
        return out


def load_pca(cache_dir: Path) -> PCAModel:
    path = cache_dir / "pca.npz"
    if not path.exists():
        raise FileNotFoundError(f"PCA file not found: {path}")
    with np.load(path) as d:
        return PCAModel(
            mean=np.asarray(d["mean"], dtype=np.float64),
            components=np.asarray(d["components"], dtype=np.float64),
            explained_variance=np.asarray(d["explained_variance"], dtype=np.float64),
            whiten=bool(d["whiten"]),
        )


# ---------------------------------------------------------------------------
# GMM pack
# ---------------------------------------------------------------------------


@dataclass
class LabelGMMPack:
    label: str
    artists: list[str]
    n_train: np.ndarray  # (A,)
    K: np.ndarray  # (A,)
    log_weights: np.ndarray  # (A, Kmax)  masked=-inf
    means: np.ndarray  # (A, Kmax, D)
    inv_var: np.ndarray  # (A, Kmax, D) for diag; (A, Kmax, D, D) for full
    log_norm: np.ndarray  # (A, Kmax)   masked=0


@dataclass
class _PackTensors:
    log_weights: torch.Tensor
    means: torch.Tensor
    inv_var: torch.Tensor
    log_norm: torch.Tensor


def _make_pack_tensors(pack: LabelGMMPack, device, dtype) -> _PackTensors:
    return _PackTensors(
        log_weights=torch.tensor(pack.log_weights, dtype=dtype, device=device),
        means=torch.tensor(pack.means, dtype=dtype, device=device),
        inv_var=torch.tensor(pack.inv_var, dtype=dtype, device=device),
        log_norm=torch.tensor(pack.log_norm, dtype=dtype, device=device),
    )


def load_label_pack(cache_dir: Path, label: str) -> LabelGMMPack:
    index_csv = cache_dir / "index.csv"
    if not index_csv.exists():
        raise FileNotFoundError(f"GMM index not found: {index_csv}")

    gmm_path = artists_path = None
    with index_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["label"] == label:
                gmm_path = cache_dir / row["gmm_path"]
                artists_path = cache_dir / row["artists_path"]
                break
    if gmm_path is None:
        raise KeyError(f"label {label!r} not found in GMM index {index_csv}")

    artists: list[str] = []
    with artists_path.open("r", encoding="utf-8", newline="") as f:
        artists = [r["artist"] for r in csv.DictReader(f)]

    import time as _time
    t0 = _time.time()
    with np.load(gmm_path) as d:
        weights = np.asarray(d["weights"], dtype=np.float64)
        means = np.asarray(d["means"], dtype=np.float64)
        variances = np.asarray(d["variances"], dtype=np.float64)
        K = np.asarray(d["K"], dtype=np.int64)
        n_train = np.asarray(d["n_train"], dtype=np.int64)
    print(
        f"[timing] np.load done in {_time.time() - t0:.2f}s  "
        f"variances.shape={variances.shape}  variances.nbytes={variances.nbytes / 1e6:.1f}MB",
        flush=True,
    )

    a_count, k_max = weights.shape
    k_idx = np.arange(k_max)[None, :]
    mask = k_idx < K[:, None]

    safe_w = np.where(mask, np.maximum(weights, 1e-300), 1.0)
    log_weights = np.where(mask, np.log(safe_w), -np.inf)

    is_full_cov = variances.ndim == 4  # (A, K_max, D, D)
    d = means.shape[-1]
    if is_full_cov:
        if torch.cuda.is_available():
            t0 = _time.time()
            v_t = torch.from_numpy(variances).to("cuda")
            logdet = torch.linalg.slogdet(v_t).logabsdet.cpu().numpy()
            print(f"[timing] slogdet (gpu) done in {_time.time() - t0:.2f}s", flush=True)
            t0 = _time.time()
            inv_var = torch.linalg.inv(v_t).cpu().numpy()
            del v_t
            torch.cuda.empty_cache()
            print(f"[timing] inv (gpu) done in {_time.time() - t0:.2f}s", flush=True)
        else:
            t0 = _time.time()
            _, logdet = np.linalg.slogdet(variances)
            print(f"[timing] slogdet (cpu) done in {_time.time() - t0:.2f}s", flush=True)
            t0 = _time.time()
            inv_var = np.linalg.inv(variances)
            print(f"[timing] inv (cpu) done in {_time.time() - t0:.2f}s", flush=True)
        log_norm = np.where(mask, -0.5 * (d * np.log(2.0 * np.pi) + logdet), 0.0)
    else:
        safe_var = np.where(mask[..., None], np.maximum(variances, 1e-12), 1.0)
        log_norm = np.where(mask, -0.5 * np.log(2.0 * np.pi * safe_var).sum(axis=-1), 0.0)
        inv_var = 1.0 / safe_var

    return LabelGMMPack(
        label=label,
        artists=artists,
        n_train=n_train,
        K=K,
        log_weights=log_weights,
        means=means,
        inv_var=inv_var,
        log_norm=log_norm,
    )


# ---------------------------------------------------------------------------
# GMM scoring
# ---------------------------------------------------------------------------


def score_numpy(pack: LabelGMMPack, x_pca: np.ndarray) -> np.ndarray:
    """Per-artist log p(x | artist). Returns (A,)."""
    diff = x_pca[None, None, :] - pack.means  # (A, K_max, D)
    if pack.inv_var.ndim == 4:
        mahal = np.einsum("aki,akij,akj->ak", diff, pack.inv_var, diff)
    else:
        mahal = (diff * diff * pack.inv_var).sum(-1)
    return sp_logsumexp(pack.log_weights + pack.log_norm - 0.5 * mahal, axis=-1)


def score_tensor(pt: _PackTensors, x_pca: torch.Tensor) -> torch.Tensor:
    """Differentiable per-artist log p(x | artist). Returns (A,)."""
    diff = x_pca[None, None, :] - pt.means  # (A, K_max, D)
    if pt.inv_var.ndim == 4:
        mahal = torch.einsum("aki,akij,akj->ak", diff, pt.inv_var, diff)
    else:
        mahal = (diff * diff * pt.inv_var).sum(-1)
    return torch.logsumexp(pt.log_weights + pt.log_norm - 0.5 * mahal, dim=-1)


# ---------------------------------------------------------------------------
# FIR convolution helpers
# ---------------------------------------------------------------------------

def same_length_conv(wav: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    k = int(kernel.numel())
    if k % 2 != 1:
        raise ValueError(f"kernel size must be odd, got {k}")
    x = wav.reshape(1, 1, -1)
    w = kernel.flip(0).reshape(1, 1, -1)
    return F.conv1d(x, w, padding=k // 2).reshape(-1)


def causal_conv(wav: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    k = int(kernel.numel())
    x = F.pad(wav.reshape(1, 1, -1), (k - 1, 0))
    w = kernel.flip(0).reshape(1, 1, -1)
    return F.conv1d(x, w, padding=0).reshape(-1)


def filtfilt_torch(wav: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    y1 = causal_conv(wav, kernel)
    y2 = causal_conv(torch.flip(y1, [0]), kernel)
    return torch.flip(y2, [0])


# ---------------------------------------------------------------------------
# CLAP wrapper
# ---------------------------------------------------------------------------

class GradientCLAP:
    def __init__(self, device: str | None, unsafe_weights: bool) -> None:
        resolve_clap_module(ROOT)
        self.wrapper = CLAPEmbedder(device=device, unsafe_weights=unsafe_weights)
        self.model = self.wrapper.model
        self.device = next(self.model.parameters()).device
        if device is not None and "cuda" in device and self.device.type != "cuda":
            raise RuntimeError(
                f"CLAP model is on {self.device} after load_ckpt() "
                f"(requested device={device!r}). Aborting to avoid CPU-only run."
            )

    def _pad(self, wav: torch.Tensor) -> torch.Tensor:
        arr = wav.reshape(-1).to(self.device, dtype=torch.float32)
        if arr.numel() < MIN_SAFE_SAMPLES:
            arr = F.pad(arr, (0, MIN_SAFE_SAMPLES - int(arr.numel())))
        return arr

    def embed_numpy(self, wav: np.ndarray, crop_seed: int | None) -> np.ndarray:
        arr = wav.reshape(-1).astype(np.float32)
        if arr.size < MIN_SAFE_SAMPLES:
            arr = np.pad(arr, (0, MIN_SAFE_SAMPLES - arr.size))
        with numpy_seed(crop_seed):
            emb = self.model.get_audio_embedding_from_data(x=[arr], use_tensor=False)
        return normalize_vec(np.asarray(emb)[0].astype(np.float64)).astype(np.float32)

    def embed_tensor(self, wav: torch.Tensor, crop_seed: int | None) -> torch.Tensor:
        arr = self._pad(wav)
        with numpy_seed(crop_seed):
            emb = self.model.get_audio_embedding_from_data(x=[arr], use_tensor=True)
        return F.normalize(emb[0], dim=-1)


# ---------------------------------------------------------------------------
# Topk CSV: load all rows for a track and discover candidates
# ---------------------------------------------------------------------------

def load_track_topk_rows(
    topk_csv: Path,
    ai_group: str | None,
    ai_track: str,
) -> list[dict[str, str]]:
    """All rows (every rank) for this track. Sorted by (segment_idx, rank)."""
    if not topk_csv.exists():
        raise FileNotFoundError(f"GMM topk csv not found: {topk_csv}")

    rows: list[dict[str, str]] = []
    with topk_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("ai_track", "").strip() != ai_track:
                continue
            if ai_group is not None and row.get("ai_group", "").strip() != ai_group:
                continue
            rows.append(row)
    if not rows:
        raise ValueError(
            f"No entries in {topk_csv} for group={ai_group!r} track={ai_track!r}"
        )
    return sorted(rows, key=lambda r: (int(r["segment_idx"]), int(r["rank"])))


def collect_segment_target_candidates(
    topk_rows: list[dict[str, str]],
    max_rank: int = 10,
) -> dict[int, list[dict[str, Any]]]:
    """Return per-segment candidates from ranks 2..max_rank, preserving rank order."""
    by_segment: dict[int, list[dict[str, Any]]] = {}
    seen: dict[int, set[str]] = {}
    for row in topk_rows:
        try:
            seg = int(row["segment_idx"])
            rank = int(row["rank"])
            loglik = float(row["loglik"])
        except (KeyError, ValueError):
            continue
        if rank <= 1 or rank > max_rank:
            continue
        artist = row.get("artist", "").strip()
        if not artist:
            continue
        if artist in seen.setdefault(seg, set()):
            continue
        seen[seg].add(artist)
        by_segment.setdefault(seg, []).append({
            "artist": artist,
            "rank": rank,
            "loglik": loglik,
        })

    for rows in by_segment.values():
        rows.sort(key=lambda r: int(r["rank"]))
    return by_segment


def pick_segment_targets(
    segments: list[tuple[int, dict[str, str]]],
    segment_candidates: dict[int, list[dict[str, Any]]],
    seed: int,
    explicit: str | None,
) -> dict[int, dict[str, Any]]:
    """Pick one target per segment, or use an explicit target for all segments."""
    explicit = explicit.strip() if explicit is not None else ""
    if explicit:
        return {
            seg_idx: {
                "artist": explicit,
                "source": "explicit",
                "original_rank": None,
                "original_loglik": None,
                "candidate_count": len(segment_candidates.get(seg_idx, [])),
            }
            for seg_idx, _ in segments
        }

    rng = np.random.default_rng(seed)
    targets: dict[int, dict[str, Any]] = {}
    for seg_idx, _ in segments:
        candidates = segment_candidates.get(seg_idx, [])
        if not candidates:
            raise ValueError(
                f"No per-segment target candidates for segment {seg_idx}: "
                "expected at least one artist with rank 2..10 in the top-K CSV."
            )
        choice = candidates[int(rng.integers(len(candidates)))]
        targets[seg_idx] = {
            "artist": choice["artist"],
            "source": "segment_top10_rank2_10",
            "original_rank": int(choice["rank"]),
            "original_loglik": float(choice["loglik"]),
            "candidate_count": len(candidates),
        }
    return targets


def find_ai_struct_json(struct_ai_root: Path, ai_group: str | None, ai_track: str) -> Path:
    if ai_group is not None:
        p = struct_ai_root / ai_group / f"{ai_track}.json"
        if p.exists():
            return p
    matches = sorted(struct_ai_root.rglob(f"{ai_track}.json"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileNotFoundError(f"multiple json files for track {ai_track!r}: {matches}")
    p = struct_ai_root / (ai_group or "") / f"{ai_track}.json"
    raise FileNotFoundError(f"AI structure json not found: {p}")


def extract_segment(full_wav: np.ndarray, target_sr: int, start_sec: float, end_sec: float) -> np.ndarray:
    start = max(0, int(round(start_sec * target_sr)))
    end = min(full_wav.shape[0], int(round(end_sec * target_sr)))
    if end <= start:
        raise ValueError(f"invalid segment bounds: {start_sec:.2f}-{end_sec:.2f}s")
    return full_wav[start:end].astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Ranking / printing helpers
# ---------------------------------------------------------------------------

def evaluate_ranking_gmm(
    pack: LabelGMMPack,
    x_pca: np.ndarray,
    posterior_temperature: float,
    top_k: int,
) -> list[dict[str, Any]]:
    ll = score_numpy(pack, x_pca)
    order = np.argsort(-ll)
    ll_t = ll / posterior_temperature
    posterior = np.exp(ll_t - sp_logsumexp(ll_t))
    rows = []
    for rank, idx in enumerate(order[:top_k], 1):
        rows.append({
            "rank":      rank,
            "artist":    pack.artists[int(idx)],
            "loglik":    float(ll[idx]),
            "posterior": float(posterior[idx]),
            "n_train":   int(pack.n_train[idx]),
        })
    return rows


def find_artist_rank_gmm(pack: LabelGMMPack, x_pca: np.ndarray, artist: str) -> tuple[int, float]:
    """Return (1-based rank, loglik) for the given artist."""
    if artist not in pack.artists:
        return -1, float("nan")
    ll = score_numpy(pack, x_pca)
    idx = pack.artists.index(artist)
    order = np.argsort(-ll)
    rank = int(np.where(order == idx)[0][0]) + 1
    return rank, float(ll[idx])


def print_ranking_table(title: str, rows: list[dict[str, Any]], target: str) -> None:
    print(f"\n{'=' * 68}")
    print(f"  {title}")
    print(f"{'=' * 68}")
    print(f"{'rank':>4}  {'artist':<28}  {'loglik':>10}  {'posterior':>10}  {'n_train':>7}")
    print("-" * 67)
    for r in rows:
        marker = "  <- target" if r["artist"] == target else ""
        print(
            f"{r['rank']:>4}  {str(r['artist']):<28}  "
            f"{r['loglik']:>10.4f}  {r['posterior']:>10.6f}  {r['n_train']:>7}{marker}"
        )


def print_response_table(kernel: list[float], sample_rate: float) -> None:
    nyquist = sample_rate / 2.0
    key_freqs: list[float] = [50, 100, 200, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000]
    key_freqs = [f for f in key_freqs if f <= nyquist]
    if nyquist not in key_freqs:
        key_freqs.append(nyquist)
    print(f"\n{'=' * 38}")
    print("  Filter Frequency Response")
    print(f"{'=' * 38}")
    print(f"  {'freq':>8}   {'magnitude':>10}")
    for freq in key_freqs:
        omega = 2.0 * math.pi * freq / sample_rate
        real = sum(h * math.cos(omega * k) for k, h in enumerate(kernel))
        imag = -sum(h * math.sin(omega * k) for k, h in enumerate(kernel))
        mag = math.hypot(real, imag)
        db = 20.0 * math.log10(max(mag, 1e-12))
        label = f"{freq / 1000:.1f} kHz" if freq >= 1000 else f"{freq:.0f} Hz"
        print(f"  {label:>8}:  {db:>+8.3f} dB")
    print()


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_audio(path: Path, wav: np.ndarray, sr: int) -> None:
    if sf is None:
        print(f"[warn] soundfile not available, skip: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(wav, -1.0, 1.0), sr)


# ---------------------------------------------------------------------------
# Optimisation (targeted, loglik margin)
# ---------------------------------------------------------------------------

def is_better(
    margin_val: float,
    total_val: float,
    best_margin: float,
    best_total: float,
    epsilon: float,
) -> bool:
    """
    Primary: prefer "successful" attacks (margin < -epsilon).
    Within same success bucket, prefer the smaller of (margin, total_loss).
    """
    cur_success = margin_val < -epsilon
    best_success = best_margin < -epsilon
    if cur_success and not best_success:
        return True
    if not cur_success and best_success:
        return False
    if cur_success and best_success:
        return total_val < best_total - 1e-12
    return margin_val < best_margin - 1e-12


def optimize_one_restart(
    *,
    restart_idx: int,
    x: torch.Tensor,
    impulse: torch.Tensor,
    embedder: GradientCLAP,
    pca: PCAModel,
    pack_t: _PackTensors,
    target_idx: int,
    epsilon: float,
    crop_seed: int | None,
    steps: int,
    lr: float,
    lr_min: float,
    lambda_kernel: float,
    lambda_align: float,
    lambda_fb: float,
    init_std: float,
    print_every: int,
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_min_steps: int,
    stop_on_success: bool,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    A = pack_t.means.shape[0]
    device = x.device

    delta_init = torch.zeros_like(impulse) if restart_idx == 0 else torch.randn_like(impulse) * init_std
    delta = torch.nn.Parameter(delta_init)
    optimizer = torch.optim.Adam([delta], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr_min)

    mask = torch.ones(A, device=device)
    mask[target_idx] = 0.0
    neg_inf_for_target = torch.zeros(A, device=device)
    neg_inf_for_target[target_idx] = -1e30

    best_margin = float("inf")
    best_total = float("inf")
    best_delta = delta.detach().cpu().clone()
    best_target = float("-inf")
    best_others_max = float("inf")
    best_align = best_fb = best_kernel_l2 = best_peak = float("inf")

    final_margin = final_target = final_others_max = float("nan")
    final_total = final_align = final_fb = final_kernel_l2 = final_peak = float("nan")

    patience_best = float("inf")
    patience_steps = 0
    history: list[dict[str, object]] = []
    stop_reason = ""
    steps_run = 0

    for step in range(1, steps + 1):
        steps_run = step
        optimizer.zero_grad(set_to_none=True)

        kernel = impulse + delta
        attacked = torch.clamp(same_length_conv(x, kernel), -1.0, 1.0)

        emb = embedder.embed_tensor(attacked, crop_seed)
        x_pca = pca.transform_tensor(emb)
        ll_all = score_tensor(pack_t, x_pca)
        ll_target = ll_all[target_idx]
        # mask out target before taking the max over "others"
        ll_others = ll_all * mask + neg_inf_for_target
        ll_others_max = ll_others.max()

        margin = ll_others_max - ll_target
        margin_loss = F.relu(margin + epsilon)

        kernel_reg = torch.sum(delta.square())
        d = (kernel.numel() - 1) // 2
        y1 = causal_conv(x, kernel)
        align_reg = (
            torch.sum((x[:-d] - y1[d:]).square()) if d > 0 else torch.sum((x - y1).square())
        )
        y2 = filtfilt_torch(x, kernel)
        fb_reg = torch.sum((x - y2).square())

        total = margin_loss + lambda_kernel * kernel_reg + lambda_align * align_reg + lambda_fb * fb_reg
        total.backward()
        optimizer.step()
        scheduler.step()

        margin_val = float(margin.detach().cpu())
        target_val = float(ll_target.detach().cpu())
        others_val = float(ll_others_max.detach().cpu())
        total_val = float(total.detach().cpu())
        ml_val = float(margin_loss.detach().cpu())
        align_val = float(align_reg.detach().cpu())
        fb_val = float(fb_reg.detach().cpu())
        kl2_val = float(kernel_reg.detach().cpu())
        peak_val = float(attacked.detach().abs().max().cpu())
        lr_now = float(optimizer.param_groups[0]["lr"])

        final_margin, final_total = margin_val, total_val
        final_target, final_others_max = target_val, others_val
        final_align, final_fb = align_val, fb_val
        final_kernel_l2, final_peak = kl2_val, peak_val

        history.append({
            "restart":          restart_idx,
            "step":             step,
            "lr":               f"{lr_now:.8f}",
            "total_loss":       f"{total_val:.8f}",
            "margin_loss":      f"{ml_val:.8f}",
            "margin":           f"{margin_val:.8f}",
            "ll_target":        f"{target_val:.8f}",
            "ll_others_max":    f"{others_val:.8f}",
            "kernel_l2_sq":     f"{kl2_val:.8f}",
            "d_align":          f"{align_val:.8f}",
            "d_fb":             f"{fb_val:.8f}",
            "peak_abs":         f"{peak_val:.8f}",
            "early_stop_reason": "",
        })

        if is_better(margin_val, total_val, best_margin, best_total, epsilon):
            best_margin, best_total = margin_val, total_val
            best_target, best_others_max = target_val, others_val
            best_delta = delta.detach().cpu().clone()
            best_align, best_fb = align_val, fb_val
            best_kernel_l2, best_peak = kl2_val, peak_val

        if margin_val < patience_best - early_stop_min_delta:
            patience_best = margin_val
            patience_steps = 0
        else:
            patience_steps += 1

        if print_every > 0 and (step == 1 or step % print_every == 0 or step == steps):
            tag = " SUCCESS" if margin_val < -epsilon else ""
            print(
                f"[r{restart_idx:02d} step {step:04d}] "
                f"margin={margin_val:+.4f}{tag}  ll_target={target_val:+.4f} "
                f"ll_others_max={others_val:+.4f}  total={total_val:.4f}  "
                f"kl2={kl2_val:.4f}  peak={peak_val:.4f}"
            )

        if stop_on_success and margin_val < -epsilon:
            stop_reason = "success"
            history[-1]["early_stop_reason"] = stop_reason
            if print_every > 0:
                print(
                    f"[r{restart_idx:02d} step {step:04d}] "
                    f"early_stop={stop_reason} best_margin={best_margin:.4f}"
                )
            break

        if step >= early_stop_min_steps and early_stop_patience > 0 and patience_steps >= early_stop_patience:
            stop_reason = f"patience={early_stop_patience}"
            history[-1]["early_stop_reason"] = stop_reason
            if print_every > 0:
                print(f"[r{restart_idx:02d} step {step:04d}] early_stop={stop_reason} best_margin={best_margin:.4f}")
            break

    final_kernel = (impulse.cpu() + best_delta).numpy().astype(np.float32)
    summary = {
        "restart":              restart_idx,
        "init_mode":            "zero" if restart_idx == 0 else "random_normal",
        "steps_run":            steps_run,
        "stopped_early":        bool(stop_reason),
        "early_stop_reason":    stop_reason,
        "best_margin":          f"{best_margin:.8f}",
        "best_ll_target":       f"{best_target:.8f}",
        "best_ll_others_max":   f"{best_others_max:.8f}",
        "best_total_loss":      f"{best_total:.8f}",
        "best_attack_success":  bool(best_margin < -epsilon),
        "best_d_align":         f"{best_align:.8f}",
        "best_d_fb":            f"{best_fb:.8f}",
        "best_kernel_l2_sq":    f"{best_kernel_l2:.8f}",
        "best_peak_abs":        f"{best_peak:.8f}",
        "final_margin":         f"{final_margin:.8f}",
        "final_ll_target":      f"{final_target:.8f}",
        "final_ll_others_max":  f"{final_others_max:.8f}",
        "final_total_loss":     f"{final_total:.8f}",
        "final_d_align":        f"{final_align:.8f}",
        "final_d_fb":           f"{final_fb:.8f}",
        "final_kernel_l2_sq":   f"{final_kernel_l2:.8f}",
        "final_peak_abs":       f"{final_peak:.8f}",
    }
    return final_kernel, history, summary


# ---------------------------------------------------------------------------
# Per-segment attack
# ---------------------------------------------------------------------------

def attack_segment(
    *,
    segment_idx: int,
    label: str,
    start_sec: float,
    end_sec: float,
    full_wav: np.ndarray,
    target_artist: str,
    target_source: str,
    target_original_rank: int | None,
    target_original_loglik: float | None,
    target_sr: int,
    audio_path: Path,
    embedder: GradientCLAP,
    pca: PCAModel,
    gmm_pack: LabelGMMPack,
    pack_t: _PackTensors,
    out_root: Path,
    ai_group: str,
    ai_track: str,
    track_subdir: str,
    args,
) -> dict[str, object]:
    print(f"\n[seg {segment_idx}] label={label}  target={target_artist!r}")

    if target_artist not in gmm_pack.artists:
        print(f"[warn] target {target_artist!r} not in GMM pack for label={label}; skipping")
        return {
            "segment_idx": segment_idx, "label": label,
            "target_artist": target_artist,
            "target_source": target_source,
            "target_original_rank": target_original_rank if target_original_rank is not None else "",
            "target_original_loglik": (
                f"{target_original_loglik:.6f}" if target_original_loglik is not None else ""
            ),
            "status": "skipped_target_missing",
        }

    segment_wav = extract_segment(full_wav, target_sr, start_sec, end_sec)
    print(f"[seg {segment_idx}] samples={segment_wav.shape[0]} ({end_sec - start_sec:.2f}s @ {target_sr} Hz)")

    target_idx = gmm_pack.artists.index(target_artist)

    out_dir = (
        out_root
        / safe_stem(ai_group)
        / track_subdir
        / f"seg{segment_idx}__label_{safe_stem(label)}__k{args.kernel_size}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = embedder.device
    x = torch.tensor(segment_wav, dtype=torch.float32, device=device)

    k = args.kernel_size
    impulse = torch.zeros(k, dtype=torch.float32, device=device)
    impulse[k // 2] = 1.0

    # ---- Before attack ----
    before_emb = embedder.embed_numpy(segment_wav, crop_seed=args.crop_seed)
    before_pca = pca.transform(before_emb.astype(np.float64)).astype(np.float64)
    before_rows = evaluate_ranking_gmm(
        gmm_pack, before_pca, args.posterior_temperature, args.top_k_eval
    )
    before_rank, before_target_ll = find_artist_rank_gmm(gmm_pack, before_pca, target_artist)
    print_ranking_table(
        f"BEFORE ATTACK  (label={label}, seg={segment_idx})", before_rows, target_artist
    )
    print(
        f"[seg {segment_idx}] target {target_artist!r} BEFORE: "
        f"rank={before_rank}  ll={before_target_ll:+.4f}"
    )

    # ---- Optimisation ----
    history_all: list[dict[str, Any]] = []
    restart_summaries: list[dict[str, Any]] = []
    best_margin = float("inf")
    best_total = float("inf")
    final_kernel: np.ndarray | None = None

    for restart_idx in range(args.restarts):
        kernel_np, hist, summary = optimize_one_restart(
            restart_idx=restart_idx,
            x=x,
            impulse=impulse,
            embedder=embedder,
            pca=pca,
            pack_t=pack_t,
            target_idx=target_idx,
            epsilon=args.attack_epsilon,
            crop_seed=args.crop_seed,
            steps=args.steps,
            lr=args.lr,
            lr_min=args.lr_min,
            lambda_kernel=args.lambda_kernel,
            lambda_align=args.lambda_align,
            lambda_fb=args.lambda_fb,
            init_std=args.init_std,
            print_every=args.print_every,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
            early_stop_min_steps=args.early_stop_min_steps,
            stop_on_success=args.stop_on_success,
        )
        history_all.extend(hist)
        restart_summaries.append(summary)
        r_margin = float(summary["best_margin"])
        r_total = float(summary["best_total_loss"])
        if is_better(r_margin, r_total, best_margin, best_total, args.attack_epsilon):
            best_margin, best_total = r_margin, r_total
            final_kernel = kernel_np

    if final_kernel is None:
        raise RuntimeError(f"seg {segment_idx}: no valid optimisation result")

    # ---- After attack ----
    with torch.no_grad():
        attacked_t = torch.clamp(
            same_length_conv(x, torch.tensor(final_kernel, dtype=torch.float32, device=device)),
            -1.0, 1.0,
        )
    attacked_np = attacked_t.detach().cpu().numpy().astype(np.float32)

    after_emb = embedder.embed_numpy(attacked_np, crop_seed=args.crop_seed)
    after_pca = pca.transform(after_emb.astype(np.float64)).astype(np.float64)
    after_rows = evaluate_ranking_gmm(
        gmm_pack, after_pca, args.posterior_temperature, args.top_k_eval
    )
    after_rank, after_target_ll = find_artist_rank_gmm(gmm_pack, after_pca, target_artist)
    print_ranking_table(
        f"AFTER ATTACK  (label={label}, seg={segment_idx})", after_rows, target_artist
    )
    print(
        f"[seg {segment_idx}] target {target_artist!r} AFTER: "
        f"rank={after_rank}  ll={after_target_ll:+.4f}"
    )

    kernel_list = final_kernel.tolist()
    print_response_table(kernel_list, float(args.target_sr))

    response_rows = frequency_response(kernel_list, sample_rate=float(args.target_sr), n_points=2048)
    response_title = (
        f"FIR GMM Targeted Attack - {ai_group} / {ai_track} / seg {segment_idx} / "
        f"{label} / target={target_artist} / k={args.kernel_size}"
    )
    response_subtitle = (
        f"lambda_kernel={args.lambda_kernel}  lambda_align={args.lambda_align} "
        f"lambda_fb={args.lambda_fb}  eps={args.attack_epsilon}"
        f"  |  steps={args.steps}  restarts={args.restarts}  lr={args.lr}"
    )

    waveform_mse = float(np.mean((attacked_np - segment_wav) ** 2))
    signal_power = float(np.mean(segment_wav.astype(np.float64) ** 2))
    snr_db = (
        10.0 * math.log10(signal_power / waveform_mse)
        if waveform_mse > 0 and signal_power > 0
        else float("inf") if waveform_mse == 0 else float("nan")
    )
    best_restart = min(
        restart_summaries,
        key=lambda r: (float(r["best_margin"]), float(r["best_total_loss"])),
    )
    attack_success = bool(after_rank == 1)

    report = {
        "ai_group": ai_group,
        "ai_track": ai_track,
        "segment_idx": segment_idx,
        "label": label,
        "audio_path": str(audio_path),
        "start_sec": start_sec,
        "end_sec": end_sec,
        "num_samples": int(segment_wav.shape[0]),
        "target_sr": args.target_sr,
        "target_artist": target_artist,
        "target_source": target_source,
        "target_original_rank": target_original_rank,
        "target_original_loglik": target_original_loglik,
        "kernel_size": args.kernel_size,
        "restarts": args.restarts,
        "steps": args.steps,
        "lr": args.lr,
        "lr_min": args.lr_min,
        "init_std": args.init_std,
        "lambda_kernel": args.lambda_kernel,
        "lambda_align": args.lambda_align,
        "lambda_fb": args.lambda_fb,
        "attack_epsilon": args.attack_epsilon,
        "posterior_temperature": args.posterior_temperature,
        "seed": args.seed,
        "crop_seed": args.crop_seed,
        "before_target_rank": before_rank,
        "after_target_rank": after_rank,
        "before_target_ll": before_target_ll,
        "after_target_ll": after_target_ll,
        "target_ll_gain": (
            float(after_target_ll) - float(before_target_ll)
            if math.isfinite(float(after_target_ll)) and math.isfinite(float(before_target_ll))
            else float("nan")
        ),
        "before_rank1_artist": before_rows[0]["artist"] if before_rows else "",
        "after_rank1_artist": after_rows[0]["artist"] if after_rows else "",
        "attack_success": attack_success,
        "selected_restart_kernel_l2_sq": float(best_restart["best_kernel_l2_sq"]),
        "waveform_mse": waveform_mse,
        "signal_power": signal_power,
        "snr_db": snr_db,
        "best_opt_margin": best_margin,
        "selected_restart": int(best_restart["restart"]),
        "selected_restart_steps_run": int(best_restart["steps_run"]),
        "selected_restart_stop_reason": best_restart.get("early_stop_reason", ""),
    }

    kernel_rows = [{"tap": i, "value": f"{float(v):.8f}"} for i, v in enumerate(final_kernel)]
    write_csv(out_dir / "optimization_history.csv", history_all)
    write_csv(out_dir / "restart_summary.csv", restart_summaries)
    write_csv(out_dir / "kernel.csv", kernel_rows)
    write_csv(out_dir / "before_ranking.csv", before_rows)
    write_csv(out_dir / "after_ranking.csv", after_rows)
    write_response_csv(out_dir / "kernel_frequency_response.csv", response_rows)
    write_response_svg(
        out_dir / "kernel_frequency_response.svg", response_rows,
        title=response_title, subtitle=response_subtitle,
        sample_rate=float(args.target_sr),
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.save(out_dir / "kernel.npy", final_kernel)
    save_audio(out_dir / "original_segment.wav", segment_wav, args.target_sr)
    save_audio(out_dir / "attacked_segment.wav", attacked_np, args.target_sr)

    success_tag = "SUCCESS" if attack_success else "FAIL"
    print(
        f"\n[seg {segment_idx}] {success_tag} → {out_dir}"
        f"\n[seg {segment_idx}] target rank: {before_rank} → {after_rank}  "
        f"ll: {before_target_ll:+.4f} → {after_target_ll:+.4f}  "
        f"rank-1: {before_rows[0]['artist']!r} → {after_rows[0]['artist']!r}"
        f"\n[seg {segment_idx}] selected restart={best_restart['restart']}  "
        f"kernel_l2_sq={float(best_restart['best_kernel_l2_sq']):.4f}  "
        f"stop_reason={best_restart.get('early_stop_reason', '')!r}"
    )

    return {
        "segment_idx":          segment_idx,
        "label":                label,
        "start_sec":            f"{start_sec:.4f}",
        "end_sec":              f"{end_sec:.4f}",
        "target_artist":        target_artist,
        "target_source":        target_source,
        "target_original_rank":   target_original_rank if target_original_rank is not None else "",
        "target_original_loglik": (
            f"{target_original_loglik:.6f}" if target_original_loglik is not None else ""
        ),
        "before_target_rank":   before_rank,
        "after_target_rank":    after_rank,
        "before_target_ll":     f"{before_target_ll:.6f}",
        "after_target_ll":      f"{after_target_ll:.6f}",
        "target_ll_gain":       f"{float(after_target_ll) - float(before_target_ll):.6f}",
        "before_rank1_artist":  before_rows[0]["artist"] if before_rows else "",
        "after_rank1_artist":   after_rows[0]["artist"] if after_rows else "",
        "attack_success":       attack_success,
        "selected_kernel_l2_sq": f"{float(best_restart['best_kernel_l2_sq']):.6f}",
        "selected_stop_reason": best_restart.get("early_stop_reason", ""),
        "waveform_mse":         f"{waveform_mse:.8f}",
        "signal_power":         f"{signal_power:.8f}",
        "snr_db":               f"{snr_db:.4f}" if math.isfinite(snr_db) else str(snr_db),
        "status":               "ok",
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ai-group", default=None)
    parser.add_argument("--ai-track", required=True)
    parser.add_argument(
        "--target-artist",
        default=None,
        help=(
            "Override the target artist for all segments. When unset (default), "
            "each segment randomly draws one artist from its own ranks 2-10."
        ),
    )
    parser.add_argument(
        "--candidate-pool-source",
        choices=["topk_csv"],
        default="topk_csv",
        help="Where to derive candidates from (currently only the GMM topk CSV).",
    )
    parser.add_argument(
        "--attack-epsilon",
        type=float,
        default=0.0,
        help=(
            "Margin in loglik space: hinge becomes 0 when "
            "ll_target > ll_others_max + eps. Default 0.0 means "
            "'stop as soon as target reaches rank-1' (no extra margin)."
        ),
    )
    parser.add_argument("--gmm-cache-dir", required=True)
    parser.add_argument("--gmm-topk-csv", required=True)
    parser.add_argument("--ai-dir", default=None)
    parser.add_argument("--struct-dir", default=None)
    parser.add_argument("--ai-struct-root", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--target-sr", type=int, default=48000)
    parser.add_argument("--unsafe-weights", action="store_true")
    parser.add_argument("--kernel-size", type=int, default=17)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--lr-min", type=float, default=1e-4)
    parser.add_argument("--init-std", type=float, default=0.05)
    parser.add_argument("--lambda-kernel", type=float, default=1.0)
    parser.add_argument("--lambda-align", type=float, default=0.05)
    parser.add_argument("--lambda-fb", type=float, default=0.05)
    parser.add_argument("--top-k-eval", type=int, default=10)
    parser.add_argument(
        "--posterior-temperature",
        type=float,
        default=1.0,
        help="Temperature for display-only posterior in the ranking tables (loss is on raw loglik).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crop-seed", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=25)
    parser.add_argument("--early-stop-patience", type=int, default=200)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--early-stop-min-steps", type=int, default=200)
    parser.add_argument(
        "--stop-on-success",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Stop the current restart as soon as margin < -attack-epsilon. "
            "Use --no-stop-on-success to keep optimizing after success."
        ),
    )
    args = parser.parse_args()

    if args.kernel_size % 2 != 1:
        raise ValueError("--kernel-size must be odd")
    if args.posterior_temperature <= 0:
        raise ValueError("--posterior-temperature must be > 0")
    if args.attack_epsilon < 0:
        raise ValueError("--attack-epsilon must be >= 0")
    set_seed(args.seed)

    # GPU-only enforcement: refuse CPU before loading anything heavy.
    print(
        f"[gpu-check] args.device={args.device!r}  "
        f"torch.cuda.is_available()={torch.cuda.is_available()}  "
        f"device_count={torch.cuda.device_count()}",
        flush=True,
    )
    if args.device is None or "cuda" not in args.device.lower():
        raise RuntimeError(
            f"Refusing to run: --device must be 'cuda' (got {args.device!r})."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Refusing to run: torch.cuda.is_available() is False inside this container."
        )

    gmm_dir  = Path(args.gmm_cache_dir).expanduser().resolve()
    topk_csv = Path(args.gmm_topk_csv).expanduser().resolve()
    ai_dir   = Path(args.ai_dir).expanduser().resolve() if args.ai_dir else ROOT / "datasets" / "AI_gen"
    struct_dir = Path(args.struct_dir).expanduser().resolve() if args.struct_dir else ROOT / "outputs" / "allin1_struct"
    struct_ai_root = (
        Path(args.ai_struct_root).expanduser().resolve() if args.ai_struct_root else struct_dir / "AI_gen"
    )
    out_root = (
        Path(args.out_dir).expanduser().resolve() if args.out_dir
        else ROOT / "outputs" / "adversarial_attack_gmm_targeted"
    )

    # ---- Read topk rows for this track ----
    topk_rows = load_track_topk_rows(topk_csv, args.ai_group, args.ai_track)
    ai_group = topk_rows[0]["ai_group"].strip()
    ai_track = topk_rows[0]["ai_track"].strip()

    # Unique segments (ordered)
    segs_seen: dict[int, dict[str, str]] = {}
    for row in topk_rows:
        seg = int(row["segment_idx"])
        if seg not in segs_seen:
            segs_seen[seg] = {
                "label":     row["label"].strip().lower(),
                "start_sec": row["start_sec"],
                "end_sec":   row["end_sec"],
            }
    segments = sorted(segs_seen.items(), key=lambda kv: kv[0])
    print(f"[info] target: group={ai_group!r}  track={ai_track!r}  segments={len(segments)}")

    # ---- Pick one target per segment ----
    segment_candidates = collect_segment_target_candidates(topk_rows, max_rank=10)
    segment_targets = pick_segment_targets(
        segments,
        segment_candidates,
        seed=args.seed,
        explicit=args.target_artist,
    )
    if args.target_artist:
        print(f"[info] using explicit target artist for all segments: {args.target_artist.strip()!r}")
    else:
        print(f"[info] per-segment targets drawn from each segment's ranks 2-10 (seed={args.seed})")
    for seg_idx, _ in segments:
        target_info = segment_targets[seg_idx]
        if target_info["source"] == "explicit":
            print(f"  [target seg {seg_idx}] {target_info['artist']!r} (explicit)")
        else:
            print(
                f"  [target seg {seg_idx}] {target_info['artist']!r} "
                f"(original_rank={target_info['original_rank']}, "
                f"loglik={float(target_info['original_loglik']):+.4f}, "
                f"candidates={target_info['candidate_count']})"
            )

    # ---- Validate audio / structure ----
    struct_json = find_ai_struct_json(struct_ai_root, ai_group, ai_track)
    audio_path = resolve_audio_for_json(struct_json, struct_ai_root, ai_dir)
    if audio_path is None:
        raise FileNotFoundError(f"audio not found for: {struct_json}")
    full_wav, _ = librosa.load(audio_path, sr=args.target_sr, mono=True)
    if full_wav.size == 0:
        raise RuntimeError(f"empty audio: {audio_path}")
    print(f"[info] audio: {audio_path.name}  samples={full_wav.shape[0]}  ({full_wav.shape[0] / args.target_sr:.1f}s)")

    # ---- Load PCA + all needed GMM packs ----
    print("[step] loading PCA...", flush=True)
    pca = load_pca(gmm_dir)

    needed_labels = sorted({meta["label"] for _, meta in segments})
    print(f"[step] loading GMM packs for labels: {needed_labels}", flush=True)
    gmm_packs: dict[str, LabelGMMPack] = {}
    for lbl in needed_labels:
        gmm_packs[lbl] = load_label_pack(gmm_dir, lbl)
        print(
            f"[info] GMM pack: label={lbl} artists={len(gmm_packs[lbl].artists)} "
            f"pca_dim={pca.components.shape[0]}",
            flush=True,
        )

    # ---- CLAP model (single instance reused across segments) ----
    print("[step] loading CLAP model...", flush=True)
    embedder = GradientCLAP(device=args.device, unsafe_weights=args.unsafe_weights)
    device = embedder.device
    print(f"[info] CLAP model device: {device}", flush=True)
    if device.type != "cuda":
        raise RuntimeError(f"CLAP loaded on {device}, not GPU. Aborting (refusing CPU run).")

    pack_tensors: dict[str, _PackTensors] = {
        lbl: _make_pack_tensors(gmm_packs[lbl], device=device, dtype=torch.float32)
        for lbl in needed_labels
    }

    # ---- Track output dir + metadata ----
    track_subdir = (
        f"{safe_stem(ai_track)}__target_{safe_stem(args.target_artist.strip())}"
        if args.target_artist
        else f"{safe_stem(ai_track)}__per_segment_top10_targets_seed{args.seed}"
    )
    track_out = out_root / safe_stem(ai_group) / track_subdir
    track_out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "ai_group": ai_group,
        "ai_track": ai_track,
        "target_mode": "explicit_track_target" if args.target_artist else "per_segment_top10_rank2_10",
        "target_artist": args.target_artist.strip() if args.target_artist else None,
        "target_artist_was_explicit": bool(args.target_artist),
        "seed_for_pick": args.seed,
        "num_segments": len(segments),
        "labels_in_track": needed_labels,
        "target_candidate_rule": {
            "mode": "explicit_track_target" if args.target_artist else "per_segment_top10_rank2_10",
            "segment_candidate_ranks": "2..10",
            "exclude_segment_rank1": True,
        },
        "segment_targets": {
            str(seg_idx): segment_targets[seg_idx]
            for seg_idx, _ in segments
        },
        "segment_target_candidates": {
            str(seg_idx): segment_candidates.get(seg_idx, [])
            for seg_idx, _ in segments
        },
        "attack_hyperparams": {
            "kernel_size": args.kernel_size,
            "steps": args.steps,
            "restarts": args.restarts,
            "lr": args.lr,
            "lr_min": args.lr_min,
            "init_std": args.init_std,
            "lambda_kernel": args.lambda_kernel,
            "lambda_align": args.lambda_align,
            "lambda_fb": args.lambda_fb,
            "attack_epsilon": args.attack_epsilon,
            "crop_seed": args.crop_seed,
            "stop_on_success": args.stop_on_success,
        },
    }
    (track_out / "target_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[info] metadata: {track_out / 'target_metadata.json'}")

    # ---- Loop over segments ----
    seg_summaries: list[dict[str, Any]] = []
    for seg_idx, meta in segments:
        lbl = meta["label"]
        target_info = segment_targets[seg_idx]
        target_artist = str(target_info["artist"])
        try:
            row = attack_segment(
                segment_idx=seg_idx,
                label=lbl,
                start_sec=float(meta["start_sec"]),
                end_sec=float(meta["end_sec"]),
                full_wav=full_wav,
                target_artist=target_artist,
                target_source=str(target_info["source"]),
                target_original_rank=target_info["original_rank"],
                target_original_loglik=target_info["original_loglik"],
                target_sr=args.target_sr,
                audio_path=audio_path,
                embedder=embedder,
                pca=pca,
                gmm_pack=gmm_packs[lbl],
                pack_t=pack_tensors[lbl],
                out_root=out_root,
                ai_group=ai_group,
                ai_track=ai_track,
                track_subdir=track_subdir,
                args=args,
            )
        except Exception as exc:
            print(f"[error] seg {seg_idx} failed: {exc}", file=sys.stderr)
            row = {
                "segment_idx": seg_idx, "label": lbl,
                "target_artist": target_artist,
                "target_source": target_info["source"],
                "target_original_rank": (
                    target_info["original_rank"] if target_info["original_rank"] is not None else ""
                ),
                "target_original_loglik": (
                    target_info["original_loglik"] if target_info["original_loglik"] is not None else ""
                ),
                "status": f"error: {exc}",
            }
        seg_summaries.append(row)

    # ---- Track-level summary ----
    write_csv(track_out / "seg_attack_summary.csv", seg_summaries)
    n_total   = len(seg_summaries)
    n_success = sum(1 for r in seg_summaries if r.get("attack_success") is True)
    n_failed  = sum(1 for r in seg_summaries if r.get("attack_success") is False)
    n_error   = sum(1 for r in seg_summaries if str(r.get("status", "")).startswith("error"))
    print(f"\n[done] track summary → {track_out / 'seg_attack_summary.csv'}")
    print(
        f"[done] target_mode={metadata['target_mode']}  "
        f"success={n_success}/{n_total}  "
        f"failed={n_failed}/{n_total}  "
        f"error={n_error}/{n_total}"
    )


if __name__ == "__main__":
    main()
