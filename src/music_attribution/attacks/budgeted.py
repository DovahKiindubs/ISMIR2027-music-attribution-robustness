"""V2 scorer-local, magnitude-budgeted FIR attack for CLAP or MuQ.

This runner consumes an encoder-local frozen target manifest. Targets were selected
once from each scorer's clean top-k ranking and are never redrawn during attack.
One invocation handles one encoder, scorer, target class, and frequency-response
budget; separate invocations can therefore be scheduled on Merlin and resumed safely.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    import soundfile as sf
except Exception:  # pragma: no cover - optional artifact writer
    sf = None

from music_attribution.config import find_project_root

ROOT = find_project_root()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_stem(value: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in value).strip("_") or "x"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_manifest(path: Path, target_class: str, scorer: str) -> list[dict[str, str]]:
    rows = [
        row
        for row in load_rows(path)
        if row.get("target_scorer") == scorer
        and row.get("target_class") == target_class
        and row.get("eligibility") == "eligible"
    ]
    if not rows:
        raise ValueError(f"no eligible scorer={scorer} class={target_class} rows in {path}")
    # A target class has at most one row per segment.  Keep the manifest order,
    # which is part of the reproducibility contract.
    seen: set[str] = set()
    for row in rows:
        sid = row.get("segment_id", "")
        if not sid or sid in seen:
            raise ValueError(f"duplicate or empty segment_id in manifest: {sid!r}")
        seen.add(sid)
    return rows


def validate_manifest_encoder(rows: list[dict[str, str]], encoder: str) -> None:
    manifest_encoders = {row.get("encoder", "").strip() or "clap" for row in rows}
    if manifest_encoders != {encoder}:
        raise ValueError(
            f"manifest encoder mismatch: expected {encoder!r}, "
            f"found {sorted(manifest_encoders)!r}"
        )


_FREQ_MASK_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def _frequency_band_mask(n_fft: int, sample_rate: int, device: torch.device) -> torch.Tensor:
    key = (n_fft, sample_rate, str(device))
    mask = _FREQ_MASK_CACHE.get(key)
    if mask is None:
        frequencies = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate, device=device)
        mask = (frequencies >= 20.0) & (
            frequencies <= min(20_000.0, sample_rate / 2.0)
        )
        _FREQ_MASK_CACHE[key] = mask
    return mask


def frequency_peak_db(kernel: np.ndarray, sample_rate: int = 48000, n_fft: int = 4096) -> float:
    mag = np.abs(np.fft.rfft(np.asarray(kernel, dtype=np.float64), n=n_fft))
    db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    band = (frequencies >= 20.0) & (frequencies <= min(20_000.0, sample_rate / 2.0))
    return float(np.max(np.abs(db[band])))


def project_budget(
    delta: torch.Tensor,
    impulse: torch.Tensor,
    budget_db: float,
    sample_rate: int = 48000,
    n_fft: int = 4096,
    iterations: int = 14,
) -> None:
    """Project impulse+delta onto the FIR magnitude-response budget.

    The projection searches along the current delta direction.  It is exact for
    the chosen FFT grid and conservative up to the grid resolution; the reported
    final response is recomputed independently and must be <= budget + tolerance.
    """
    if budget_db <= 0:
        delta.zero_()
        return
    device = impulse.device

    def peak(alpha: float) -> torch.Tensor:
        kernel = impulse + alpha * delta
        response = torch.fft.rfft(kernel, n=n_fft)
        db = 20.0 * torch.log10(torch.clamp(torch.abs(response), min=1e-12))
        band = _frequency_band_mask(n_fft, sample_rate, kernel.device)
        return torch.max(torch.abs(db[band]))

    if float(peak(1.0).detach().cpu()) <= budget_db:
        return
    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        mid = (lo + hi) / 2.0
        if float(peak(mid).detach().cpu()) <= budget_db:
            lo = mid
        else:
            hi = mid
    delta.mul_(lo)


def same_length_conv(wav: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    k = int(kernel.numel())
    return F.conv1d(wav.reshape(1, 1, -1), kernel.flip(0).reshape(1, 1, -1), padding=k // 2).reshape(-1)


def causal_conv(wav: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    k = int(kernel.numel())
    x = F.pad(wav.reshape(1, 1, -1), (k - 1, 0))
    return F.conv1d(x, kernel.flip(0).reshape(1, 1, -1)).reshape(-1)


def filtfilt_torch(wav: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    y = causal_conv(wav, kernel)
    return torch.flip(causal_conv(torch.flip(y, [0]), kernel), [0])


def get_modules(scorer: str):
    proto = importlib.import_module("music_attribution.attacks.prototype")
    gmm = importlib.import_module("music_attribution.attacks.gmm")
    if scorer == "proto":
        return proto, None
    return gmm, gmm


def build_embedder(args: argparse.Namespace, scorer_module: Any):
    if args.encoder == "clap":
        embedder = scorer_module.GradientCLAP(
            device=args.device,
            unsafe_weights=args.unsafe_weights,
        )
        embedder.encoder_name = "clap"
        embedder.checkpoint_name = "630k-audioset-best.pt"
        embedder.checkpoint_revision = ""
        embedder.checkpoint_sha256 = ""
        return embedder

    from music_attribution.encoders.muq import GradientMuQ
    from music_attribution.data.provenance import check_attack_provenance

    frozen = args.query_provenance
    revision = args.muq_revision
    if revision is None and not Path(args.muq_model).expanduser().is_dir():
        revision = frozen["encoder_checkpoint_revision"]
        if revision == "local":
            raise ValueError("query used a local checkpoint; pass its directory via --muq-model")

    embedder = GradientMuQ(
        project_root=ROOT,
        device=args.device,
        model_name=args.muq_model,
        revision=revision,
        input_sample_rate=args.target_sr,
    )
    check_attack_provenance(frozen, embedder, args.target_sr)
    embedder.encoder_name = "muq"
    return embedder


def score_and_rank(scorer: str, module: Any, pack: Any, pca: Any, embedding: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if scorer == "proto":
        scores = pack.matrix @ embedding.astype(np.float32)
    else:
        scores = module.score_numpy(pack, pca.transform(embedding.astype(np.float64)))
    return scores, np.argsort(-scores)


def rank_of(artists: list[str], order: np.ndarray, artist: str) -> int:
    try:
        idx = artists.index(artist)
    except ValueError:
        return -1
    return int(np.flatnonzero(order == idx)[0]) + 1


def scorer_setup(scorer: str, cache: Path, label: str, device: torch.device):
    module, gmm_module = get_modules(scorer)
    if scorer == "proto":
        pack = module.load_proto_pack(cache, label)
        tensor = torch.tensor(pack.matrix, dtype=torch.float32, device=device)
        return module, pack, None, tensor
    pca = gmm_module.load_pca(cache)
    pack = gmm_module.load_label_pack(cache, label)
    tensor = gmm_module._make_pack_tensors(pack, device, torch.float32)
    return gmm_module, pack, pca, tensor


def differentiable_scores(scorer: str, module: Any, pack_tensor: Any, emb: torch.Tensor, pca: Any) -> torch.Tensor:
    if scorer == "proto":
        return module.score_tensor_proto(pack_tensor, emb)
    return module.score_tensor(pack_tensor, pca.transform_tensor(emb))


def optimize(
    *, scorer: str, module: Any, pack: Any, pca: Any, pack_tensor: Any,
    embedder: Any, x: torch.Tensor, target_idx: int, budget_db: float,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    device = x.device
    k = args.kernel_size
    impulse = torch.zeros(k, dtype=torch.float32, device=device)
    impulse[k // 2] = 1.0
    best: tuple[bool, float, float, torch.Tensor, dict[str, Any]] | None = None
    mask = torch.ones(pack_tensor.shape[0] if scorer == "proto" else pack_tensor.means.shape[0], device=device)
    mask[target_idx] = 0
    neg = torch.zeros_like(mask)
    neg[target_idx] = -1e30

    for restart in range(args.restarts):
        init = torch.zeros_like(impulse) if restart == 0 else torch.randn_like(impulse) * args.init_std
        delta = torch.nn.Parameter(init)
        opt = torch.optim.Adam([delta], lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr_min)
        best_restart: tuple[bool, float, float, torch.Tensor, dict[str, Any]] | None = None
        patience = 0
        best_seen = float("inf")
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            # Keep the forward-pass kernel feasible.  The previous implementation
            # projected only after optimizer.step(), but selected the best state
            # using the pre-projection margin while saving the post-projection
            # kernel.  At tight budgets this made the reported objective and the
            # actual emitted filter disagree.
            with torch.no_grad():
                project_budget(
                    delta,
                    impulse,
                    budget_db,
                    sample_rate=args.target_sr,
                    n_fft=args.budget_fft,
                    iterations=args.budget_projection_iters,
                )
            kernel = impulse + delta
            attacked = torch.clamp(same_length_conv(x, kernel), -1.0, 1.0)
            # The legacy CLAP wrapper uses a fixed numpy crop seed in the caller;
            # the tensor path is deterministic for the frozen crop policy.
            emb = embedder.embed_tensor(attacked, args.crop_seed)
            scores = differentiable_scores(scorer, module, pack_tensor, emb, pca)
            target_score = scores[target_idx]
            others = (scores * mask + neg).max()
            margin = others - target_score
            hinge = F.relu(margin + args.attack_epsilon)
            kernel_reg = delta.square().sum()
            d = (k - 1) // 2
            y1 = causal_conv(x, kernel)
            align = ((x[:-d] - y1[d:]).square().mean() if d else (x - y1).square().mean())
            fb = (x - filtfilt_torch(x, kernel)).square().mean()
            total = hinge + args.lambda_kernel * kernel_reg + args.lambda_align * align + args.lambda_fb * fb
            # This delta is the feasible kernel whose margin was just evaluated.
            # Save it before optimizer.step() changes the parameter.
            evaluated_delta = delta.detach().cpu().clone()
            total.backward()
            opt.step()
            sched.step()
            m, tv = float(margin.detach().cpu()), float(total.detach().cpu())
            success = m < -args.attack_epsilon
            record = {
                "restart": restart, "steps_run": step, "margin": m,
                "total_loss": tv, "target_score": float(target_score.detach().cpu()),
                "others_max": float(others.detach().cpu()),
            }
            candidate = (success, m, tv, evaluated_delta, record)
            if best_restart is None or (success and not best_restart[0]) or (success == best_restart[0] and m < best_restart[1]):
                best_restart = candidate
            if best is None or (success and not best[0]) or (success == best[0] and m < best[1]):
                best = candidate
            if success and args.stop_on_success:
                break
            if m < best_seen - args.early_stop_min_delta:
                best_seen, patience = m, 0
            else:
                patience += 1
            if step >= args.early_stop_min_steps and patience >= args.early_stop_patience:
                break
        print(f"[restart {restart}] success={best_restart[0] if best_restart else False} margin={best_restart[1] if best_restart else float('nan'):+.5f}", flush=True)

    if best is None:
        raise RuntimeError("optimizer produced no result")
    with torch.no_grad():
        best_delta_device = best[3].to(device=device)
        project_budget(
            best_delta_device,
            impulse,
            budget_db,
            sample_rate=args.target_sr,
            n_fft=4096,
            iterations=args.budget_projection_iters,
        )
        best_delta = best_delta_device.detach().cpu()
    kernel = (impulse.detach().cpu() + best_delta).numpy().astype(np.float32)
    return kernel, {"optimizer_success": bool(best[0]), "best_margin": float(best[1]), "best_total_loss": float(best[2]), **best[4], "budget_peak_db": frequency_peak_db(kernel, sample_rate=args.target_sr)}


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def resume_matches(
    report: dict[str, Any],
    *,
    args: argparse.Namespace,
    embedder: Any,
    manifest_hash: str,
) -> bool:
    base_match = (
        report.get("manifest_sha256") == manifest_hash
        and report.get("experiment") == args.experiment_id
        and report.get("encoder", "clap") == args.encoder
        and report.get("scorer") == args.scorer
        and float(report.get("budget_db", -1)) == float(args.budget_db)
        and report.get("target_class") == args.target_class
        and float(report.get("lambda_kernel", float("nan")))
        == float(args.lambda_kernel)
        and float(report.get("lambda_align", float("nan")))
        == float(args.lambda_align)
        and float(report.get("lambda_fb", float("nan"))) == float(args.lambda_fb)
        and bool(report.get("save_audio", False)) == bool(args.save_audio)
        and int(report.get("target_sample_rate", 48_000)) == int(args.target_sr)
    )
    if not base_match:
        return False
    if int(report.get("schema_version", 2)) < 3:
        return args.encoder == "clap"
    exact_fields = {
        "encoder_checkpoint_revision": getattr(embedder, "checkpoint_revision", ""),
        "encoder_checkpoint_sha256": getattr(embedder, "checkpoint_sha256", ""),
        "encoder_resample_method": getattr(
            getattr(embedder, "wrapper", None), "resample_method", ""
        ),
        "encoder_resample_lowpass_filter_width": getattr(
            getattr(embedder, "wrapper", None),
            "resample_lowpass_filter_width",
            "",
        ),
        "encoder_resample_rolloff": getattr(
            getattr(embedder, "wrapper", None), "resample_rolloff", ""
        ),
        "kernel_size": args.kernel_size,
        "steps": args.steps,
        "restarts": args.restarts,
        "lr": args.lr,
        "lr_min": args.lr_min,
        "init_std": args.init_std,
        "attack_epsilon": args.attack_epsilon,
        "crop_seed": args.crop_seed,
        "seed": args.seed,
        "budget_fft": args.budget_fft,
        "budget_projection_iters": args.budget_projection_iters,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "early_stop_min_steps": args.early_stop_min_steps,
        "stop_on_success": args.stop_on_success,
    }
    return all(report.get(key) == value for key, value in exact_fields.items())


def main() -> None:
    import librosa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=("clap", "muq"), default="clap")
    parser.add_argument("--experiment-id", default="E03_budgeted_scorer_local")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--target-class", choices=("near", "far"), default="near")
    parser.add_argument("--scorer", choices=("proto", "gmm_diag", "gmm_full"), required=True)
    parser.add_argument("--reference-cache", required=True, type=Path)
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--budget-db", required=True, type=float)
    parser.add_argument(
        "--budget-fft", type=int, default=512,
        help="FFT grid used during per-step budget projection (final report always uses 4096).",
    )
    parser.add_argument(
        "--budget-projection-iters", type=int, default=14,
        help="Bisection iterations for budget projection; 14 gives ~6e-5 alpha precision.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--target-sr", type=int, default=None)
    parser.add_argument("--muq-model", default="OpenMuQ/MuQ-large-msd-iter")
    parser.add_argument("--muq-revision", default=None)
    parser.add_argument("--kernel-size", type=int, default=17)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--lr-min", type=float, default=1e-4)
    parser.add_argument("--init-std", type=float, default=0.05)
    # Soft audio/filter regularizers are disabled for the primary E03
    # comparison.  The hard magnitude-response budget remains enforced by
    # project_budget().  These flags stay configurable for exploratory runs.
    parser.add_argument("--lambda-kernel", type=float, default=0.0)
    parser.add_argument("--lambda-align", type=float, default=0.0)
    parser.add_argument("--lambda-fb", type=float, default=0.0)
    parser.add_argument("--attack-epsilon", type=float, default=0.0)
    parser.add_argument("--crop-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--early-stop-patience", type=int, default=200)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--early-stop-min-steps", type=int, default=200)
    parser.add_argument("--stop-on-success", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-instances", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--save-audio",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save original/attacked WAV artifacts (default: disabled).",
    )
    parser.add_argument("--unsafe-weights", action="store_true")
    args = parser.parse_args()
    if args.target_sr is None:
        args.target_sr = 48_000
    if args.kernel_size % 2 != 1 or args.budget_db <= 0:
        raise ValueError("kernel-size must be odd and budget-db must be positive")
    if args.budget_fft < 256 or args.budget_fft & (args.budget_fft - 1):
        raise ValueError("budget-fft must be a power of two >= 256")
    if args.budget_projection_iters < 8:
        raise ValueError("budget-projection-iters must be >= 8")
    if not torch.cuda.is_available() or "cuda" not in args.device.lower():
        raise RuntimeError("white-box attack is GPU-only; CUDA is unavailable or --device is not CUDA")
    set_seed(args.seed)
    rows = load_manifest(args.manifest, args.target_class, args.scorer)
    validate_manifest_encoder(rows, args.encoder)
    if args.encoder == "muq":
        from music_attribution.data.provenance import manifest_provenance

        args.query_provenance = manifest_provenance(rows)
    if args.start_index < 0:
        raise ValueError("start-index must be non-negative")
    rows = rows[args.start_index :]
    if args.max_instances > 0:
        rows = rows[: args.max_instances]
    manifest_hash = sha256(args.manifest)

    # The legacy attack modules provide the already-validated differentiable
    # prototype and PCA/GMM scorer implementations. The encoder is selected
    # independently so MuQ never reuses a CLAP-crafted filter.
    module, _ = get_modules(args.scorer)
    embedder = build_embedder(args, module)
    device = embedder.device
    audio_cache: dict[str, tuple[Path, np.ndarray]] = {}
    pack_cache: dict[str, tuple[Any, Any, Any]] = {}
    output_dir = args.out_root / args.scorer / f"{args.target_class}_budget_{safe_stem(f'{args.budget_db:g}db')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    muq_forward_verified = False

    for number, row in enumerate(rows, 1):
        sid = row["segment_id"]
        label = row["label"].strip().lower()
        target = row["target_artist"]
        print(f"[{number}/{len(rows)}] {sid} label={label} target={target!r}", flush=True)
        instance = output_dir / safe_stem(sid)
        if args.resume and (instance / "report.json").is_file():
            try:
                cached_report = json.loads((instance / "report.json").read_text(encoding="utf-8"))
                if resume_matches(
                    cached_report,
                    args=args,
                    embedder=embedder,
                    manifest_hash=manifest_hash,
                ):
                    summary_rows.append(cached_report)
                    print(f"[resume] using {instance / 'report.json'}", flush=True)
                    continue
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        if label not in pack_cache:
            _, pack, pca, tensor = scorer_setup(args.scorer, args.reference_cache, label, device)
            pack_cache[label] = (pack, pca, tensor)
        pack, pca, pack_tensor = pack_cache[label]
        artists = pack.artists
        if target not in artists:
            summary_rows.append({"segment_id": sid, "status": "skipped_target_missing", "target_artist": target})
            continue
        audio_rel = row["audio_relpath"]
        audio_path = (args.audio_root / audio_rel).resolve()
        if audio_rel not in audio_cache:
            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)
            audio_cache[audio_rel] = (audio_path, librosa.load(audio_path, sr=args.target_sr, mono=True)[0].astype(np.float32))
        _, full_wav = audio_cache[audio_rel]
        start = max(0, round(float(row["start_sec"]) * args.target_sr))
        end = min(full_wav.shape[0], round(float(row["end_sec"]) * args.target_sr))
        x_np = full_wav[start:end]
        if end <= start or x_np.size == 0:
            summary_rows.append({"segment_id": sid, "status": "skipped_invalid_segment", "target_artist": target})
            continue
        if args.encoder == "muq" and not muq_forward_verified:
            embedder.assert_forward_equivalence(x_np)
            muq_forward_verified = True
            print("[check] differentiable MuQ forward matches official clean forward", flush=True)
        before_emb = embedder.embed_numpy(x_np, crop_seed=args.crop_seed)
        before_scores, before_order = score_and_rank(args.scorer, module, pack, pca, before_emb)
        before_rank = rank_of(artists, before_order, target)
        expected_rank = int(row[f"{args.scorer}_clean_rank"])
        if before_rank != expected_rank:
            raise ValueError(
                f"clean rank mismatch for {sid}: manifest={expected_rank}, "
                f"recomputed={before_rank}; check audio/cache/crop seed"
            )
        target_idx = artists.index(target)
        x = torch.tensor(x_np, dtype=torch.float32, device=device)
        kernel, opt_summary = optimize(scorer=args.scorer, module=module, pack=pack, pca=pca, pack_tensor=pack_tensor, embedder=embedder, x=x, target_idx=target_idx, budget_db=args.budget_db, args=args)
        kernel_t = torch.tensor(kernel, dtype=torch.float32, device=device)
        with torch.no_grad():
            raw_attacked = same_length_conv(x, kernel_t)
            clipped = torch.clamp(raw_attacked, -1.0, 1.0)
        attacked = clipped.detach().cpu().numpy().astype(np.float32)
        after_emb = embedder.embed_numpy(attacked, crop_seed=args.crop_seed)
        after_scores, after_order = score_and_rank(args.scorer, module, pack, pca, after_emb)
        after_rank = rank_of(artists, after_order, target)
        signal_power = float(np.mean(x_np.astype(np.float64) ** 2))
        noise_power = float(np.mean((attacked.astype(np.float64) - x_np.astype(np.float64)) ** 2))
        snr = 10.0 * math.log10(signal_power / noise_power) if noise_power > 0 and signal_power > 0 else float("inf")
        raw_np = raw_attacked.detach().cpu().numpy()
        impulse_np = np.zeros(args.kernel_size, dtype=np.float32)
        impulse_np[args.kernel_size // 2] = 1.0
        report = {
            "schema_version": 3, "experiment": args.experiment_id,
            "encoder": args.encoder, "scorer": args.scorer,
            "encoder_checkpoint": getattr(embedder, "checkpoint_name", ""),
            "encoder_checkpoint_revision": getattr(embedder, "checkpoint_revision", ""),
            "encoder_checkpoint_sha256": getattr(embedder, "checkpoint_sha256", ""),
            "encoder_native_sample_rate": getattr(
                getattr(embedder, "wrapper", None), "native_sample_rate", args.target_sr
            ),
            "encoder_resampler": getattr(
                getattr(embedder, "wrapper", None), "resampler_name", ""
            ),
            "encoder_resample_method": getattr(
                getattr(embedder, "wrapper", None), "resample_method", ""
            ),
            "encoder_resample_lowpass_filter_width": getattr(
                getattr(embedder, "wrapper", None),
                "resample_lowpass_filter_width",
                "",
            ),
            "encoder_resample_rolloff": getattr(
                getattr(embedder, "wrapper", None), "resample_rolloff", ""
            ),
            "target_sample_rate": args.target_sr,
            "target_class": args.target_class, "budget_db": args.budget_db,
            "segment_id": sid, "track_id": row["track_id"], "prompt_id": row["prompt_id"],
            "generation_id": row["generation_id"], "genre": row["genre"], "label": label,
            "audio_relpath": audio_rel, "start_sec": float(row["start_sec"]), "end_sec": float(row["end_sec"]),
            "target_artist": target, "target_scorer": row["target_scorer"],
            "manifest_target_rank": int(row["target_clean_rank"]),
            "before_target_rank": before_rank, "after_target_rank": after_rank,
            "manifest_rank_match": True,
            "attack_success": after_rank == 1, "before_target_score": float(before_scores[target_idx]),
            "after_target_score": float(after_scores[target_idx]),
            "target_to_leader_margin": float(row["target_to_leader_margin"]),
            "peak_frequency_deviation_db": frequency_peak_db(kernel, sample_rate=args.target_sr), "clipping_fraction": float(np.mean(np.abs(raw_np) > 1.0)),
            "true_peak": float(np.max(np.abs(raw_np))), "waveform_mse": noise_power,
            "signal_power": signal_power, "snr_db": snr,
            "kernel_l2_sq": float(np.sum((kernel - impulse_np) ** 2)),
            "kernel_size": args.kernel_size,
            "seed": args.seed, "crop_seed": args.crop_seed,
            "steps": args.steps, "restarts": args.restarts,
            "lr": args.lr, "lr_min": args.lr_min, "init_std": args.init_std,
            "attack_epsilon": args.attack_epsilon,
            "budget_fft": args.budget_fft,
            "budget_projection_iters": args.budget_projection_iters,
            "early_stop_patience": args.early_stop_patience,
            "early_stop_min_delta": args.early_stop_min_delta,
            "early_stop_min_steps": args.early_stop_min_steps,
            "stop_on_success": args.stop_on_success,
            "lambda_kernel": args.lambda_kernel, "lambda_align": args.lambda_align, "lambda_fb": args.lambda_fb,
            "save_audio": args.save_audio,
            "reference_cache": str(args.reference_cache), "manifest_sha256": manifest_hash,
            **opt_summary, "status": "ok",
        }
        instance.mkdir(parents=True, exist_ok=True)
        np.save(instance / "kernel.npy", kernel)
        if args.save_audio and sf is not None:
            sf.write(instance / "original_segment.wav", x_np, args.target_sr)
            sf.write(instance / "attacked_segment.wav", np.clip(attacked, -1.0, 1.0), args.target_sr)
        write_json(instance / "report.json", report)
        summary_rows.append(report)
    summary_path = output_dir / "summary.csv"
    fields = sorted({key for row in summary_rows for key in row})
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(summary_rows)
    write_json(output_dir / "run.json", {
        "experiment": args.experiment_id, "encoder": args.encoder,
        "encoder_checkpoint": getattr(embedder, "checkpoint_name", ""),
        "encoder_checkpoint_revision": getattr(embedder, "checkpoint_revision", ""),
        "encoder_checkpoint_sha256": getattr(embedder, "checkpoint_sha256", ""),
        "encoder_native_sample_rate": getattr(
            getattr(embedder, "wrapper", None), "native_sample_rate", args.target_sr
        ),
        "encoder_resample_method": getattr(
            getattr(embedder, "wrapper", None), "resample_method", ""
        ),
        "encoder_resample_lowpass_filter_width": getattr(
            getattr(embedder, "wrapper", None),
            "resample_lowpass_filter_width",
            "",
        ),
        "encoder_resample_rolloff": getattr(
            getattr(embedder, "wrapper", None), "resample_rolloff", ""
        ),
        "scorer": args.scorer, "target_class": args.target_class,
        "budget_db": args.budget_db, "manifest": str(args.manifest), "manifest_sha256": manifest_hash,
        "num_requested": len(rows), "num_completed": sum(r.get("status") == "ok" for r in summary_rows),
        "num_success": sum(bool(r.get("attack_success")) for r in summary_rows),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    })
    print(f"[done] output={output_dir} completed={len(summary_rows)}", flush=True)


if __name__ == "__main__":
    main()
