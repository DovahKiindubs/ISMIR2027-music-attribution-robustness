"""Rebuild overall and initial-rank tables from complete E03/E06 summaries.

Uses only the standard library. Missing/duplicate rows and mixed run identities
are errors; skipped attacks remain in the overall denominator.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

SCORERS = ("proto", "gmm_diag", "gmm_full")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_true(value: str) -> bool:
    if value not in ("True", "False", "true", "false", "1", "0"):
        raise ValueError(f"invalid boolean: {value!r}")
    return value.lower() in ("true", "1")


def load_run(directory: Path, *, scorer: str, budget: float,
             expected_segments: int) -> tuple[list[dict], dict]:
    run = json.loads((directory / "run.json").read_text())
    with (directory / "summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [r["segment_id"] for r in rows]
    if len(rows) != expected_segments or len(set(ids)) != len(ids) or "" in ids:
        raise ValueError(f"incomplete or duplicate segment set: {directory}")
    if run["num_requested"] != len(rows):
        raise ValueError(f"run/summary count mismatch: {directory}")
    if (run["scorer"] != scorer or run["target_class"] != "near"
            or float(run["budget_db"]) != budget):
        raise ValueError(f"unexpected run configuration: {directory}")
    completed = successes = 0
    for row in rows:
        row["success"] = False
        if row["status"] != "ok":
            continue
        completed += 1
        if (row["manifest_sha256"] != run["manifest_sha256"]
                or row["scorer"] != scorer or row["target_class"] != "near"
                or float(row["budget_db"]) != budget
                or not is_true(row["manifest_rank_match"])):
            raise ValueError(f"mixed identity or rank mismatch: {row['segment_id']}")
        if not 2 <= int(row["before_target_rank"]) <= 10:
            raise ValueError(f"non-near target: {row['segment_id']}")
        success = int(row["after_target_rank"]) == 1
        if is_true(row["attack_success"]) != success:
            raise ValueError(f"success flag disagrees with final rank: {row['segment_id']}")
        row["success"] = success
        successes += success
    if completed != run["num_completed"] or successes != run["num_success"]:
        raise ValueError(f"run/summary outcome mismatch: {directory}")
    return rows, run


def aggregate(rows: list[dict]) -> dict:
    successful = [r for r in rows if r["success"]]
    result = {"n": len(rows), "completed": sum(r["status"] == "ok" for r in rows),
              "successes": len(successful),
              "asr_percent": 100 * len(successful) / len(rows) if rows else None}
    for field in ("snr_db", "kernel_l2_sq"):
        values = [float(r[field]) for r in successful]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"non-finite successful-attack {field}")
        result["median_" + field] = median(values) if values else None
    return result


def summarize(root: Path, *, budget: float = 12, expected_segments: int = 1043) -> dict:
    output = {"budget_db": budget, "target_class": "near", "overall": [],
              "by_initial_rank": [], "sources": []}
    identity = None
    for scorer in SCORERS:
        directory = root / scorer / f"near_budget_{budget:g}db"
        rows, run = load_run(directory, scorer=scorer, budget=budget,
                             expected_segments=expected_segments)
        current = (run.get("encoder", "clap"), run["manifest_sha256"],
                   frozenset(r["segment_id"] for r in rows))
        if identity is not None and identity != current:
            raise ValueError("scorers do not share encoder, manifest, and segment set")
        identity = current
        output["encoder"] = current[0]
        output["overall"].append({"scorer": scorer, **aggregate(rows)})
        for label, lower, upper in (("2-3", 2, 3), ("4-6", 4, 6), ("7-10", 7, 10)):
            subset = [r for r in rows if lower <= int(r.get("before_target_rank") or -1) <= upper]
            output["by_initial_rank"].append({"scorer": scorer, "rank_bin": label,
                                               **aggregate(subset)})
        unknown = [r for r in rows if not r.get("before_target_rank")]
        if unknown:
            output["by_initial_rank"].append({"scorer": scorer, "rank_bin": "unknown",
                                               **aggregate(unknown)})
        output["sources"].append({"scorer": scorer,
            "run_sha256": digest(directory / "run.json"),
            "summary_sha256": digest(directory / "summary.csv"),
            "manifest_sha256": run["manifest_sha256"]})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget-db", type=float, default=12)
    parser.add_argument("--expected-segments", type=int, default=1043,
                        help="change only for explicitly labelled development fixtures")
    args = parser.parse_args()
    result = summarize(args.attack_root, budget=args.budget_db,
                       expected_segments=args.expected_segments)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("overall", "by_initial_rank"):
        with (args.output_dir / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result[name][0]))
            writer.writeheader()
            writer.writerows(result[name])
    (args.output_dir / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["| Scorer | n | Successes | ASR (%) | Median SNR (dB) | Median kernel L2² |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in result["overall"]:
        def fmt(key, digits):
            value = row[key]
            return "—" if value is None else f"{value:.{digits}f}"
        lines.append(f"| {row['scorer']} | {row['n']} | {row['successes']} | "
                     f"{fmt('asr_percent', 1)} | {fmt('median_snr_db', 2)} | "
                     f"{fmt('median_kernel_l2_sq', 3)} |")
    (args.output_dir / "overall.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
