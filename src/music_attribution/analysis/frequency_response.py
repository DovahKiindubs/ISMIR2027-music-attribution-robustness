from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def read_kernel(kernel_csv: Path) -> list[float]:
    with kernel_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        vals = [float(row["value"]) for row in reader]
    if not vals:
        raise ValueError(f"empty kernel csv: {kernel_csv}")
    return vals


def frequency_response(kernel: list[float], sample_rate: float, n_points: int) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    if n_points < 2:
        raise ValueError("n_points must be >= 2")

    denom = float(n_points - 1)
    for i in range(n_points):
        omega = math.pi * (i / denom)
        real = 0.0
        imag = 0.0
        for k, hk in enumerate(kernel):
            real += hk * math.cos(omega * k)
            imag -= hk * math.sin(omega * k)
        mag = math.hypot(real, imag)
        mag_db = 20.0 * math.log10(max(mag, 1e-12))
        freq_hz = 0.5 * sample_rate * (i / denom)
        rows.append(
            {
                "freq_hz": freq_hz,
                "magnitude_linear": mag,
                "magnitude_db": mag_db,
            }
        )
    return rows


def write_response_csv(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["freq_hz", "magnitude_linear", "magnitude_db"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "freq_hz": f"{row['freq_hz']:.6f}",
                    "magnitude_linear": f"{row['magnitude_linear']:.8f}",
                    "magnitude_db": f"{row['magnitude_db']:.8f}",
                }
            )


def svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_response_svg(
    path: Path,
    rows: list[dict[str, float]],
    *,
    title: str,
    sample_rate: float,
    subtitle: str = "Magnitude response of the learned FIR kernel",
) -> None:
    width = 1100
    height = 680
    left = 90
    right = 40
    top = 60
    bottom = 70
    plot_w = width - left - right
    plot_h = height - top - bottom

    min_db = min(row["magnitude_db"] for row in rows)
    max_db = max(row["magnitude_db"] for row in rows)
    pad = 3.0
    y_min = math.floor((min_db - pad) / 5.0) * 5.0
    y_max = math.ceil((max_db + pad) / 5.0) * 5.0
    if y_max <= y_min:
        y_max = y_min + 10.0

    x_max = 0.5 * sample_rate

    def x_to_svg(freq_hz: float) -> float:
        return left + (freq_hz / x_max) * plot_w

    def y_to_svg(mag_db: float) -> float:
        return top + (y_max - mag_db) / (y_max - y_min) * plot_h

    path_data = []
    for i, row in enumerate(rows):
        x = x_to_svg(row["freq_hz"])
        y = y_to_svg(row["magnitude_db"])
        path_data.append(f"{'M' if i == 0 else 'L'} {x:.2f} {y:.2f}")

    grid_lines = []
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        freq = frac * x_max
        x = x_to_svg(freq)
        label = f"{freq/1000:.1f} kHz" if freq >= 1000 else f"{freq:.0f} Hz"
        grid_lines.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_h}" '
            'stroke="#d0d7de" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<text x="{x:.2f}" y="{height - 25}" text-anchor="middle" '
            'font-size="14" fill="#334155">{}</text>'.format(svg_escape(label))
        )

    start_tick = int(y_min)
    end_tick = int(y_max)
    for db in range(start_tick, end_tick + 1, 5):
        y = y_to_svg(float(db))
        stroke = "#94a3b8" if db == 0 else "#d0d7de"
        stroke_width = 1.5 if db == 0 else 1.0
        grid_lines.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" '
            f'stroke="{stroke}" stroke-width="{stroke_width}"/>'
        )
        grid_lines.append(
            f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" '
            f'font-size="14" fill="#334155">{db} dB</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>
<text x="{left}" y="30" font-size="24" font-weight="700" fill="#0f172a">{svg_escape(title)}</text>
<text x="{left}" y="50" font-size="14" fill="#475569">{svg_escape(subtitle)}</text>
<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>
{''.join(grid_lines)}
<path d="{' '.join(path_data)}" fill="none" stroke="#0f766e" stroke-width="2.5"/>
<text x="{left + plot_w / 2:.2f}" y="{height - 5}" text-anchor="middle" font-size="16" fill="#0f172a">Frequency</text>
<text x="22" y="{top + plot_h / 2:.2f}" text-anchor="middle" font-size="16" fill="#0f172a" transform="rotate(-90 22 {top + plot_h / 2:.2f})">Magnitude (dB)</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the frequency response of a learned FIR kernel")
    parser.add_argument("--kernel-csv", required=True, help="Path to kernel.csv")
    parser.add_argument("--sample-rate", type=float, default=48000.0, help="Sample rate in Hz")
    parser.add_argument("--n-points", type=int, default=2048, help="Number of response samples")
    parser.add_argument("--out-csv", default=None, help="Output frequency response csv path")
    parser.add_argument("--out-svg", default=None, help="Output SVG path")
    parser.add_argument("--title", default=None, help="Plot title")
    args = parser.parse_args()

    kernel_csv = Path(args.kernel_csv).expanduser().resolve()
    if not kernel_csv.exists():
        raise FileNotFoundError(f"kernel csv not found: {kernel_csv}")

    kernel = read_kernel(kernel_csv)
    rows = frequency_response(kernel, sample_rate=args.sample_rate, n_points=args.n_points)

    out_csv = (
        Path(args.out_csv).expanduser().resolve()
        if args.out_csv
        else kernel_csv.with_name("kernel_frequency_response.csv")
    )
    out_svg = (
        Path(args.out_svg).expanduser().resolve()
        if args.out_svg
        else kernel_csv.with_name("kernel_frequency_response.svg")
    )
    title = args.title or f"FIR Frequency Response ({kernel_csv.parent.name})"

    write_response_csv(out_csv, rows)
    write_response_svg(out_svg, rows, title=title, sample_rate=args.sample_rate)
    print("[done] wrote", out_csv)
    print("[done] wrote", out_svg)


if __name__ == "__main__":
    main()
