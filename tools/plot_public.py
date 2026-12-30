"""Draw a self-contained SVG from a complete public evaluation matrix.

Run python tools/plot_public.py --runs runs --output benchmarks/public-comparison.svg.
"""
import argparse
import math
from pathlib import Path
from xml.sax.saxutils import escape

if __package__:
    from . import summarize_public as summary
else:
    import summarize_public as summary

STYLES = {
    "cv": ("OpenCV", "#006d69", "circle"),
    "fp32": ("ORT FP32", "#204f9f", "square"),
    "fp16": ("ORT FP16", "#8050a0", "diamond"),
    "int8": ("ORT INT8", "#b34a19", "triangle"),
}
INK = "#18283c"
MUTED = "#506076"


def metrics(runs):
    wider, oi, missing = summary.collect(runs)
    if missing:
        raise ValueError("missing configurations: " + ", ".join(missing))
    hard, recall = {}, {}
    for model in summary.MODELS:
        hard[model], recall[model] = [], []
        for size in summary.SIZES:
            key = f"{model}-{size}"
            hard[model].append(100 * wider[key]["hard"])
            groups = oi[key].values()
            tp = sum(group["tp"] for group in groups)
            fn = sum(group["fn"] for group in groups)
            recall[model].append(100 * tp / (tp + fn))
    delta = {model: [value - ref for value, ref in zip(hard[model], hard["fp32"])]
             for model in ("fp16", "int8")}
    return hard, recall, delta


def text(x, y, label, size=16, color=INK, anchor="start", weight=400):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(label))}</text>')


def line(x1, y1, x2, y2, color="#d8e0e8", width=1):
    return (f'<line x1="{x1}" y1="{y1:.2f}" x2="{x2}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def marker(x, y, model):
    _, color, shape = STYLES[model]
    if shape == "circle":
        return f'<circle cx="{x}" cy="{y:.2f}" r="5" fill="{color}"/>'
    if shape == "square":
        return f'<rect x="{x-5}" y="{y-5:.2f}" width="10" height="10" fill="{color}"/>'
    offsets = ([(0, -6), (6, 0), (0, 6), (-6, 0)] if shape == "diamond"
               else [(0, -6), (6, 5), (-6, 5)])
    points = " ".join(f"{x+dx},{y+dy:.2f}" for dx, dy in offsets)
    return f'<polygon points="{points}" fill="{color}"/>'


def ticks(values, delta):
    low, high = min(values), max(values)
    if delta:
        low, high = min(0, low), max(0, high)
    # Pick a readable interval and include the zero baseline for signed differences.
    span = max(high - low, 0.1 if delta else 5)
    unit = 10 ** math.floor(math.log10(span / 4))
    step = next(n * unit for n in (1, 2, 5, 10) if n * unit >= span / 4)
    first, last = math.floor(low / step), math.ceil(high / step)
    if last == first:
        last += 1
    return [i * step for i in range(first, last + 1)]


def chart(x, y, series, delta=False):
    levels = ticks([value for values in series.values() for value in values], delta)
    top, bottom = y + 12, y + 188
    positions = [x + 92 + 118 * i for i in range(len(summary.SIZES))]

    def height(value):
        return bottom - (value - levels[0]) / (levels[-1] - levels[0]) * (bottom - top)

    elements = []
    for value in levels:
        baseline = delta and value == 0
        label = f"{value:g}" if delta else f"{value:g}%"
        elements.append(text(x + 48, height(value) + 5, label, 15, MUTED, "end"))
        elements.append(line(x + 60, height(value), x + 476, height(value),
                             "#8292a5" if baseline else "#d8e0e8", 2 if baseline else 1))
    for position, size in zip(positions, summary.SIZES):
        elements.append(text(position, bottom + 28, size, 15, MUTED, "middle", 600))

    # Horizontal marker offsets let coincident results remain visible. The table
    # below each plot shows the exact input size and unshifted metric values.
    offsets = (-6, 6) if delta else (-21, -7, 7, 21)
    for offset, (model, values) in zip(offsets, series.items()):
        color = STYLES[model][1]
        points = [(px + offset, height(value)) for px, value in zip(positions, values)]
        coords = " ".join(f"{px},{py:.2f}" for px, py in points)
        elements.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                        'stroke-width="2.5" stroke-linejoin="round"/>')
        elements.extend(marker(px, py, model) for px, py in points)
    return elements


def numbers(x, y, series, delta=False):
    elements = [text(x, y, "Input (px)", 15, MUTED, weight=600)]
    columns = [x + 150 + 96 * i for i in range(len(summary.SIZES))]
    for px, size in zip(columns, summary.SIZES):
        elements.append(text(px, y, size, 15, MUTED, "middle", 600))
    elements.append(line(x, y + 11, x + 472, y + 11))
    for index, (model, values) in enumerate(series.items()):
        row = y + 36 + 30 * index
        label, color, _ = STYLES[model]
        elements.append(marker(x + 6, row - 5, model))
        elements.append(text(x + 19, row, label, 15, color, weight=600))
        for px, value in zip(columns, values):
            if delta:
                label = f"{value:+.3f}" if abs(value) >= 0.0005 else "0.000"
            else:
                label = f"{value:.2f}%"
            elements.append(text(px, row, label, 15, INK, "middle"))
    return elements


def render(hard, recall, delta):
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="880" viewBox="0 0 1080 880" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">YuNet face detection by square input size</title>',
        '<desc id="desc">WIDER FACE Hard AP and Open Images box recall for four configurations. '
        'The bottom panel shows WIDER Hard AP differences from ORT FP32 in percentage points.</desc>',
        '<rect width="1080" height="880" fill="#ffffff"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
        text(36, 46, "YuNet face detection by input size", 30, weight=700),
        text(36, 76, "Desktop CPU  /  Square inputs in pixels  /  16 configurations per validation set", 17, MUTED),
    ]
    for x, title, detail, values in (
        (36, "WIDER FACE · Hard AP", "3,226 images · Average precision across score thresholds", hard),
        (568, "Open Images V7 · Box recall", "1,300 images · Score ≥ 0.90 · IoU ≥ 0.50", recall),
    ):
        elements.extend([text(x, 128, title, 22, weight=700), text(x, 155, detail, 15, MUTED)])
        elements.extend(chart(x, 177, values))
        elements.extend(numbers(x, 427, values))
    elements.extend([
        line(36, 573, 1044, 573),
        text(36, 612, "WIDER Hard AP change vs ORT FP32", 22, weight=700),
        text(36, 638, "Percentage points at the same input size", 16, MUTED),
    ])
    elements.extend(chart(36, 648, delta=True, series=delta))
    elements.extend(numbers(568, 696, delta, delta=True))
    elements.extend([
        text(568, 798, "Positive values indicate higher AP than ORT FP32.", 15, MUTED),
        text(568, 826, "The two datasets use different protocols and metrics.", 15, MUTED),
        text(568, 850, "Compare configurations within each panel.", 15, MUTED),
        "</g></svg>",
    ])
    return "\n".join(elements) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/public-comparison.svg"))
    args = parser.parse_args(argv)
    try:
        svg = render(*metrics(args.runs))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(svg, encoding="utf-8", newline="\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
