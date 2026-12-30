"""Render public validation results from completed WIDER and Open Images runs.

Run python tools/summarize_public.py --runs runs --output runs/public-tables.md.
Use --require-complete to reject a partial matrix before writing the report.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from benchmark_defaults import IOU_THRESHOLD, MATRIX_SIZES as SIZES

MODELS = ("cv", "fp32", "fp16", "int8")
WIDER_FACES = {"easy": 7211, "medium": 13319, "hard": 31958}
POSITIVE = {"ordinary": 250, "groups": 150, "small": 100}
NEGATIVE = ("animal", "buildings", "vehicles", "nature", "other", "other_verified")
OI_NEGATIVES = 800
OI_IMAGES = sum(POSITIVE.values()) + OI_NEGATIVES


def count(record, key):
    value = record[key]
    if type(value) is not int or value < 0:
        raise ValueError(f"{key} must be a nonnegative integer")
    return value


def read_wider(data):
    if count(data, "images") != 3226:
        raise ValueError("expected all 3,226 WIDER validation images")
    faces = data["faces"]
    if {key: count(faces, key) for key in WIDER_FACES} != WIDER_FACES:
        raise ValueError("incorrect WIDER face totals")
    ap = data["ap"]
    for key in WIDER_FACES:
        if type(ap[key]) not in (int, float) or not 0 <= ap[key] <= 1:
            raise ValueError(f"invalid {key} AP")
    return ap


def read_oi(data):
    if count(data, "processed") != OI_IMAGES or count(data, "expected") != OI_IMAGES:
        raise ValueError("expected all 1,300 Open Images evaluation images")
    if data["iou_threshold"] != IOU_THRESHOLD:
        raise ValueError(f"expected IoU {IOU_THRESHOLD}")
    groups = data["groups"]
    if not isinstance(groups, dict) or set(groups) - set(POSITIVE) - set(NEGATIVE):
        raise ValueError("unexpected Open Images group")
    if not set(POSITIVE).issubset(groups):
        raise ValueError("missing positive group")
    totals = {}
    for name, group in groups.items():
        images = count(group, "images")
        faces = count(group, "tp") + count(group, "fn")
        fp = count(group, "fp")
        alarms = count(group, "images_with_fp")
        if not images:
            raise ValueError(f"empty group {name}")
        if alarms > min(images, fp) or bool(alarms) != bool(fp):
            raise ValueError(f"inconsistent false alarm counts for {name}")
        if name in POSITIVE:
            if images != POSITIVE[name] or faces < images:
                raise ValueError(f"incomplete positive group {name}")
            if name == "groups" and faces < 2 * images:
                raise ValueError("expected multiple faces per group image")
            if name != "groups" and faces != images:
                raise ValueError(f"expected one face per {name} image")
        elif faces:
            raise ValueError(f"face boxes in negative group {name}")
        totals[name] = (images, faces)
    if sum(images for images, _ in totals.values()) != OI_IMAGES:
        raise ValueError("Open Images group counts do not sum to 1,300")
    return groups, totals


def collect(runs):
    wider, oi = {}, {}
    missing = []
    reference = None
    for model in MODELS:
        for size in SIZES:
            config = f"{model}-{size}"
            for dataset, suffix in (("wider", "ap"), ("oi", "summary")):
                path = runs / f"{dataset}-{config}.{suffix}.json"
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if dataset == "wider":
                        wider[config] = read_wider(data)
                    else:
                        groups, totals = read_oi(data)
                        if reference is not None and totals != reference:
                            raise ValueError("group image or face totals differ between Open Images runs")
                        reference = totals
                        oi[config] = groups
                except FileNotFoundError:
                    missing.append(f"{dataset}-{config}")
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    raise ValueError(f"{path.name}: {exc}") from exc
    return wider, oi, missing


def percent(value):
    return f"{value:.2%}"


def rate(numerator, denominator):
    return percent(numerator / denominator) if denominator else "—"


def table(headers, rows):
    if not rows:
        return "No completed runs."
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def render(wider, oi, missing):
    sections = ["# Public face detection benchmarks"]
    if missing:
        sections.append(f"**Incomplete matrix ({len(missing)} missing).** " + ", ".join(missing))
    sections.append("## WIDER FACE validation AP\n\n3,226 images. AP is reported as a percentage.")
    ap_rows = [[config, *(percent(ap[key]) for key in WIDER_FACES)] for config, ap in wider.items()]
    sections.append(table(["Configuration", "Easy", "Medium", "Hard"], ap_rows))

    sections.append("## Open Images V7 validation\n\n"
                    "1,300 images (500 positive and 800 verified negative). "
                    f"Box matching uses IoU {IOU_THRESHOLD}. Overall precision includes false positives "
                    "on both positive and negative images.")
    overall, recalls, alarms = [], [], []
    for config, groups in oi.items():
        tp, fp, fn = (sum(group[key] for group in groups.values()) for key in ("tp", "fp", "fn"))
        overall.append([config, tp, fp, fn, rate(tp, tp + fp), rate(tp, tp + fn),
                        rate(2 * tp, 2 * tp + fp + fn)])
        for name in POSITIVE:
            group = groups[name]
            faces = group["tp"] + group["fn"]
            recalls.append([config, name, group["images"], group["tp"], faces, rate(group["tp"], faces)])
        total = 0
        for name in NEGATIVE:
            if name in groups:
                group = groups[name]
                hits = group["images_with_fp"]
                total += hits
                alarms.append([config, name, hits, group["images"], rate(hits, group["images"])])
        alarms.append([config, "All negatives", total, OI_NEGATIVES, rate(total, OI_NEGATIVES)])
    sections.append(table(["Configuration", "TP", "FP", "FN", "Precision", "Recall", "F1"], overall))
    sections.append("### Box recall by positive group")
    sections.append(table(["Configuration", "Group", "Images", "Matched boxes", "Face boxes", "Recall"], recalls))
    sections.append("### False alarms on negative images\n\n"
                    "An image counts once if it has at least one false detection. "
                    "The other_verified group fills shortages in the requested strata.")
    sections.append(table(["Configuration", "Group", "Images with false alarms", "Images", "Rate"], alarms))
    return "\n\n".join(sections) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("runs/public-tables.md"))
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    try:
        wider, oi, missing = collect(args.runs)
        if missing and args.require_complete:
            parser.error("missing configurations: " + ", ".join(missing))
        report = render(wider, oi, missing)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
            temporary = Path(directory) / "report.md"
            temporary.write_text(report, encoding="utf-8", newline="\n")
            temporary.replace(args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"WIDER {len(wider)}/16, Open Images {len(oi)}/16, missing {len(missing)}. {args.output}")


if __name__ == "__main__":
    main()
