"""Build an offline Open Images V7 validation manifest from human labels and boxes.

Run python datasets/openimages.py --data data/oi. Inputs are v7classes.csv,
labels.csv (human image labels) and boxes.csv (validation boxes). Each row
contains id, group, split and normalized [x, y, width, height] boxes. Use
only rows for evaluation or calibration. Reserves are ordered candidates for
download failures. Prefer a same-group reserve, never reuse an ID, and record
any substitution and its actual group. For exhausted negative groups use
other_verified. The validation annotations cannot prove that every face was
labeled or that an image contains no unannotated faces.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

FACE = "Human face"
POSITIVE = {"ordinary": 250, "groups": 150, "small": 100}
NEGATIVE = {"animal": 200, "buildings": 150, "vehicles": 100, "nature": 150, "other": 200}
CALIBRATION = {
    "ordinary": 50, "groups": 30, "small": 20,
    "animal": 25, "nature": 20, "other": 25, "other_verified": 30,
}
SMALL_MAX_SIDE = 0.10
# First matching class wins for images with multiple positive labels.
NEGATIVE_CLASSES = {
    "buildings": {
        "Building", "Office building", "House", "Tower", "Castle", "Lighthouse",
        "Skyscraper", "Convenience store", "Tree house", "Porch", "Street light",
        "Traffic light", "Traffic sign", "Stop sign", "Parking meter", "Billboard",
        "Fire hydrant", "Fountain", "Stairs", "Bench", "Road", "Street",
    },
    "vehicles": {
        "Vehicle", "Land vehicle", "Car", "Van", "Bus", "Taxi", "Truck", "Ambulance",
        "Motorcycle", "Bicycle", "Train", "Aircraft", "Airplane", "Helicopter",
        "Boat", "Watercraft", "Snowmobile", "Barge", "Gondola", "Jet ski", "Limousine",
        "Snowplow", "Golf cart", "Submarine", "Segway", "Canoe", "Tank", "Unicycle",
        "Cart", "Rocket", "Wheelchair",
    },
    "nature": {
        "Plant", "Tree", "Flower", "Palm tree", "Maple", "Willow", "Lily", "Rose",
        "Common sunflower", "Lavender (Plant)", "Houseplant", "Mushroom",
    },
    "animal": {
        "Animal", "Dog", "Cat", "Mammal", "Bird", "Carnivore", "Reptile", "Fish",
        "Insect", "Invertebrate", "Marine mammal", "Marine invertebrates", "Monkey",
        "Lion", "Zebra", "Leopard", "Tiger", "Jaguar (Animal)", "Cheetah", "Lynx",
        "Fox", "Owl", "Parrot", "Chicken", "Sparrow", "Bear", "Rabbit", "Horse",
        "Cattle", "Sheep", "Pig", "Goat", "Elephant", "Giraffe", "Panda",
        "Red panda", "Otter", "Raccoon", "Deer", "Squirrel", "Hamster", "Mouse",
        "Turtle", "Lizard", "Snake", "Frog", "Spider", "Butterfly", "Bee", "Ant",
        "Goldfish", "Whale", "Dolphin", "Shark", "Seal", "Harbor seal", "Sea lion",
        "Duck", "Goose", "Swan", "Eagle", "Penguin", "Canary", "Woodpecker",
        "Magpie", "Blue jay", "Falcon", "Raven", "Ostrich", "Turkey", "Camel",
        "Kangaroo", "Koala", "Hedgehog", "Porcupine", "Hippopotamus", "Rhinoceros",
        "Alpaca", "Antelope", "Bull", "Mule", "Polar bear", "Brown bear", "Tortoise",
        "Sea turtle", "Crab", "Lobster", "Seahorse", "Jellyfish", "Starfish",
        "Caterpillar", "Ladybug", "Beetle", "Scorpion", "Snail", "Moths and butterflies",
    },
}


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(required).issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing required columns in {path}: {required}")
        yield from reader


def face_box(row):
    if row["Confidence"] != "1" or row["IsGroupOf"] != "0" or row["IsDepiction"] != "0":
        return None
    try:
        x0, y0, x1, y1 = (float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax"))
    except (ValueError, TypeError):
        return None
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return None
    return [x0, y0, round(x1 - x0, 10), round(y1 - y0, 10)]


def candidates(data):
    classes = {
        row["LabelName"]: row["DisplayName"]
        for row in read_csv(data / "v7classes.csv", ("LabelName", "DisplayName"))
    }
    face_ids = [key for key, name in classes.items() if name == FACE]
    if len(face_ids) != 1:
        raise ValueError("Expected one Human face class in v7classes.csv")
    face_id = face_ids[0]
    labels = defaultdict(set)
    tags = defaultdict(set)
    for row in read_csv(data / "labels.csv", ("ImageID", "LabelName", "Confidence", "Source")):
        image_id = row["ImageID"]
        if not image_id:
            raise ValueError("Missing image ID in labels.csv")
        if row["LabelName"] == face_id:
            labels[image_id].add((row["Source"], row["Confidence"]))
        elif row["Source"] == "verification" and row["Confidence"] == "1":
            tags[image_id].add(classes.get(row["LabelName"]))
    boxes = defaultdict(list)
    required = ("ImageID", "LabelName", "Confidence", "XMin", "YMin", "XMax", "YMax",
                "IsGroupOf", "IsDepiction")
    for row in read_csv(data / "boxes.csv", required):
        if row["LabelName"] == face_id:
            boxes[row["ImageID"]].append(face_box(row))

    pools = defaultdict(list)
    excluded = Counter()
    for image_id in sorted(set(labels) | set(boxes)):
        annotation = labels.get(image_id)
        faces = boxes.get(image_id, [])
        if annotation == {("verification", "0")} and not faces:
            group = next((name for name, names in NEGATIVE_CLASSES.items()
                          if names & tags[image_id]), "other")
        elif annotation == {("verification", "1")} and faces:
            if None in faces or len({tuple(box) for box in faces}) != len(faces):
                excluded["group_of_depiction_invalid_or_duplicate_box"] += 1
                continue
            faces.sort()
            if len(faces) > 1:
                group = "groups"
            elif max(faces[0][2:]) <= SMALL_MAX_SIDE:
                group = "small"
            else:
                group = "ordinary"
        else:
            excluded["missing_conflicting_or_unverified_face_annotation"] += 1
            continue
        pools[group].append({"id": image_id, "group": group, "boxes": faces})
    return pools, dict(excluded)


def build_manifest(data, seed=42):
    pools, excluded = candidates(data)
    available = {group: len(pools[group]) for group in (*POSITIVE, *NEGATIVE)}
    for pool in pools.values():
        pool.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).digest(),
                  reverse=True)
    rows = []
    shortages = {}

    def take(group, count, split):
        pool = pools[group]
        selected = min(count, len(pool))
        for _ in range(selected):
            rows.append({**pool.pop(), "split": split})
        return count - selected

    def take_verified(count, split):
        # A fallback label records the sampling reason, not the scene type.
        start = len(rows)
        for source in ("other", "animal", "nature"):
            while len(rows) - start < count and pools[source]:
                row = pools[source].pop()
                rows.append({**row, "group": "other_verified", "split": split})
        return count - (len(rows) - start)

    for split, quotas in (("eval", {**POSITIVE, **NEGATIVE}), ("calibration", CALIBRATION)):
        missing = {}
        for group, count in quotas.items():
            if group == "other_verified":
                continue
            deficit = take(group, count, split)
            if deficit:
                missing[group] = deficit
        fallback = quotas.get("other_verified", 0) + sum(missing.get(g, 0) for g in NEGATIVE)
        unfilled = take_verified(fallback, split)
        shortages[split] = {"group_deficits": missing, "unfilled_verified_negatives": unfilled,
                            "unfilled_positives": sum(missing.get(g, 0) for g in POSITIVE)}

    reserves = []
    for group, pool in pools.items():
        for row in reversed(pool):
            reserves.append({**row, "split": "reserve"})
    counts = {split: dict(Counter(row["group"] for row in rows if row["split"] == split))
              for split in ("calibration", "eval")}
    return {
        "dataset": "Open Images V7 validation", "seed": seed,
        "policy": {
            "labels": "Human face verification=1 with valid face boxes or verification=0 with no face boxes",
            "exclude": "Whole image for any GroupOf, depiction, invalid or duplicate face box, or conflicting labels",
            "positive_groups": "groups: 2+ boxes; small: one box with both sides <= 0.10; ordinary: remaining singles",
            "negative_priority": list(NEGATIVE_CLASSES),
            "negative_classes": {name: sorted(values) for name, values in NEGATIVE_CLASSES.items()},
            "fallback": "other_verified uses surplus verified negatives from other, animal, then nature",
            "coordinates": "normalized xywh",
            "ordering": "ascending SHA-256 of seed:ImageID within each group",
        },
        "targets": {"eval": {**POSITIVE, **NEGATIVE}, "calibration": CALIBRATION},
        "available": available, "excluded": excluded, "counts": counts, "shortages": shortages,
        "rows": rows, "reserves": reserves,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/oi"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = build_manifest(args.data, args.seed)
    output = args.data / "manifest.json"
    pending = output.with_suffix(".json.tmp")
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(output)
    print(json.dumps({key: manifest[key] for key in ("available", "excluded", "counts", "shortages")}))
    print(f"{len(manifest['rows'])} rows and {len(manifest['reserves'])} reserves in {output}")


if __name__ == "__main__":
    main()
