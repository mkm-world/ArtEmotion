"""Score saved ST1 predictions on uniquely matched public development pairs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import f1_score

EMOTIONS = {"amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"}
LANGUAGE_NAMES = {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def caption_key(row):
    language = row["language"].strip()
    return LANGUAGE_NAMES.get(language, language), row["caption"]


def index_captions(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[caption_key(row)].append(row)
    return groups


def score_predictions(annotations, development, predictions):
    gold = index_captions(row for row in annotations if row["split"] == "val" and row["emotion"] in EMOTIONS)
    inputs = index_captions(development)
    labels = {row["id"]: row["label"] for row in predictions}
    if len(labels) != len(predictions) or set(labels) != {row["id"] for row in development}:
        raise ValueError("Prediction IDs must cover each development input exactly once.")
    if set(labels.values()) - EMOTIONS:
        raise ValueError("Predictions contain an unsupported emotion label.")

    by_language = defaultdict(list)
    for key, rows in gold.items():
        candidates = inputs.get(key, [])
        if len(rows) != 1 or len(candidates) != 2:
            continue
        row = rows[0]
        real = [item for item in candidates if item["image"] == row["image_name"]]
        decoy = [item for item in candidates if item["image"] != row["image_name"]]
        if len(real) == len(decoy) == 1:
            by_language[key[0]].append((row["emotion"], labels[real[0]["id"]], labels[decoy[0]["id"]]))

    real_scores, decoy_scores = [], []
    pairs = sum(len(rows) for rows in by_language.values())
    for rows in by_language.values():
        gold_labels, real_labels, decoy_labels = zip(*rows)
        options = {"labels": sorted(set(gold_labels)), "average": "macro", "zero_division": 0}
        real_scores.append(f1_score(gold_labels, real_labels, **options))
        decoy_scores.append(f1_score(gold_labels, decoy_labels, **options))
    if not pairs:
        raise ValueError("No unambiguous development pairs were found.")

    return {
        "pairs": pairs,
        "languages": len(by_language),
        "real_macro_f1": float(sum(real_scores) / len(real_scores)),
        "decoy_macro_f1": float(sum(decoy_scores) / len(decoy_scores)),
        "prediction_change_rate": sum(
            real != decoy for rows in by_language.values() for _, real, decoy in rows
        ) / pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("development_input", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    scores = score_predictions(
        read_csv(args.annotations), read_csv(args.development_input), read_csv(args.predictions)
    )
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
