"""Train and score ST3 using cached CLIP-L/14 features.

Run: python3 ST3/scripts/st3_clip_baseline.py --data-dir /path/to/official/dataset
Requires NumPy, pandas, SciPy and scikit-learn.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

SUBTASK_DIR = Path(__file__).resolve().parents[1]
SHARED_CLIP_CACHE = SUBTASK_DIR.parent / "ST2" / "clip_cache"

KEY = ["painting", "language"]
POSITIVE = {"amusement", "awe", "contentment", "excitement"}
NEGATIVE = {"anger", "disgust", "fear", "sadness"}


def vote_counts(data_dir, min_votes=5):
    annotations = pd.read_csv(data_dir / "annotations/artelingo28_train_val.csv")
    mapped = annotations.loc[annotations["emotion"].isin(POSITIVE | NEGATIVE)].copy()
    mapped["language"] = mapped["language"].str.strip().replace(
        {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}
    )
    mapped["positive"] = mapped["emotion"].isin(POSITIVE)
    counts = (
        mapped.groupby(["split", *KEY])["positive"]
        .agg(k="sum", n="size")
        .reset_index()
    )
    return counts.loc[counts["n"] >= min_votes]


def design_matrix(pairs, features, language_index, interaction):
    codes = pairs["language"].map(language_index).to_numpy(dtype=int)
    rows = np.arange(len(pairs))
    language = csr_matrix(
        (np.ones(len(rows)), (rows, codes)), shape=(len(rows), len(language_index))
    )
    image = features[pairs["row"].to_numpy(dtype=int)]
    blocks = [csr_matrix(image), language]
    if interaction:
        # Each row activates only the image feature block for its own language.
        width = image.shape[1]
        columns = codes[:, None] * width + np.arange(width)
        blocks.append(csr_matrix(
            (image.ravel(), columns.ravel(), np.arange(len(rows) + 1) * width),
            shape=(len(rows), len(language_index) * width),
        ))
    return hstack(blocks, format="csr")


def evaluate(dev, prediction):
    data = dev.assign(prob=prediction, gold=dev["k"] / dev["n"])
    correlations = []
    for _, painting in data.groupby("painting", sort=False):
        if len(painting) < 3 or painting["gold"].nunique() == 1:
            continue
        corr = 0.0
        if painting["prob"].nunique() > 1:
            corr = painting["prob"].corr(painting["gold"])
        correlations.append(corr)

    probability = data["prob"].clip(0.01, 0.99)
    loss = -(data["gold"] * np.log2(probability)
             + (1 - data["gold"]) * np.log2(1 - probability))
    by_language = data.assign(loss=loss).groupby("language")["loss"].agg(["mean", "size"])
    eligible = by_language.loc[by_language["size"] >= 20, "mean"]
    return {
        "cultural_contrast": float(np.mean(correlations)),
        "log_loss_bits": float(eligible.mean()),
        "paintings_scored": len(correlations),
        "languages_scored_for_log_loss": len(eligible),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=SHARED_CLIP_CACHE)
    parser.add_argument("--output-dir", type=Path, default=SUBTASK_DIR / "results" / "clip-baseline")
    args = parser.parse_args()

    counts = vote_counts(args.data_dir)
    train = counts.loc[counts["split"] == "train"].copy()
    dev_input = pd.read_csv(args.data_dir / "phase_inputs/dev/st3_test.csv")
    dev = dev_input.merge(counts.loc[counts["split"] == "val", [*KEY, "k", "n"]],
                          on=KEY, how="left", validate="one_to_one")
    if dev[["k", "n"]].isna().any().any():
        raise ValueError("Some official dev pairs have no matching validation vote counts")
    if set(train["painting"]) & set(dev["painting"]):
        raise ValueError("Training and dev paintings overlap")

    index = pd.read_json(args.cache_dir / "image_rows.jsonl", lines=True)
    row_by_painting = index.set_index("painting", verify_integrity=True)["row"]
    features = np.load(args.cache_dir / "clip_l14.npy").astype(np.float64)
    train["row"] = train["painting"].map(row_by_painting)
    dev["row"] = dev["painting"].map(row_by_painting)
    cached_train = train.loc[train["row"].notna()]
    cached_dev = dev["row"].notna()
    requested_images = dev.loc[cached_dev, "image"].str.strip()
    cached_images = dev.loc[cached_dev, "painting"].map(index.set_index("painting")["image"])
    if not requested_images.equals(cached_images):
        raise ValueError("Dev image paths disagree with the cache index")

    # Use the full training split to estimate the prior for uncached dev images.
    by_language = train.groupby("language")[["k", "n"]].sum()
    global_prior = train["k"].sum() / train["n"].sum()
    prior = dev["language"].map(by_language["k"] / by_language["n"]).fillna(global_prior)
    scores = {"language_prior": evaluate(dev, prior.to_numpy().round(6))}
    language_index = {
        lang: idx for idx, lang in enumerate(sorted(set(train["language"]) | set(dev["language"])))
    }
    regularization = 0.3
    configurations = [
        ("clip_shared", False),
        ("clip_language_interaction", True),
    ]
    print(f"Cache covers {len(cached_train):,}/{len(train):,} train pairs "
          f"and {cached_dev.sum():,}/{len(dev):,} dev pairs.", flush=True)
    print("language_prior", json.dumps(scores["language_prior"]), flush=True)
    with threadpool_limits(limits=2):
        for name, interaction in configurations:
            x_train = design_matrix(cached_train, features, language_index, interaction)
            x_dev = design_matrix(dev.loc[cached_dev], features, language_index, interaction)
            head = LogisticRegression(C=regularization, max_iter=3000)
            head.fit(
                vstack([x_train, x_train], format="csr"),
                np.repeat([1, 0], len(cached_train)),
                sample_weight=np.r_[cached_train["k"], cached_train["n"] - cached_train["k"]],
            )
            prediction = prior.to_numpy(copy=True)
            prediction[cached_dev.to_numpy()] = head.predict_proba(x_dev)[:, 1]
            prediction = prediction.round(6)
            scores[name] = evaluate(dev, prediction)
            print(name, json.dumps(scores[name]), flush=True)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    csv = output / "predictions.csv"
    submission = output / "st3_clip_l14_dev_submission.zip"
    dev[KEY].assign(p_positive=prediction).to_csv(csv, index=False)
    with ZipFile(submission, "w") as archive:
        archive.write(csv, arcname="predictions.csv")
    (output / "dev_scores.json").write_text(json.dumps({
        "encoder": "openai/clip-vit-large-patch14",
        "C": regularization,
        "train_pairs": len(train),
        "clip_train_pairs": len(cached_train),
        "dev_pairs": len(dev),
        "language_prior_fallback_dev_pairs": int((~cached_dev).sum()),
        "scores": scores,
    }, indent=2) + "\n")
    print(f"Wrote {submission}")


if __name__ == "__main__":
    main()
