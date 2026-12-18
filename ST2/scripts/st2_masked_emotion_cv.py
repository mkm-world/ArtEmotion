"""Train a masked multilingual emotion-set model for ST2 artist-held-out CV."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from st2_artist_grouped_cv import CLIP, GBM_BLEND, use_artist_folds
from st2_vision_prior_cv import EXCLUDED_FINAL_TARGETS, SUBTASK_DIR, load_siglip2, load_stage5, score_scope

MODEL = "Masked eight-emotion network"
EMOTIONS = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"]
SEED = 181226
EPOCHS = 55
BATCH_SIZE = 96
WIDTH = 64


class EmotionNetwork(nn.Module):
    def __init__(self, n_languages, image_width, prior):
        super().__init__()
        self.register_buffer("prior", torch.as_tensor(prior, dtype=torch.float32))
        self.visual = nn.Sequential(
            nn.Dropout(0.20), nn.Linear(image_width, WIDTH), nn.LayerNorm(WIDTH), nn.GELU(),
        )
        self.language = nn.Embedding(n_languages, WIDTH)
        self.votes = nn.Sequential(nn.Linear(3, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.query_norm = nn.LayerNorm(WIDTH)
        self.memory_norm = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, num_heads=4, batch_first=True, dropout=0.15)
        self.output = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Dropout(0.25), nn.Linear(WIDTH, 9),
        )

    def forward(self, images, source_k, source_n):
        image_token = self.visual(images)[:, None, :]
        language = self.language.weight[None, :, :]
        visible = source_n > 0
        share = (source_k + 0.5) / (source_n + 1)
        votes = torch.stack((share, share - self.prior[:, 0].sigmoid(), source_n.log1p() / 3), dim=-1)
        source_tokens = language + self.votes(votes) + image_token
        memory = self.memory_norm(torch.cat((image_token, source_tokens), dim=1))
        mask = F.pad(~visible, (1, 0), value=False)
        queries = self.query_norm(language + image_token)
        conditioned, _ = self.attention(queries, memory, memory, key_padding_mask=mask, need_weights=False)
        logits = self.output(queries + conditioned) + self.prior
        return logits[..., 0], logits[..., 1:]


def emotion_counts(stage5):
    raw = pd.read_csv(stage5["annotations_path"], usecols=["painting", "language", "emotion"])
    raw["language"] = raw["language"].replace({"arabic": "Arabic", "chinese": "Chinese", "english": "English"})
    grouped = raw.loc[raw["emotion"].isin(EMOTIONS)].groupby(["painting", "language", "emotion"]).size()
    counts = np.zeros((len(stage5["artworks"]), len(stage5["languages"]), len(EMOTIONS)), dtype=np.float32)
    a, l, e = [
        index.get_indexer(grouped.index.get_level_values(key))
        for index, key in [(stage5["artworks"], "painting"), (stage5["languages"], "language"),
                           (pd.Index(EMOTIONS), "emotion")]
    ]
    if min(a.min(), l.min(), e.min()) < 0:
        raise ValueError("Annotations failed to align with the Stage 5 count table.")
    counts[a, l, e] = grouped.to_numpy()
    np.testing.assert_array_equal(counts.sum(axis=-1), stage5["N"].toarray())
    np.testing.assert_array_equal(counts[..., :4].sum(axis=-1), stage5["K"].toarray())
    return counts


def images_for_artworks(stage5, cache):
    siglip, siglip_rows, cache_key = load_siglip2(stage5, cache)
    features = np.zeros((len(stage5["artworks"]), 1536), dtype=np.float32)
    clip_present = stage5["has_image"] & (siglip_rows >= 0)
    features[clip_present, :768] = stage5["vectors"][stage5["embedding_row"][clip_present]]
    features[clip_present, 768:] = siglip[siglip_rows[clip_present]]
    return features * np.sqrt(768, dtype=np.float32), cache_key


def revealed_counts(k, n, rng, max_votes):
    eligible = n >= 5
    available = eligible.sum(axis=1)
    reveal_size = np.clip(np.rint(rng.uniform(0.3, 0.7, len(n)) * available), 1, np.maximum(available - 1, 1))
    order = (rng.random(n.shape) + ~eligible).argsort(axis=1).argsort(axis=1)
    reveal = eligible & (order < reveal_size[:, None]) & (available[:, None] >= 2)

    # Recover source evidence from the same six-decimal proportions available at inference.
    share = np.round(k / np.maximum(n, 1), 6)
    weights = np.arange(5, max_votes + 1)
    possible_k = np.rint(share[..., None] * weights)
    valid = np.abs(possible_k / weights - share[..., None]) <= 0.5e-6 + 1e-12
    vote_n = np.where(valid.any(axis=-1), weights[valid.argmax(axis=-1)], 5)
    return (np.rint(share * vote_n) * reveal).astype(np.float32), (vote_n * reveal).astype(np.float32)


def run_fold(stage5, counts, images, held, device):
    fold = stage5["fold"]
    fit = fold.index[fold.ne(held)].to_numpy()
    rng = np.random.default_rng(SEED + held)
    torch.manual_seed(SEED + held)
    train_counts = counts[fit]
    train_n = train_counts.sum(axis=-1)
    train_k = train_counts[..., :4].sum(axis=-1)
    votes_max = int(train_n.max())
    pooled = train_counts.sum(axis=0) + 1
    positive, negative = pooled[:, :4], pooled[:, 4:]
    prior = np.column_stack([
        np.log(positive.sum(axis=-1) / negative.sum(axis=-1)),
        np.log(positive / positive.sum(axis=-1, keepdims=True)),
        np.log(negative / negative.sum(axis=-1, keepdims=True)),
    ])
    model = EmotionNetwork(train_n.shape[1], images.shape[1], prior).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.0002)
    support = (train_n >= 5).sum(axis=0)
    language_weight = np.clip(np.sqrt(400 / np.maximum(support, 1)), 0.65, 2)
    language_weight = torch.as_tensor(language_weight, dtype=torch.float32, device=device)

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    model.train()
    for epoch in range(EPOCHS):
        for batch in np.array_split(rng.permutation(len(fit)), np.ceil(len(fit) / BATCH_SIZE).astype(int)):
            n, k = train_n[batch], train_k[batch]
            source_k, source_n = revealed_counts(k, n, rng, votes_max)
            labels = tensor(train_counts[batch])
            observed = tensor(n).clamp_min(1)
            positive_share = tensor(k) / observed
            weights = language_weight * tensor(np.sqrt(n) * (source_n == 0) * np.where(n >= 5, 1.0, 0.3))
            binary, emotions = model(tensor(images[fit[batch]]), tensor(source_k), tensor(source_n))
            valence_loss = F.binary_cross_entropy_with_logits(binary, positive_share, reduction="none")
            within_valence = torch.cat([
                emotions[..., :4].log_softmax(dim=-1), emotions[..., 4:].log_softmax(dim=-1),
            ], dim=-1)
            emotion_loss = -(labels * within_valence).sum(dim=-1) / observed
            loss = ((valence_loss + 0.45 * emotion_loss) * weights).sum() / weights.sum().clamp_min(1)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        if (epoch + 1) % 20 == 0:
            print(f"Artist fold {held + 1} · epoch {epoch + 1}/{EPOCHS}", flush=True)

    rows = stage5["fold_rows"][held]
    index, targets, n, k = stage5["dense_evidence"](rows, votes_max)
    artworks = stage5["reveal_art"][held]
    model.eval()
    with torch.inference_mode():
        probabilities = np.concatenate([
            model(tensor(images[artworks[s]]), tensor(k[s]), tensor(n[s]))[0].sigmoid().cpu().numpy()
            for i in range(0, len(artworks), 256) for s in [slice(i, i + 256)]
        ])
    return rows.index, probabilities[index, targets]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=SUBTASK_DIR / "results" / "masked-emotion")
    args = parser.parse_args()
    torch.set_num_threads(4)
    stage5 = load_stage5(args.data)
    assignment = use_artist_folds(stage5)
    stored = pd.read_csv(SUBTASK_DIR / "results" / "artist-grouped" / "artist_folds.csv")
    pd.testing.assert_frame_equal(assignment.reset_index(drop=True), stored)
    images, cache_key = images_for_artworks(stage5, SUBTASK_DIR / "results" / "vision-prior" / "siglip2_base_224.npz")
    counts = emotion_counts(stage5)
    cv = stage5["cv_rows"]
    prediction = np.full(len(cv), np.nan)
    for held in stage5["fold_ids"]:
        indices, prediction_held = run_fold(stage5, counts, images, held, args.device)
        prediction[indices] = prediction_held
        print(f"Scored artist fold {held + 1}/{stage5['N_FOLDS']}", flush=True)
    if not np.isfinite(prediction).all():
        raise ValueError("Incomplete or invalid predictions.")

    keys = ["painting", "source_language", "target_language", "fold", "mask", "k_target", "n_target"]
    current = cv[keys[3:]].assign(
        painting=stage5["artworks"].take(cv["art"]),
        source_language=stage5["languages"].take(cv["source"]),
        target_language=stage5["languages"].take(cv["target"]),
    )
    current[MODEL] = prediction
    previous = pd.read_csv(SUBTASK_DIR / "results" / "artist-grouped" / "oof_predictions.csv.gz")
    frame = previous.merge(current, on=keys, validate="one_to_one", how="outer")
    if len(frame) != len(previous) or frame[[CLIP, GBM_BLEND, MODEL]].isna().any().any():
        raise ValueError("Predictions and the artist-grouped reference rows failed to align.")
    proxy = frame.loc[~frame["target_language"].isin(EXCLUDED_FINAL_TARGETS)]
    card = score_scope(proxy, "final_target_proxy", models=[CLIP, GBM_BLEND, MODEL], cluster="artist")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    card.to_csv(args.output_dir / "cv_scorecard.csv", index=False)
    frame[keys + ["artist", "n_revealed", CLIP, GBM_BLEND, MODEL]].to_csv(
        args.output_dir / "oof_predictions.csv.gz", index=False,
    )
    (args.output_dir / "run.json").write_text(json.dumps({
        "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "width": WIDTH, "device": args.device, "siglip2_cache_key": cache_key,
    }, indent=2) + "\n")
    print(card.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
