"""Compare frozen visual priors using the released Stage 5 ST2 validation.

Run from any directory with:
    python /path/to/ST2/scripts/st2_vision_prior_cv.py DATA_DIR SIGLIP2_CACHE [--output-dir DIR]

SIGLIP2_CACHE follows the ST3 low-vote notebook's NPZ format: image paths,
L2-normalized features, and a cache key with the pinned checkpoint revision.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


SUBTASK_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK = SUBTASK_DIR / "notebooks" / "ST2_Stage5_CLIP_Image_Prior.ipynb"
KEY = ["painting", "source_language", "target_language", "fold", "mask"]
BASELINE = "Stage 5 CLIP"
MODELS = [
    BASELINE,
    "Stage 5 SigLIP2",
    "50% CLIP + 50% SigLIP2",
    "80% Stage 5 CLIP + 20% XGBoost",
]
EXCLUDED_FINAL_TARGETS = {"Arabic", "Chinese", "English"}
SIGLIP2_KEY = (
    "290e1979614985eb0338084616b00beabce637e7:google/siglip2-base-patch16-224:"
    "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2:siglip:"
)


def load_stage5(data_dir):
    """Execute the setup, fitting and inference cells from the local Stage 5 notebook."""
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    context = {"__name__": "__main__"}

    def run_cell(index, stop_before=None):
        source = "".join(cells[index]["source"])
        if stop_before is not None:
            source = source[:source.index(stop_before)]
        exec(compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec"), context)

    run_cell(1, "annotations_path =")
    context.update(
        TASK_REPO=data_dir.resolve(),
        EMBEDDING_DIR=SUBTASK_DIR / "clip_cache",
        STAGE3_4_DIR=SUBTASK_DIR / "results" / "matrix-factorization",
    )
    task_file = context["task_file"]
    context["annotations_path"] = task_file("annotations/artelingo28_train_val.csv")
    context["dev_path"] = task_file("phase_inputs/dev/st2_test.csv")
    published = context["runpy"].run_path(str(task_file("baselines/st2/blend.py")))
    context.update(published=published, published_log_loss=published["log_loss"])
    for index in (3, 4, 5, 6, 8, 10, 11, 12, 14, 15, 16):
        run_cell(index)
    run_cell(18, "cv_weights =")
    return context


def load_siglip2(context, cache_path):
    clip_rows = context["image_index"]
    train_names = context["artworks"].take(context["train_art"])
    same_coverage = clip_rows["painting"].isin(train_names)
    with np.load(cache_path, allow_pickle=False) as cache:
        cache_key = cache["cache_key"].item()
        if cache_key not in {SIGLIP2_KEY + "fp16:v1", SIGLIP2_KEY + "fp32:v1"}:
            raise ValueError("The SigLIP2 cache uses a different dataset or checkpoint.")
        index = pd.Index(cache["images"])
        required_rows = index.get_indexer(clip_rows.loc[same_coverage, "image"])
        if (required_rows < 0).any():
            raise ValueError(f"Missing SigLIP2 features for {(required_rows < 0).sum()} CLIP training images.")
        features = cache["features"][required_rows].astype(np.float32)
    if (features.shape != (same_coverage.sum(), 768)
            or not np.isfinite(features).all()
            or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=2e-4, rtol=0)):
        raise ValueError("Invalid SigLIP2 embeddings.")
    covered = pd.Index(clip_rows.loc[same_coverage, "painting"]).get_indexer(context["artworks"])
    return features, covered, cache_key


def run_models(context, cache):
    cv = context["cv_rows"]
    frame = pd.DataFrame(
        {
            "painting": context["artworks"].take(cv["art"]),
            "source_language": context["languages"].take(cv["source"]),
            "target_language": context["languages"].take(cv["target"]),
        },
        index=cv.index,
    ).join(cv[["fold", "mask", "n_revealed", "k_target", "n_target"]])
    existing = pd.concat(
        [pd.read_csv(SUBTASK_DIR / "results" / "xgboost" / f"fold_{fold}.csv.gz") for fold in context["fold_ids"]],
        ignore_index=True,
    )
    frame = frame.merge(existing[KEY + ["n_revealed", "k_target", "n_target",
                                        "stage5_p_positive", "gbm_p_positive"]],
                        on=KEY + ["n_revealed", "k_target", "n_target"],
                        how="left", validate="one_to_one", sort=False)
    if len(frame) != len(existing) or frame[["stage5_p_positive", "gbm_p_positive"]].isna().any().any():
        raise ValueError("Current folds, reveal masks, or gold counts differ from the saved predictions.")

    settings = pd.read_csv(SUBTASK_DIR / "results" / "clip-image-prior" / "cv_settings.csv").iloc[0]
    if bool(settings["calibrated"]):
        raise ValueError("Expected the original uncalibrated Stage 5 settings.")
    setting = int(settings["pca_components"]), float(settings["image_penalty"])

    def predict(name):
        result = np.empty(len(frame))
        for held, rows in context["fold_rows"].items():
            result[rows.index] = context["predict_held"]((held,), held, setting)
            print(f"{name} · fold {held + 1}/{len(context['fold_ids'])}", flush=True)
        if not np.isfinite(result).all() or not ((result >= 0) & (result <= 1)).all():
            raise ValueError(f"Invalid predictions from {name}")
        return result

    clip = predict(BASELINE)
    features, covered, cache_key = load_siglip2(context, cache)
    context.update(vectors=features, embedding_row=covered, has_image=covered >= 0)
    for function in ("image_features", "train_image_mf"):
        context[function].cache_clear()
    siglip2 = predict(MODELS[1])
    frame[BASELINE] = clip
    frame[MODELS[1]] = siglip2
    frame[MODELS[2]] = 0.5 * (clip + siglip2)
    frame[MODELS[3]] = 0.8 * frame["stage5_p_positive"] + 0.2 * frame["gbm_p_positive"]
    return frame, cache_key, setting


def score_scope(frame, name, n_bootstrap=1000, *, models=MODELS, cluster="painting"):
    language_support = frame.groupby("target_language").agg(
        paintings=("painting", "nunique"), partners=("source_language", "nunique"),
    )
    ranked = language_support.query("paintings >= 3 and partners >= 5").index
    frame = frame[frame["target_language"].isin(ranked)]
    pair_codes, pairs = pd.factorize(
        pd.MultiIndex.from_frame(frame[["target_language", "source_language"]])
    )
    cluster_codes, clusters = pd.factorize(frame[cluster])
    targets, _ = pd.factorize(pairs.get_level_values(0))
    shape = len(pairs), len(clusters)
    cells = pair_codes, cluster_codes
    observed = (frame["k_target"] / frame["n_target"]).to_numpy()[:, None]
    prediction = frame[models].to_numpy().clip(0.01, 0.99)
    losses = -(observed * np.log2(prediction) + (1 - observed) * np.log2(1 - prediction))
    count = csr_matrix((np.ones(len(frame)), cells), shape=shape)
    sums = [csr_matrix((loss, cells), shape=shape) for loss in losses.T]

    def aggregate(weights):
        total = count @ weights
        present = total > 0
        target_ids = targets[present]
        partners = np.bincount(target_ids, minlength=len(ranked))
        available = partners > 0
        results = []
        for matrix in sums:
            pair_loss = (matrix @ weights)[present] / total[present]
            target_loss = np.bincount(target_ids, weights=pair_loss, minlength=len(ranked))
            results.append((target_loss[available] / partners[available]).mean())
        return np.asarray(results)

    scores = aggregate(np.ones(len(clusters)))
    rng = np.random.default_rng(2027)
    bootstrap = np.asarray([
        aggregate(np.bincount(rng.integers(len(clusters), size=len(clusters)), minlength=len(clusters)))
        for _ in range(n_bootstrap)
    ])
    delta = bootstrap - bootstrap[:, [0]]
    low, high = np.quantile(delta, [0.025, 0.975], axis=0)
    return pd.DataFrame({
        "scope": name, "model": models, "log_loss_bits": scores, "delta_vs_clip_bits": scores - scores[0],
        "paired_ci_low": low, "paired_ci_high": high, "ranked_targets": len(ranked),
        "paintings": frame["painting"].nunique(), "triples": len(frame),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("siglip2_cache", type=Path)
    parser.add_argument("--output-dir", type=Path, default=SUBTASK_DIR / "results" / "vision-prior")
    args = parser.parse_args()

    with threadpool_limits(limits=1):
        frame, cache_key, setting = run_models(load_stage5(args.data_dir), args.siglip2_cache)
    existing_score = pd.read_csv(SUBTASK_DIR / "results" / "xgboost" / "cv_comparison.csv").loc[
        lambda rows: rows["method"].eq("Stage 5 CLIP image prior"), "log_loss_bits",
    ].item()
    all_targets = score_scope(frame, "all_cv_targets")
    clip_score_difference = all_targets["log_loss_bits"].iloc[0] - existing_score
    if abs(clip_score_difference) > 1e-4:
        raise ValueError(f"CLIP control differs from the published run by {clip_score_difference:.6g} bits.")
    final_proxy = frame[~frame["target_language"].isin(EXCLUDED_FINAL_TARGETS)]
    scorecard = pd.concat([
        all_targets,
        score_scope(final_proxy, "final_target_proxy"),
        score_scope(final_proxy[final_proxy["target_language"].ne("Kyrgyz")], "final_proxy_without_kyrgyz"),
    ], ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scorecard.to_csv(args.output_dir / "cv_scorecard.csv", index=False)
    frame.to_csv(args.output_dir / "oof_predictions.csv.gz", index=False)
    (args.output_dir / "run.json").write_text(json.dumps({
        "siglip2_cache_key": cache_key, "pca_components": setting[0], "image_penalty": setting[1],
        "clip_control_delta_bits": clip_score_difference, "bootstrap_replicates": 1000,
        "clip_max_prediction_difference_vs_saved": (frame[BASELINE] - frame["stage5_p_positive"]).abs().max(),
    }, indent=2) + "\n")
    print(scorecard.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
