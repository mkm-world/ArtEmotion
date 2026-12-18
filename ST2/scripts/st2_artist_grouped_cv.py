"""Refit the fixed ST2 contenders with no artist shared across CV folds.

Usage:
    python /path/to/ST2/scripts/st2_artist_grouped_cv.py DATA_DIR SIGLIP2_CACHE [--output-dir DIR]

Requires the same dependencies as st2_vision_prior_cv.py, plus XGBoost.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from st2_vision_prior_cv import (
    EXCLUDED_FINAL_TARGETS,
    MODELS as VISION_MODELS,
    SUBTASK_DIR,
    load_siglip2,
    load_stage5,
    score_scope,
)

CLIP, SIGLIP2, VISION_BLEND, GBM_BLEND = VISION_MODELS
MODELS = [CLIP, VISION_BLEND, GBM_BLEND]
GBM_NOTEBOOK = SUBTASK_DIR / "notebooks" / "ST2_Optional_GBM_Stacker.ipynb"


def use_artist_folds(stage5):
    art_ids = stage5["train_art"]
    paintings = stage5["artworks"].take(art_ids)
    slugs = paintings.to_series(index=art_ids).str.extract(r"^([^_]+)_.+$", expand=False)
    if slugs.isna().any():
        raise ValueError("A painting lacks an artist prefix in its WikiArt ID.")
    n_folds = stage5["N_FOLDS"]
    fold = pd.Series(-1, index=art_ids, dtype=int)
    for held, (_, valid) in enumerate(GroupKFold(n_folds).split(art_ids, groups=slugs)):
        fold.iloc[valid] = held
    assignments = pd.DataFrame({"painting": paintings, "artist": slugs, "fold": fold})
    if fold.lt(0).any() or not assignments.groupby("artist")["fold"].nunique().eq(1).all():
        raise ValueError("Artist groups were not assigned intact.")
    print(assignments.groupby("fold").agg(
        paintings=("painting", "size"), artists=("artist", "nunique"),
    ).to_string(), flush=True)

    # Keep the previous reveal masks so the fold grouping is the only protocol change.
    for key in ("triples", "cv_rows"):
        stage5[key]["fold"] = stage5[key]["art"].map(fold)
    stage5["fold"] = fold
    stage5["fold_rows"] = {
        held: stage5["cv_rows"].loc[stage5["cv_rows"]["fold"].eq(held)]
        for held in stage5["fold_ids"]
    }
    stage5["reveal_art"] = {
        held: stage5["artwork_index_by_reveal"](rows)
        for held, rows in stage5["fold_rows"].items()
    }
    return assignments


def stage5_predictions(stage5, name, setting):
    result = np.empty(len(stage5["cv_rows"]))
    for held, rows in stage5["fold_rows"].items():
        result[rows.index] = stage5["predict_held"]((held,), held, setting)
        print(f"{name} · artist fold {held + 1}/{stage5['N_FOLDS']}", flush=True)
    return result


def calibrated_gbm_predictions(stage5):
    cells = json.loads(GBM_NOTEBOOK.read_text())["cells"]
    context = dict(stage5)

    def run_cell(index, *, stop_before=None):
        code = "".join(cells[index]["source"])
        if stop_before is not None:
            code = code[:code.index(stop_before)]
        exec(compile(code, f"{GBM_NOTEBOOK.name}:cell-{index}", "exec"), context)

    # Reuse the original feature construction, booster, and calibration with the new folds.
    run_cell(1, stop_before="def task_file")
    run_cell(11)
    run_cell(12)
    run_cell(14, stop_before="cv_weights =")
    pd.testing.assert_frame_equal(context["cv_rows"], stage5["cv_rows"])
    settings = pd.read_csv(SUBTASK_DIR / "results" / "xgboost" / "cv_settings.csv")
    setting = settings.loc[settings["calibrated"]].sort_values("cv_log_loss_bits").iloc[0]
    leaves, iterations, include_image = int(setting["leaves"]), int(setting["iterations"]), bool(setting["include_image"])

    def predict(excluded, held):
        return context["held_predictions"](excluded, held, leaves, include_image, (iterations,))[iterations]

    cv = context["cv_rows"]
    result = np.empty(len(cv))
    for held, rows in context["fold_rows"].items():
        inner = cv.loc[cv["fold"].ne(held)]
        predictions = pd.Series(index=inner.index, dtype=float)
        for inner_fold, inner_rows in context["fold_rows"].items():
            if inner_fold != held:
                excluded = tuple(sorted((held, inner_fold)))
                predictions.loc[inner_rows.index] = predict(excluded, inner_fold)
        calibrator = context["fit_calibrator"](
            inner, predictions.to_numpy(), context["calibration_weights"](inner),
        )
        result[rows.index] = context["apply_calibrator"](predict((held,), held), calibrator)
        print(f"XGBoost + nested calibration · artist fold {held + 1}/{stage5['N_FOLDS']}", flush=True)
    return result, {
        "leaves": leaves, "iterations": iterations, "include_image": include_image, "calibrated": True,
        "xgboost_version": context["xgb"].__version__,
    }


def run(data_dir, siglip2_cache):
    stage5 = load_stage5(data_dir)
    assignments = use_artist_folds(stage5)
    settings = pd.read_csv(SUBTASK_DIR / "results" / "clip-image-prior" / "cv_settings.csv").iloc[0]
    if settings["calibrated"]:
        raise ValueError("Expected the original uncalibrated Stage 5 configuration.")
    setting = int(settings["pca_components"]), float(settings["image_penalty"])
    clip = stage5_predictions(stage5, CLIP, setting)
    gbm, gbm_settings = calibrated_gbm_predictions(stage5)

    features, covered, cache_key = load_siglip2(stage5, siglip2_cache)
    stage5.update(vectors=features, embedding_row=covered, has_image=covered >= 0)
    for function in ("image_features", "train_image_mf"):
        stage5[function].cache_clear()
    siglip2 = stage5_predictions(stage5, SIGLIP2, setting)

    cv = stage5["cv_rows"]
    frame = cv[["fold", "mask", "n_revealed", "k_target", "n_target"]].assign(
        painting=stage5["artworks"].take(cv["art"]),
        artist=cv["art"].map(assignments["artist"]),
        source_language=stage5["languages"].take(cv["source"]),
        target_language=stage5["languages"].take(cv["target"]),
    )
    frame[CLIP], frame[SIGLIP2], frame["Calibrated XGBoost"] = clip, siglip2, gbm
    frame[VISION_BLEND] = 0.5 * clip + 0.5 * siglip2
    frame[GBM_BLEND] = 0.8 * clip + 0.2 * gbm
    probabilities = frame[[*MODELS, SIGLIP2, "Calibrated XGBoost"]].to_numpy()
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Invalid out-of-fold probabilities.")
    metadata = {
        "fold_group": "WikiArt painting ID prefix before first underscore",
        "folds": stage5["N_FOLDS"], "training_paintings": len(assignments),
        "training_artists": assignments["artist"].nunique(),
        "validation_masks_per_painting": stage5["N_MASKS"],
        "bootstrap_cluster": "artist", "bootstrap_replicates": 1000,
        "excluded_proxy_targets": sorted(EXCLUDED_FINAL_TARGETS),
        "pca_components": setting[0], "image_penalty": setting[1],
        "siglip2_cache_key": cache_key, "xgboost": gbm_settings,
    }
    return frame, assignments, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("siglip2_cache", type=Path)
    parser.add_argument("--output-dir", type=Path, default=SUBTASK_DIR / "results" / "artist-grouped")
    args = parser.parse_args()

    with threadpool_limits(limits=1):
        frame, assignments, metadata = run(args.data_dir, args.siglip2_cache)
    proxy = frame.loc[~frame["target_language"].isin(EXCLUDED_FINAL_TARGETS)]
    scorecard = score_scope(proxy, "final_target_proxy", models=MODELS, cluster="artist")
    by_fold = pd.concat([
        score_scope(rows, f"fold_{held + 1}", models=MODELS, cluster="artist")
        for held, rows in proxy.groupby("fold")
    ], ignore_index=True)
    metadata["proxy_artists"] = proxy["artist"].nunique()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scorecard.to_csv(args.output_dir / "cv_scorecard.csv", index=False)
    by_fold.to_csv(args.output_dir / "cv_by_fold.csv", index=False)
    assignments.to_csv(args.output_dir / "artist_folds.csv", index=False)
    frame.to_csv(args.output_dir / "oof_predictions.csv.gz", index=False)
    (args.output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(scorecard.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
