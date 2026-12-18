"""Compare leaderboard-oriented ST3 heads on painting-grouped out-of-fold predictions."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from st3_clip_baseline import KEY, SHARED_CLIP_CACHE, SUBTASK_DIR, evaluate, vote_counts


EXCLUDED_AT_TEST = {"English", "Arabic", "Chinese"}
SEED = 42


def group_statistics(pairs):
    groups = pd.factorize(pairs["painting"], sort=False)[0]
    return groups, np.bincount(groups)


def center(values, groups, sizes):
    return values - (np.bincount(groups, weights=values) / sizes)[groups]


def scores_by_painting(pairs, predictions):
    groups, sizes = group_statistics(pairs)
    gold = center((pairs["k"] / pairs["n"]).to_numpy(), groups, sizes)
    pred = center(predictions, groups, sizes)
    gold_sq = np.bincount(groups, weights=gold**2)
    pred_sq = np.bincount(groups, weights=pred**2)
    eligible = (sizes >= 3) & (gold_sq > 1e-15)
    corr = np.bincount(groups, weights=gold * pred) / np.sqrt(
        np.maximum(gold_sq * pred_sq, 1e-30)
    )
    return corr[eligible]


def fit_binomial_heads(train, query, features, languages, c_values, low_vote_bias=False):
    """Compute the binomial objective per image and language without duplicating rows."""
    train_rows, inverse = np.unique(train["row"], return_inverse=True)
    image = features[train_rows]
    lang = train["language"].map(languages).to_numpy()
    shape = (len(image), len(languages))
    positive, total = np.zeros(shape), np.zeros(shape)
    low_positive, low_total = np.zeros(shape), np.zeros(shape)
    low = train["n"].lt(5).to_numpy() & low_vote_bias
    high = ~low
    np.add.at(positive, (inverse[high], lang[high]), train.loc[high, "k"])
    np.add.at(total, (inverse[high], lang[high]), train.loc[high, "n"])
    np.add.at(low_positive, (inverse[low], lang[low]), train.loc[low, "k"])
    np.add.at(low_total, (inverse[low], lang[low]), train.loc[low, "n"])
    query_image = features[query["row"].to_numpy()]
    query_lang = query["language"].map(languages).to_numpy()
    query_index = np.arange(len(query))
    width = image.shape[1]
    normalizer = total.sum() + low_total.sum()
    language_end = width + len(languages) * (width + 1)

    def unpack(parameters):
        shared = parameters[:width]
        interaction = parameters[width:language_end].reshape(len(languages), width + 1)
        low_bias = parameters[language_end:-1]
        return shared, interaction[:, :-1], interaction[:, -1], low_bias, parameters[-1]

    results = {}
    initial = np.zeros(language_end + len(languages) * low_vote_bias + 1)
    regularization = np.ones(initial.size - 1)
    regularization[language_end:] = 10
    for c in c_values:
        def objective(parameters):
            shared, interaction, bias, low_bias, intercept = unpack(parameters)
            raw = (image @ shared)[:, None] + image @ interaction.T + bias + intercept
            residual = total * expit(raw) - positive
            loss = (total * np.logaddexp(0, raw) - positive * raw).sum()
            low_gradient = np.empty(0)
            if low_vote_bias:
                low_raw = raw + low_bias
                low_residual = low_total * expit(low_raw) - low_positive
                low_gradient = low_residual.sum(axis=0)
                loss += (low_total * np.logaddexp(0, low_raw) - low_positive * low_raw).sum()
                residual += low_residual
            regularized = regularization * parameters[:-1] / c
            loss += 0.5 * (parameters[:-1] @ regularized)
            gradient = np.r_[
                image.T @ residual.sum(axis=1),
                np.column_stack([(image.T @ residual).T, residual.sum(axis=0)]).ravel(),
                low_gradient,
                residual.sum(),
            ]
            gradient[:-1] += regularized
            return loss / normalizer, gradient / normalizer

        result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                          options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7})
        if not result.success:
            raise RuntimeError(f"Binomial optimization failed: {result.message}")
        initial = result.x
        shared, interaction, bias, _, intercept = unpack(initial)
        logits = query_image @ shared + (query_image @ interaction.T)[query_index, query_lang]
        results[c] = logits + bias[query_lang] + intercept, np.column_stack([interaction, bias])
    return results


def fit_contrast(train, features, languages, initial, penalty):
    """Fine-tune a frozen linear head using mean within-painting Pearson."""
    rows, image_index = np.unique(train["row"], return_inverse=True)
    image = np.column_stack([features[rows], np.ones(len(rows))])
    language_index = train["language"].map(languages).to_numpy()
    groups, sizes = group_statistics(train)
    gold = center((train["k"] / train["n"]).to_numpy(), groups, sizes)
    gold_norm = np.sqrt(np.bincount(groups, weights=gold**2))
    eligible = (sizes >= 3) & (gold_norm > 1e-8)
    if not eligible.any():
        raise ValueError("No paintings are eligible for the contrast objective")
    gold_unit = gold / np.maximum(gold_norm[groups], 1e-8)
    weights = eligible / eligible.sum()

    def objective(change):
        coefficients = initial + change.reshape(initial.shape)
        raw = (image @ coefficients.T)[image_index, language_index]
        values = center(raw, groups, sizes)
        norms = np.sqrt(np.bincount(groups, weights=values**2) + 1e-8)
        corr = np.bincount(groups, weights=values * gold_unit) / norms
        derivatives = (gold_unit - corr[groups] * values / norms[groups]) / norms[groups]
        image_gradient = np.zeros((len(rows), len(languages)))
        np.add.at(image_gradient, (image_index, language_index), weights[groups] * derivatives)
        gradient = -(image_gradient.T @ image).ravel() + penalty * change
        loss = -(weights @ corr) + 0.5 * penalty * (change @ change)
        return loss, gradient

    result = minimize(
        objective, np.zeros(initial.size), jac=True, method="L-BFGS-B",
        options={"maxiter": 100, "ftol": 1e-8},
    )
    # The iteration limit is a fixed fit budget shared across folds.
    if (not result.success and result.status != 1) or not np.isfinite(result.fun):
        raise RuntimeError(f"Contrast optimization failed: {result.message}")
    return initial + result.x.reshape(initial.shape)


def anchor_probabilities(raw, anchor, groups, sizes):
    """Give each painting a shared mean and scale, preserving Pearson."""
    means = ((np.bincount(groups, weights=anchor) / sizes).clip(0.02, 0.98))[groups]
    delta = center(raw, groups, sizes)
    high, low = np.zeros(len(sizes)), np.zeros(len(sizes))
    np.maximum.at(high, groups, delta)
    np.minimum.at(low, groups, delta)
    scale = np.minimum.reduce([
        means * (1 - means),
        (0.99 - means) / np.maximum(high[groups], 1e-12),
        (means - 0.01) / np.maximum(-low[groups], 1e-12),
    ])
    return means + scale * delta


def neighbor_head(train, query, features, language_index):
    """Retrieve language deviations from nearby paintings with prior shrinkage."""
    row_ids, row_inverse = np.unique(train["row"], return_inverse=True)
    query_ids, query_inverse = np.unique(query["row"], return_inverse=True)
    observed = np.full((len(row_ids), len(language_index)), np.nan)
    language = train["language"].map(language_index).to_numpy()
    observed[row_inverse, language] = (train["k"] / train["n"]).to_numpy()
    seen = np.isfinite(observed)
    prior = np.nansum(observed, axis=0) / np.maximum(1, seen.sum(axis=0))
    prior[~seen.any(axis=0)] = np.nanmean(observed)
    # Remove overall painting sentiment while accounting for the observed language mix.
    deviations = observed - prior
    residual = deviations - np.nanmean(deviations, axis=1, keepdims=True)

    similarity = features[query_ids] @ features[row_ids].T
    neighbors = min(48, len(row_ids))
    nearest = np.argpartition(similarity, -neighbors, axis=1)[:, -neighbors:]
    chosen = np.take_along_axis(similarity, nearest, axis=1)
    complement = np.zeros_like(similarity)
    np.put_along_axis(
        complement, nearest, np.exp((chosen - chosen.max(axis=1, keepdims=True)) / 0.10),
        axis=1,
    )
    adjustment = (complement @ np.nan_to_num(residual)) / (complement @ seen + 3)
    return (prior + adjustment)[query_inverse, query["language"].map(language_index)]


def predict(train, extra_votes, query, features, languages, reference_c):
    # Missing cached paintings use a neutral vector and retain their language bias.
    configurations = sorted({reference_c, 0.3, 1.0, 3.0})
    models = fit_binomial_heads(train, query, features, languages, configurations)
    results = {f"logistic_c{c:g}": expit(raw) for c, (raw, _) in models.items()}
    with_extra = pd.concat([train, extra_votes], ignore_index=True)
    extra_models = fit_binomial_heads(with_extra, query, features, languages, (0.3, 1.0))
    results.update({f"all_votes_c{c:g}": expit(raw) for c, (raw, _) in extra_models.items()})
    bias_model = fit_binomial_heads(with_extra, query, features, languages, (0.3,), low_vote_bias=True)
    results["all_votes_low_count_bias"] = expit(bias_model[0.3][0])
    logits, initial = models[reference_c]
    anchor = expit(logits)
    groups, sizes = group_statistics(query)
    results["linearized_logistic"] = anchor_probabilities(logits, anchor, groups, sizes)
    results["neighbor_blend"] = 0.7 * anchor + 0.3 * neighbor_head(
        train.loc[train["has_feature"]], query, features, languages,
    )

    train = train.loc[~train["language"].isin(EXCLUDED_AT_TEST)]
    query_language = query["language"].map(languages).to_numpy()
    query_image = features[query["row"].to_numpy()]
    for penalty in (0.0003, 0.003):
        coefficients = fit_contrast(train, features, languages, initial, penalty)
        change = (coefficients - initial)[query_language]
        residual = np.einsum("ij,ij->i", query_image, change[:, :-1]) + change[:, -1]
        raw = logits + residual
        results[f"pearson_{penalty:g}"] = anchor_probabilities(raw, anchor, groups, sizes)
        results[f"pearson_blend_{penalty:g}"] = 0.5 * (
            anchor + results[f"pearson_{penalty:g}"]
        )
    return {name: values.round(6) for name, values in results.items()}


def load_data(data_dir, cache_dir, feature_npz):
    counts = vote_counts(data_dir, min_votes=1)
    all_train = counts.loc[counts["split"].eq("train"), [*KEY, "k", "n"]].reset_index(drop=True)
    dev_path = data_dir / "phase_inputs/dev/st3_test.csv"
    dev_input = pd.read_csv(dev_path)
    dev = dev_input.merge(
        counts.loc[counts["split"].eq("val") & counts["n"].ge(5), [*KEY, "k", "n"]],
        on=KEY, how="left", validate="one_to_one",
    )
    if dev[["k", "n"]].isna().any().any() or set(all_train["painting"]) & set(dev["painting"]):
        raise ValueError("Invalid official dev pairs or overlapping paintings")
    if feature_npz:
        with np.load(feature_npz, allow_pickle=False) as cache:
            features = cache["features"].astype(np.float64)
            rows = pd.Series(np.arange(len(features)), index=pd.Index(cache["images"]))
        train_images = pd.read_csv(
            data_dir / "annotations/artelingo28_train_val.csv", usecols=["painting", "image_name"],
        ).drop_duplicates().set_index("painting", verify_integrity=True)["image_name"]
        train_paths, dev_paths = all_train["painting"].map(train_images), dev["image"]
    else:
        index = pd.read_json(cache_dir / "image_rows.jsonl", lines=True)
        rows = index.set_index("painting", verify_integrity=True)["row"]
        features = np.load(cache_dir / "clip_l14.npy").astype(np.float64)
        cached_paths = dev["painting"].map(index.set_index("painting")["image"])
        covered = cached_paths.notna()
        if not dev.loc[covered, "image"].str.strip().equals(cached_paths[covered]):
            raise ValueError("Dev image paths disagree with the CLIP cache")
        train_paths, dev_paths = all_train["painting"], dev["painting"]
    if (not rows.index.is_unique or len(rows) != len(features)
            or not np.isfinite(features).all()):
        raise ValueError("Invalid frozen feature cache")
    for pairs, paths in ((all_train, train_paths), (dev, dev_paths)):
        matched = paths.str.strip().map(rows)
        pairs["has_feature"] = matched.notna()
        pairs["row"] = matched.fillna(len(features)).astype(int)
    train = all_train.loc[all_train["n"].ge(5)].reset_index(drop=True)
    extra = all_train.loc[all_train["n"].lt(5)].reset_index(drop=True)
    if feature_npz and (not train["has_feature"].all() or not dev["has_feature"].all()):
        raise ValueError("The supplied NPZ does not cover all official train and dev images")
    features = np.vstack([features, np.zeros(features.shape[1])])
    return train, extra, dev, dev_input, features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=SHARED_CLIP_CACHE)
    parser.add_argument("--feature-npz", type=Path, help="Full-coverage cache from the frozen vision notebook")
    parser.add_argument("--reference-c", type=float, default=0.3)
    parser.add_argument("--output-dir", type=Path, default=SUBTASK_DIR / "results" / "contrast-experiments")
    args = parser.parse_args()
    reference = f"logistic_c{args.reference_c:g}"

    train, extra, dev, dev_input, features = load_data(args.data_dir, args.cache_dir, args.feature_npz)
    languages = {name: i for i, name in enumerate(sorted(set(train["language"]) | set(dev["language"])))}
    extra = extra.loc[extra["language"].isin(languages) & extra["has_feature"]]
    masked_train = ~train["language"].isin(EXCLUDED_AT_TEST).to_numpy()
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof, fold_scores = {}, []
    fold_ids = np.zeros(len(train), dtype=int)

    print(f"Feature coverage: {train.has_feature.sum()}/{len(train)} train, "
          f"{dev.has_feature.sum()}/{len(dev)} dev. Adding {len(extra):,} lower-vote training pairs.",
          flush=True)
    with threadpool_limits(limits=2):
        for fold, (fit_idx, valid_idx) in enumerate(splitter.split(train, groups=train["painting"]), 1):
            fold_ids[valid_idx] = fold
            fit, valid = train.iloc[fit_idx], train.iloc[valid_idx]
            fit_extra = extra.loc[~extra["painting"].isin(valid["painting"])]
            predictions = predict(fit, fit_extra, valid, features, languages, args.reference_c)
            test_like = masked_train[valid_idx]
            for name, values in predictions.items():
                oof.setdefault(name, np.full(len(train), np.nan))[valid_idx] = values
                per_painting = scores_by_painting(valid.loc[test_like], values[test_like])
                fold_scores.append({"fold": fold, "model": name, "test_like_contrast": per_painting.mean()})
            print(f"Fold {fold}/5 complete", flush=True)

        fold_table = pd.DataFrame(fold_scores)
        wide = fold_table.pivot(index="fold", columns="model", values="test_like_contrast")
        comparison = []
        if not all(np.isfinite(values).all() for values in oof.values()):
            raise ValueError("Incomplete OOF predictions")
        baseline = scores_by_painting(train.loc[masked_train], oof[reference][masked_train])
        rng = np.random.default_rng(SEED)
        bootstrap = rng.integers(len(baseline), size=(2000, len(baseline)))
        for name, values in oof.items():
            per_painting = scores_by_painting(train.loc[masked_train], values[masked_train])
            delta = per_painting - baseline
            low, high = np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975])
            all_language = evaluate(train, values)
            comparison.append({
                "model": name, "test_like_contrast": per_painting.mean(),
                "delta_vs_reference": delta.mean(), "delta_ci_low": low, "delta_ci_high": high,
                "fold_wins": int((wide[name] > wide[reference]).sum()),
                "all_language_contrast": all_language["cultural_contrast"],
                "all_language_log_loss_bits": all_language["log_loss_bits"],
            })
        comparison = pd.DataFrame(comparison).sort_values(
            ["test_like_contrast", "all_language_log_loss_bits"], ascending=[False, True],
        )
        chosen = comparison.iloc[0]["model"]
        print(comparison.to_string(index=False), flush=True)
        dev_predictions = predict(train, extra, dev, features, languages, args.reference_c)

    masked_dev = ~dev["language"].isin(EXCLUDED_AT_TEST).to_numpy()
    dev_scores = pd.DataFrame([
        {"model": name, "oof_selected": name == chosen, **evaluate(dev, values),
         "test_like_contrast": scores_by_painting(dev.loc[masked_dev], values[masked_dev]).mean()}
        for name, values in dev_predictions.items()
    ]).sort_values("cultural_contrast", ascending=False)
    print(dev_scores.to_string(index=False), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output_dir / "oof_scores.csv", index=False)
    fold_table.to_csv(args.output_dir / "fold_scores.csv", index=False)
    train[KEY].assign(fold=fold_ids, **oof).to_csv(args.output_dir / "oof_predictions.csv", index=False)
    dev_scores.to_csv(args.output_dir / "dev_scores.csv", index=False)
    dev[KEY].assign(**dev_predictions).to_csv(args.output_dir / "dev_predictions.csv", index=False)
    for name in dict.fromkeys([chosen, reference]):
        submission = dev[KEY].assign(p_positive=dev_predictions[name])
        if not submission[KEY].equals(dev_input[KEY]) or not submission["p_positive"].between(0, 1).all():
            raise ValueError("Invalid dev submission")
        path = args.output_dir / f"st3_{name}_dev_submission.zip"
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("predictions.csv", submission.to_csv(index=False))
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
