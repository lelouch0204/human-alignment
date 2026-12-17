"""Mechanistic layer depth, subspace geometry, and zero-training fix probing on Baker silhouettes."""
from __future__ import annotations

import os

# Avoid OpenBLAS/OMP thread thrashing on small linear-probe GEMMs.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from human_alignment.baker import CONDITIONS, validate_manifest
from human_alignment.clean_recognition import digest
from human_alignment.geirhos import (
    DEFAULT_ALPHAS,
    _fmt,
    _json_safe,
    _macro_micro_accuracy,
    _select_alpha_cv,
    evaluate_clean_cv_centroid,
    evaluate_clean_cv_linear_probe,
    fit_multinomial_logreg,
    fit_nearest_centroid,
    l2_normalize,
    predict_multinomial_logreg,
    predict_nearest_centroid,
    stratified_kfold_indices,
)
from human_alignment.geirhos_mechanistic import FAMILY_GRID_SIZES, FAMILY_POOLS, LAYERS
from human_alignment.geirhos_mechanistic_vis import (
    AXIS_LINE,
    CANVAS_BG,
    FAMILY_TITLES,
    GRID_LINE,
    HEAD_SHADE,
    PANEL_BG,
    SCALE,
    TEXT_DARK,
    TEXT_MUTED,
    VARIANT_COLORS,
    VARIANT_LABELS,
    VARIANT_MARKERS,
    VARIANT_ORDER,
    _draw_dashed_segment,
    _draw_marker,
    _draw_series,
    _draw_text,
    _font,
    _map_y,
    _text_size,
)
from human_alignment.geirhos_subspace import (
    DEFAULT_LAMBDAS,
    DEFAULT_SUBSPACE_ALPHA,
    DEFAULT_ZCA_EPS,
    _per_sample_zscore,
    apply_abtt,
    apply_zca,
    compute_principal_angles,
    fit_abtt,
    fit_zca,
    normalized_centroid_scores,
    orthonormal_centered_subspace,
    participation_ratio,
)
from human_alignment.models import FAMILIES, VARIANTS, checkpoint_name

REPRESENTATIONS = ("pre_logits", "triplet_logits")
BAKER_ABTT_KS = (0, 1, 2, 5)
BAKER_ZCA_EPS = DEFAULT_ZCA_EPS
FIT_SOURCES = ("baker_ref", "geirhos_clean")


def _expected_npz_keys(family: str) -> list[str]:
    keys = ["pre_logits", "triplet_logits"]
    for layer_name in LAYERS:
        for pool in FAMILY_POOLS[family]:
            keys.append(f"{layer_name}__{pool}")
    return keys


def cmd_extract(args: argparse.Namespace) -> None:
    """Extract per-layer and head embeddings for one Baker SavedModel checkpoint."""
    from human_alignment.models import VisionModel, load_images

    rows = validate_manifest(args.manifest)
    manifest_sha = digest(args.manifest)
    image_ids = [r["image_id"] for r in rows]

    out_dir = Path(args.out).resolve()
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    name = checkpoint_name(args.family, args.variant)
    npz_path = emb_dir / f"{name}.npz"
    meta_path = emb_dir / f"{name}.meta.json"
    expected_keys = _expected_npz_keys(args.family)

    if npz_path.is_file() and not args.overwrite:
        with np.load(npz_path, allow_pickle=False) as cached:
            if (
                "manifest_sha256" in cached
                and "image_ids" in cached
                and cached["manifest_sha256"].item() == manifest_sha
                and cached["image_ids"].tolist() == image_ids
                and all(k in cached for k in expected_keys)
            ):
                print(f"[extract] Reusing validated cache: {npz_path}", flush=True)
                return

    grid_size = FAMILY_GRID_SIZES[args.family]
    n_patches = grid_size * grid_size

    model = VisionModel(args.family, args.variant, cache_dir=args.models, download=False)
    spec_shape = model.input_spec.shape.as_list()
    height = int(spec_shape[1]) if spec_shape[1] else 224
    width = int(spec_shape[2]) if spec_shape[2] else 224

    paths = [r["_path"] for r in rows]
    batch_size = int(args.batch_size)
    layer_chunks: dict[str, list[np.ndarray]] = {k: [] for k in expected_keys}
    embed_dims: dict[str, int] = {}

    for start in range(0, len(paths), batch_size):
        end = min(start + batch_size, len(paths))
        batch = load_images(paths[start:end], size=(width, height))
        outputs = model.predict(batch)

        for rep in REPRESENTATIONS:
            if rep not in outputs:
                raise KeyError(f"Missing {rep} in {name} outputs: {sorted(outputs)}")
            arr = np.array(outputs[rep], dtype=np.float32, copy=True)
            if arr.ndim != 2 or not np.isfinite(arr).all():
                raise ValueError(f"Invalid {rep} for {name} at batch {start}")
            embed_dims.setdefault(rep, int(arr.shape[1]))
            layer_chunks[rep].append(arr)

        for layer_name in LAYERS:
            if layer_name not in outputs:
                raise KeyError(f"Missing {layer_name} in {name} outputs: {sorted(outputs)}")
            tok = np.asarray(outputs[layer_name], dtype=np.float32)
            if tok.ndim != 3 or not np.isfinite(tok).all():
                raise ValueError(f"Invalid {layer_name} tensor shape/values for {name} at batch {start}")

            if args.family == "dino":
                if tok.shape[1] != 1 + n_patches:
                    raise ValueError(
                        f"Expected {1 + n_patches} tokens for dino {layer_name}, got {tok.shape}"
                    )
                cls_tok = tok[:, 0, :].copy()
                patches = tok[:, 1:, :]
                layer_chunks[f"{layer_name}__cls"].append(cls_tok)
                layer_chunks[f"{layer_name}__mean_patch"].append(
                    patches.mean(axis=1).astype(np.float32, copy=True)
                )
            else:
                if tok.shape[1] != n_patches:
                    raise ValueError(
                        f"Expected {n_patches} tokens for siglip {layer_name}, got {tok.shape}"
                    )
                patches = tok
                layer_chunks[f"{layer_name}__mean_patch"].append(
                    patches.mean(axis=1).astype(np.float32, copy=True)
                )

        del outputs

    payload: dict[str, np.ndarray] = {
        "manifest_sha256": np.asarray(manifest_sha),
        "family": np.asarray(args.family),
        "variant": np.asarray(args.variant),
        "image_ids": np.asarray(image_ids),
    }
    for key, chunks in layer_chunks.items():
        arr = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in {key} for {name}")
        payload[key] = arr

    np.savez(npz_path, **payload)
    meta = {
        "checkpoint_name": name,
        "family": args.family,
        "variant": args.variant,
        "manifest_sha256": manifest_sha,
        "n_images": len(image_ids),
        "grid_size": grid_size,
        "input_size": [height, width],
        "embed_dims": embed_dims,
        "arrays": {k: list(v.shape) for k, v in payload.items() if v.ndim >= 1},
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[extract] Saved {npz_path} ({len(image_ids)} images)", flush=True)


def _index_baker_rows(rows: list[dict]) -> dict:
    """Build aligned reference and paired test source indices from validated Baker rows."""
    categories = tuple(sorted({r["category"] for r in rows}))
    cat_to_idx = {c: i for i, c in enumerate(categories)}

    ref_indices = [i for i, r in enumerate(rows) if r["split"] == "reference"]
    y_ref = np.asarray([cat_to_idx[rows[i]["category"]] for i in ref_indices], dtype=np.int64)

    source_cond_idx: dict[str, dict[str, int]] = {}
    for i, r in enumerate(rows):
        if r["split"] == "test":
            source_cond_idx.setdefault(r["source_id"], {})[r["condition"]] = i

    test_sources = sorted(source_cond_idx)
    cond_indices = {
        cond: np.asarray([source_cond_idx[s][cond] for s in test_sources], dtype=np.int64)
        for cond in CONDITIONS
    }
    y_sources = np.asarray(
        [cat_to_idx[rows[cond_indices["intact"][k]]["category"]] for k in range(len(test_sources))],
        dtype=np.int64,
    )
    return {
        "categories": categories,
        "n_classes": len(categories),
        "ref_indices": np.asarray(ref_indices, dtype=np.int64),
        "y_ref": y_ref,
        "test_sources": test_sources,
        "cond_indices": cond_indices,
        "y_sources": y_sources,
    }


def _category_balanced_mean(values: np.ndarray, y: np.ndarray, n_classes: int) -> float:
    """Average per-sample metric equally across categories."""
    per_cat = []
    for c in range(n_classes):
        mask = y == c
        if np.any(mask):
            per_cat.append(float(np.mean(values[mask])))
    return float(np.mean(per_cat)) if per_cat else float("nan")


def _score_condition_predictions(
    preds_by_cond: dict[str, np.ndarray],
    y_sources: np.ndarray,
    n_classes: int,
    ref_cv: dict | None = None,
) -> dict:
    """Compute macro/micro accuracies and disruption costs from condition predictions."""
    out: dict = {}
    if ref_cv is not None:
        out["ref_cv"] = ref_cv
    for cond in CONDITIONS:
        macro, micro = _macro_micro_accuracy(y_sources, preds_by_cond[cond], n_classes)
        out[cond] = {"macro_acc": macro, "micro_acc": micro}
    intact_acc = out["intact"]["macro_acc"]
    global_acc = out["global_disrupted"]["macro_acc"]
    local_acc = out["local_disrupted"]["macro_acc"]
    out["global_cost"] = float(intact_acc - global_acc)
    out["local_cost"] = float(intact_acc - local_acc)
    out["global_minus_local_cost"] = float(local_acc - global_acc)
    return out


def _paired_cosine_distances(
    emb: np.ndarray,
    cond_indices: dict[str, np.ndarray],
    y_sources: np.ndarray,
    n_classes: int,
) -> dict[str, float]:
    """Compute category-balanced paired cosine distances from intact to global/local."""
    x_intact = l2_normalize(emb[cond_indices["intact"]])
    x_global = l2_normalize(emb[cond_indices["global_disrupted"]])
    x_local = l2_normalize(emb[cond_indices["local_disrupted"]])
    dg_vec = 1.0 - np.sum(x_intact * x_global, axis=1)
    dl_vec = 1.0 - np.sum(x_intact * x_local, axis=1)
    dg = _category_balanced_mean(dg_vec, y_sources, n_classes)
    dl = _category_balanced_mean(dl_vec, y_sources, n_classes)
    return {
        "global_distance": dg,
        "local_distance": dl,
        "global_minus_local_distance": float(dg - dl),
    }


def _evaluate_nearest_centroid_on_baker(
    emb: np.ndarray,
    baker_idx: dict,
    seed: int,
) -> dict:
    """Fit nearest centroid on intact Baker references and evaluate all test conditions."""
    ref_indices = baker_idx["ref_indices"]
    y_ref = baker_idx["y_ref"]
    cond_indices = baker_idx["cond_indices"]
    y_sources = baker_idx["y_sources"]
    n_classes = baker_idx["n_classes"]

    cent_cv = evaluate_clean_cv_centroid(emb[ref_indices], y_ref, n_classes, seed=seed)
    centroids = cent_cv["centroids"]
    preds = {
        cond: predict_nearest_centroid(emb[cond_indices[cond]], centroids)
        for cond in CONDITIONS
    }
    res = _score_condition_predictions(
        preds,
        y_sources,
        n_classes,
        ref_cv={"macro_acc": cent_cv["macro_acc"], "micro_acc": cent_cv["micro_acc"]},
    )
    res.update(_paired_cosine_distances(emb, cond_indices, y_sources, n_classes))
    return {"metrics": res, "centroids": centroids}


def _evaluate_linear_probe_on_baker(
    emb: np.ndarray,
    baker_idx: dict,
    seed: int,
) -> dict:
    """Fit nested-CV multinomial logistic probe on Baker references and evaluate test conditions."""
    ref_indices = baker_idx["ref_indices"]
    y_ref = baker_idx["y_ref"]
    cond_indices = baker_idx["cond_indices"]
    y_sources = baker_idx["y_sources"]
    n_classes = baker_idx["n_classes"]

    probe_cv = evaluate_clean_cv_linear_probe(emb[ref_indices], y_ref, n_classes, seed=seed)
    w_probe, b_probe = probe_cv["W"], probe_cv["b"]
    preds = {
        cond: predict_multinomial_logreg(emb[cond_indices[cond]], w_probe, b_probe)
        for cond in CONDITIONS
    }
    res = _score_condition_predictions(
        preds,
        y_sources,
        n_classes,
        ref_cv={
            "macro_acc": probe_cv["macro_acc"],
            "micro_acc": probe_cv["micro_acc"],
            "best_alpha": probe_cv["best_alpha"],
        },
    )
    return {"metrics": res, "probe": (w_probe, b_probe)}


def _source_disjoint_condition_decoding(
    x_cond: np.ndarray,
    y_sources: np.ndarray,
    folds: list[np.ndarray],
    n_classes: int,
    l2_alpha: float,
) -> dict:
    """Run 4-fold source-disjoint category decoding within a single Baker test condition."""
    oof_preds = np.empty(len(y_sources), dtype=np.int64)
    n_all = np.arange(len(y_sources))
    fold_micro_accs: list[float] = []

    for val_idx in folds:
        train_mask = np.ones(len(y_sources), dtype=bool)
        train_mask[val_idx] = False
        tr_idx = n_all[train_mask]
        w, b = fit_multinomial_logreg(
            x_cond[tr_idx], y_sources[tr_idx], n_classes=n_classes, l2_alpha=l2_alpha
        )
        preds = predict_multinomial_logreg(x_cond[val_idx], w, b)
        oof_preds[val_idx] = preds
        fold_micro_accs.append(float(np.mean(preds == y_sources[val_idx])))

    macro_acc, micro_acc = _macro_micro_accuracy(y_sources, oof_preds, n_classes)
    return {
        "macro_acc": macro_acc,
        "micro_acc": micro_acc,
        "fold_micro_accs": fold_micro_accs,
        "fold_micro_std": float(np.std(fold_micro_accs)),
    }


def analyze_baker_subspace_geometry(
    emb: np.ndarray,
    baker_idx: dict,
    subspace_alpha: float = DEFAULT_SUBSPACE_ALPHA,
    seed: int = 2026,
) -> dict:
    """Compute Study 3 PR, category-vs-condition principal angles, and 4-fold test decoding."""
    ref_indices = baker_idx["ref_indices"]
    y_ref = baker_idx["y_ref"]
    cond_indices = baker_idx["cond_indices"]
    y_sources = baker_idx["y_sources"]
    n_classes = baker_idx["n_classes"]
    n_sources = len(y_sources)

    x_ref = emb[ref_indices]
    x_by_cond = {cond: emb[cond_indices[cond]] for cond in CONDITIONS}

    pr_out = {
        "reference": {
            "centered": participation_ratio(x_ref, normalize_rows=False),
            "unit_centered": participation_ratio(x_ref, normalize_rows=True),
        }
    }
    for cond in CONDITIONS:
        pr_out[cond] = {
            "centered": participation_ratio(x_by_cond[cond], normalize_rows=False),
            "unit_centered": participation_ratio(x_by_cond[cond], normalize_rows=True),
        }

    # 9-way category subspace fitted on intact Baker references vs. 3-way condition subspace on test.
    w_cat, _ = fit_multinomial_logreg(
        x_ref, y_ref, n_classes=n_classes, l2_alpha=subspace_alpha
    )
    q_cat = orthonormal_centered_subspace(w_cat)

    x_test_all = np.concatenate([x_by_cond[c] for c in CONDITIONS], axis=0)
    y_cond = np.concatenate(
        [np.full(n_sources, c_idx, dtype=np.int64) for c_idx in range(len(CONDITIONS))]
    )
    w_cond, _ = fit_multinomial_logreg(
        x_test_all, y_cond, n_classes=len(CONDITIONS), l2_alpha=subspace_alpha
    )
    q_cond = orthonormal_centered_subspace(w_cond)

    raw_angles = compute_principal_angles(q_cat, q_cond)
    subspace_angles = {
        "rank_category": raw_angles["rank_shape"],
        "rank_condition": raw_angles["rank_texture"],
        "principal_angles_deg": raw_angles["principal_angles_deg"],
        "mean_principal_angle_deg": raw_angles["mean_principal_angle_deg"],
        "min_principal_angle_deg": raw_angles["min_principal_angle_deg"],
        "max_principal_angle_deg": raw_angles["max_principal_angle_deg"],
        "mean_cos2_overlap": raw_angles["mean_cos2_overlap"],
        "sum_cos2_overlap": raw_angles["sum_cos2_overlap"],
    }

    folds = stratified_kfold_indices(y_sources, n_splits=4, seed=seed)
    decoding = {
        cond: _source_disjoint_condition_decoding(
            x_by_cond[cond],
            y_sources=y_sources,
            folds=folds,
            n_classes=n_classes,
            l2_alpha=subspace_alpha,
        )
        for cond in CONDITIONS
    }

    return {
        "l2_alpha": float(subspace_alpha),
        "participation_ratio": pr_out,
        "category_vs_condition_angles": subspace_angles,
        "source_disjoint_decoding": decoding,
    }


def _centered_logit_scores(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute per-sample centered and z-scored linear probe logits."""
    logits = l2_normalize(x) @ w + b
    return _per_sample_zscore(logits)


def analyze_baker_distillation_subtraction(
    embs_by_var: dict[str, np.ndarray],
    baker_idx: dict,
    full_centroids: dict[str, np.ndarray],
    full_probes: dict[str, tuple[np.ndarray, np.ndarray]],
    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    n_splits: int = 5,
    seed: int = 2026,
) -> dict:
    """Study 5A: Base + lambda * (AligNet - UnAligNet) score fusion without Baker test labels."""
    ref_indices = baker_idx["ref_indices"]
    y_ref = baker_idx["y_ref"]
    cond_indices = baker_idx["cond_indices"]
    y_sources = baker_idx["y_sources"]
    n_classes = baker_idx["n_classes"]
    n_ref = len(y_ref)

    outer_folds = stratified_kfold_indices(y_ref, n_splits=n_splits, seed=seed)
    n_all = np.arange(n_ref)

    cent_ref_oof = {v: np.empty((n_ref, n_classes), dtype=np.float64) for v in VARIANTS}
    probe_ref_oof = {v: np.empty((n_ref, n_classes), dtype=np.float64) for v in VARIANTS}

    for fold_id, val_idx in enumerate(outer_folds):
        train_mask = np.ones(n_ref, dtype=bool)
        train_mask[val_idx] = False
        tr_idx = n_all[train_mask]
        for variant in VARIANTS:
            x_r = embs_by_var[variant][ref_indices]
            c_fold = fit_nearest_centroid(x_r[tr_idx], y_ref[tr_idx], n_classes)
            cent_ref_oof[variant][val_idx] = normalized_centroid_scores(x_r[val_idx], c_fold)

            inner_alpha = _select_alpha_cv(
                x_r[tr_idx],
                y_ref[tr_idx],
                n_classes,
                alphas,
                n_splits=min(3, len(outer_folds)),
                seed=seed + fold_id + 1,
            )
            w_f, b_f = fit_multinomial_logreg(x_r[tr_idx], y_ref[tr_idx], n_classes, l2_alpha=inner_alpha)
            probe_ref_oof[variant][val_idx] = _centered_logit_scores(x_r[val_idx], w_f, b_f)

    cent_cond_scores = {
        v: {
            cond: normalized_centroid_scores(embs_by_var[v][cond_indices[cond]], full_centroids[v])
            for cond in CONDITIONS
        }
        for v in VARIANTS
    }
    probe_cond_scores = {
        v: {
            cond: _centered_logit_scores(
                embs_by_var[v][cond_indices[cond]], full_probes[v][0], full_probes[v][1]
            )
            for cond in CONDITIONS
        }
        for v in VARIANTS
    }

    out: dict[str, dict[str, dict]] = {"nearest_centroid": {}, "linear_probe": {}}
    for readout, ref_oof_map, cond_score_map in (
        ("nearest_centroid", cent_ref_oof, cent_cond_scores),
        ("linear_probe", probe_ref_oof, probe_cond_scores),
    ):
        for lam in lambdas:
            lam_key = f"{lam:g}"
            ref_fused = ref_oof_map["base"] + lam * (
                ref_oof_map["alignet"] - ref_oof_map["unalignet"]
            )
            ref_preds = np.asarray(ref_fused.argmax(axis=1), dtype=np.int64)
            ref_macro, ref_micro = _macro_micro_accuracy(y_ref, ref_preds, n_classes)

            preds_by_cond = {}
            for cond in CONDITIONS:
                fused = cond_score_map["base"][cond] + lam * (
                    cond_score_map["alignet"][cond] - cond_score_map["unalignet"][cond]
                )
                preds_by_cond[cond] = np.asarray(fused.argmax(axis=1), dtype=np.int64)

            out[readout][lam_key] = _score_condition_predictions(
                preds_by_cond,
                y_sources,
                n_classes,
                ref_cv={"macro_acc": ref_macro, "micro_acc": ref_micro},
            )
    return out


def _evaluate_transform_baker_ref(
    emb: np.ndarray,
    baker_idx: dict,
    fit_apply_fn,
    n_splits: int = 5,
    seed: int = 2026,
) -> dict:
    """Fit transform on Baker reference images (with leak-free ref CV) and score test conditions."""
    ref_indices = baker_idx["ref_indices"]
    y_ref = baker_idx["y_ref"]
    cond_indices = baker_idx["cond_indices"]
    y_sources = baker_idx["y_sources"]
    n_classes = baker_idx["n_classes"]

    x_ref = emb[ref_indices]
    folds = stratified_kfold_indices(y_ref, n_splits=n_splits, seed=seed)
    oof_preds = np.empty(len(y_ref), dtype=np.int64)
    n_all = np.arange(len(y_ref))

    for val_idx in folds:
        train_mask = np.ones(len(y_ref), dtype=bool)
        train_mask[val_idx] = False
        tr_idx = n_all[train_mask]
        x_tr_t, x_val_t = fit_apply_fn(x_ref[tr_idx], [x_ref[val_idx]])
        centroids_f = fit_nearest_centroid(x_tr_t, y_ref[tr_idx], n_classes)
        oof_preds[val_idx] = predict_nearest_centroid(x_val_t[0], centroids_f)

    ref_macro, ref_micro = _macro_micro_accuracy(y_ref, oof_preds, n_classes)

    x_ref_t, x_conds_t = fit_apply_fn(x_ref, [emb[cond_indices[c]] for c in CONDITIONS])
    centroids_full = fit_nearest_centroid(x_ref_t, y_ref, n_classes)
    preds_by_cond = {
        cond: predict_nearest_centroid(x_c_t, centroids_full)
        for cond, x_c_t in zip(CONDITIONS, x_conds_t)
    }
    return _score_condition_predictions(
        preds_by_cond,
        y_sources,
        n_classes,
        ref_cv={"macro_acc": ref_macro, "micro_acc": ref_micro},
    )


def _evaluate_transform_geirhos_clean(
    emb: np.ndarray,
    x_geirhos_clean: np.ndarray,
    baker_idx: dict,
    fit_apply_fn,
    n_splits: int = 5,
    seed: int = 2026,
) -> dict:
    """Fit transform zero-shot on Geirhos clean ImageNetV2 embeddings and evaluate on Baker."""
    ref_indices = baker_idx["ref_indices"]
    y_ref = baker_idx["y_ref"]
    cond_indices = baker_idx["cond_indices"]
    y_sources = baker_idx["y_sources"]
    n_classes = baker_idx["n_classes"]

    _, transformed = fit_apply_fn(
        x_geirhos_clean,
        [emb[ref_indices], *(emb[cond_indices[c]] for c in CONDITIONS)],
    )
    x_ref_t = transformed[0]
    x_conds_t = transformed[1:]

    ref_cv = evaluate_clean_cv_centroid(x_ref_t, y_ref, n_classes, n_splits=n_splits, seed=seed)
    centroids_full = ref_cv["centroids"]
    preds_by_cond = {
        cond: predict_nearest_centroid(x_c_t, centroids_full)
        for cond, x_c_t in zip(CONDITIONS, x_conds_t)
    }
    return _score_condition_predictions(
        preds_by_cond,
        y_sources,
        n_classes,
        ref_cv={"macro_acc": ref_cv["macro_acc"], "micro_acc": ref_cv["micro_acc"]},
    )


def analyze_baker_abtt_and_zca(
    emb: np.ndarray,
    x_geirhos_clean: np.ndarray,
    baker_idx: dict,
    abtt_ks: tuple[int, ...] = BAKER_ABTT_KS,
    zca_eps: tuple[float, ...] = BAKER_ZCA_EPS,
    n_splits: int = 5,
    seed: int = 2026,
) -> dict:
    """Study 5B: evaluate ABTT and ZCA fitted on Baker references and Geirhos clean images."""
    out: dict[str, dict] = {}
    for fit_source in FIT_SOURCES:
        abtt_out: dict[str, dict] = {}
        for k in abtt_ks:
            def _fit_apply_abtt(x_fit: np.ndarray, targets: list[np.ndarray], k_val: int = k):
                mu, v_top = fit_abtt(x_fit, k_val)
                return apply_abtt(x_fit, mu, v_top), [apply_abtt(t, mu, v_top) for t in targets]

            if fit_source == "baker_ref":
                abtt_out[str(k)] = _evaluate_transform_baker_ref(
                    emb, baker_idx, _fit_apply_abtt, n_splits=n_splits, seed=seed
                )
            else:
                abtt_out[str(k)] = _evaluate_transform_geirhos_clean(
                    emb, x_geirhos_clean, baker_idx, _fit_apply_abtt, n_splits=n_splits, seed=seed
                )

        zca_out: dict[str, dict] = {}
        for eps in zca_eps:
            def _fit_apply_zca(x_fit: np.ndarray, targets: list[np.ndarray], eps_val: float = eps):
                mu, vt, inv_sqrt = fit_zca(x_fit, eps_val)
                return apply_zca(x_fit, mu, vt, inv_sqrt), [
                    apply_zca(t, mu, vt, inv_sqrt) for t in targets
                ]

            if fit_source == "baker_ref":
                zca_out[f"{eps:g}"] = _evaluate_transform_baker_ref(
                    emb, baker_idx, _fit_apply_zca, n_splits=n_splits, seed=seed
                )
            else:
                zca_out[f"{eps:g}"] = _evaluate_transform_geirhos_clean(
                    emb, x_geirhos_clean, baker_idx, _fit_apply_zca, n_splits=n_splits, seed=seed
                )

        out[fit_source] = {"all_but_the_top": abtt_out, "zca": zca_out}
    return out


def _load_geirhos_clean_embeddings(
    clean_manifest_path: Path,
    clean_emb_dir: Path,
    representations: tuple[str, ...] = REPRESENTATIONS,
) -> tuple[str, dict[str, dict[str, np.ndarray]]]:
    """Load Geirhos clean ImageNetV2 embeddings for zero-shot Study 5B fitting."""
    clean_manifest_path = Path(clean_manifest_path).resolve()
    clean_emb_dir = Path(clean_emb_dir).resolve()
    clean_manifest = json.loads(clean_manifest_path.read_text(encoding="utf-8"))
    if clean_manifest.get("schema_version") != 1:
        raise ValueError(f"Expected schema_version 1 in {clean_manifest_path}")

    clean_manifest_sha = digest(clean_manifest_path)
    all_rows = clean_manifest.get("images", [])
    if not all_rows:
        raise ValueError(f"Clean manifest contains no images: {clean_manifest_path}")
    all_image_ids = [r["image_id"] for r in all_rows]
    clean_indices = [i for i, r in enumerate(all_rows) if r["dataset"] == "clean"]
    if not clean_indices:
        raise ValueError(f"No clean entries found in {clean_manifest_path}")

    clean_caches: dict[str, dict[str, np.ndarray]] = {}
    for family in FAMILIES:
        for variant in VARIANTS:
            cname = checkpoint_name(family, variant)
            npz_path = clean_emb_dir / f"{cname}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing Geirhos clean embedding cache: {npz_path}")
            with np.load(npz_path, allow_pickle=False) as saved:
                if saved["manifest_sha256"].item() != clean_manifest_sha:
                    raise ValueError(f"Geirhos clean manifest SHA mismatch in {npz_path}")
                if saved["image_ids"].tolist() != all_image_ids:
                    raise ValueError(f"Geirhos clean image_ids order mismatch in {npz_path}")
                clean_caches[cname] = {
                    rep: saved[rep][clean_indices].astype(np.float64) for rep in representations
                }
    return clean_manifest_sha, clean_caches


def _extract_baker_layer_series(report: dict, family: str, variant: str, metric_key: str) -> list[float]:
    pool = "cls" if family == "dino" else "mean_patch"
    layers_dict = report["study_1"]["families"][family]["models"][variant]["layers"]
    vals: list[float] = []
    for layer_key in [*LAYERS, "pre_logits"]:
        pkey = "pre_logits" if layer_key == "pre_logits" else pool
        nc = layers_dict[layer_key][pkey]["nearest_centroid"]
        if metric_key == "intact":
            vals.append(float(nc["intact"]["macro_acc"]) * 100.0)
        elif metric_key == "global_disrupted":
            vals.append(float(nc["global_disrupted"]["macro_acc"]) * 100.0)
        elif metric_key == "local_disrupted":
            vals.append(float(nc["local_disrupted"]["macro_acc"]) * 100.0)
        elif metric_key == "local_cost":
            vals.append(float(nc["local_cost"]) * 100.0)
        else:
            raise ValueError(f"Unknown Baker layer metric key: {metric_key}")
    return vals


def _compute_cost_axis_bounds(report: dict) -> tuple[float, float, list[int]]:
    all_costs = [
        v
        for fam in FAMILIES
        for var in VARIANT_ORDER
        for v in _extract_baker_layer_series(report, fam, var, "local_cost")
    ]
    lo = min(0.0, min(all_costs))
    hi = max(40.0, max(all_costs))
    ymin = float(10 * int(np.floor((lo - 2.0) / 10.0)))
    ymax = float(10 * int(np.ceil((hi + 4.0) / 10.0)))
    span = ymax - ymin
    step = 10 if span <= 60 else 20
    yticks = list(range(int(ymin), int(ymax) + 1, step))
    if yticks[-1] < int(ymax):
        ymax = float(yticks[-1] + step)
        yticks.append(int(ymax))
    return ymin, ymax, yticks


def plot_baker_layer_progression(report: dict, out_path: Path) -> Path:
    """Plot 2x4 layer-by-layer Baker progression across L0..L11 and pre_logits."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    w_1x, h_1x = 1880, 965
    img = Image.new("RGB", (w_1x * SCALE, h_1x * SCALE), CANVAS_BG)
    draw = ImageDraw.Draw(img)

    _draw_text(
        draw,
        (w_1x / 2, 24),
        "Baker Silhouette Mechanistic Progression Across Depth",
        _font(26, bold=True),
        anchor="ma",
    )
    _draw_text(
        draw,
        (w_1x / 2, 60),
        "Intact-reference nearest-centroid readout across transformer blocks (L0-L11) and final head (Pre)",
        _font(15),
        fill=TEXT_MUTED,
        anchor="ma",
    )

    legend_items = [
        ("Base", VARIANT_COLORS["base"], VARIANT_MARKERS["base"], False),
        ("UnAligNet", VARIANT_COLORS["unalignet"], VARIANT_MARKERS["unalignet"], False),
        ("AligNet", VARIANT_COLORS["alignet"], VARIANT_MARKERS["alignet"], False),
        ("Head transition (L11 -> Pre)", AXIS_LINE, None, True),
    ]
    lx = 470.0
    ly = 96.0
    for label, color, marker, is_dashed in legend_items:
        if is_dashed:
            _draw_dashed_segment(draw, lx, ly, lx + 28, ly, color, width=2.2, dash=6, gap=4)
        else:
            draw.line(
                [(lx * SCALE, ly * SCALE), ((lx + 28) * SCALE, ly * SCALE)],
                fill=color,
                width=round(2.6 * SCALE),
            )
        if marker is not None:
            _draw_marker(draw, lx + 14, ly, marker, 4.2, color)
        _draw_text(draw, (lx + 36, ly), label, _font(14, bold=(marker is not None)), anchor="lm")
        tw, _ = _text_size(label, _font(14, bold=(marker is not None)))
        lx += 36 + tw / SCALE + 36

    cost_ymin, cost_ymax, cost_yticks = _compute_cost_axis_bounds(report)
    chance_pct = 100.0 / max(1, len(report["categories"]))
    cols = [
        {
            "key": "intact",
            "title": "Intact Acc (%)",
            "ymin": 0.0,
            "ymax": 100.0,
            "yticks": [0, 25, 50, 75, 100],
            "is_cost": False,
        },
        {
            "key": "global_disrupted",
            "title": "Global-Disrupted Acc (%)",
            "ymin": 0.0,
            "ymax": 100.0,
            "yticks": [0, 25, 50, 75, 100],
            "is_cost": False,
        },
        {
            "key": "local_disrupted",
            "title": "Local-Disrupted Acc (%)",
            "ymin": 0.0,
            "ymax": 100.0,
            "yticks": [0, 25, 50, 75, 100],
            "is_cost": False,
        },
        {
            "key": "local_cost",
            "title": "Local Contour Cost (pp)",
            "ymin": cost_ymin,
            "ymax": cost_ymax,
            "yticks": cost_yticks,
            "is_cost": True,
        },
    ]

    left_margin = 108.0
    col_w = 390.0
    col_gap = 50.0
    col_header_y = 148.0
    row_tops = [192.0, 568.0]
    panel_h = 305.0
    x_ticks_idx = {0: "L0", 3: "L3", 6: "L6", 9: "L9", 11: "L11", 12: "Pre"}

    for r_idx, family in enumerate(("dino", "siglip")):
        top = row_tops[r_idx]
        bottom = top + panel_h
        _draw_text(
            draw,
            (left_margin, top - 28),
            FAMILY_TITLES[family],
            _font(17, bold=True),
            anchor="la",
        )

        for c_idx, col in enumerate(cols):
            left = left_margin + c_idx * (col_w + col_gap)
            right = left + col_w
            pad_x = 18.0
            xs = [left + pad_x + i * (col_w - 2 * pad_x) / 12.0 for i in range(13)]
            head_x = 0.5 * (xs[11] + xs[12])

            draw.rectangle(
                [left * SCALE, top * SCALE, right * SCALE, bottom * SCALE],
                fill=PANEL_BG,
                outline=GRID_LINE,
                width=SCALE,
            )
            draw.rectangle(
                [head_x * SCALE, (top + 1) * SCALE, (right - 1) * SCALE, (bottom - 1) * SCALE],
                fill=HEAD_SHADE,
            )

            if r_idx == 0:
                _draw_text(
                    draw,
                    ((left + right) / 2, col_header_y),
                    col["title"],
                    _font(14, bold=True),
                    anchor="md",
                )

            ymin, ymax = col["ymin"], col["ymax"]
            for yt in col["yticks"]:
                yy = _map_y(float(yt), ymin, ymax, top + 12, bottom - 12)
                draw.line([(left * SCALE, yy * SCALE), (right * SCALE, yy * SCALE)], fill=GRID_LINE, width=SCALE)
                if c_idx == 0 or col["is_cost"]:
                    _draw_text(draw, (left - 8, yy), f"{int(yt)}", _font(12), fill=TEXT_MUTED, anchor="rm")

            if col["is_cost"]:
                y0 = _map_y(0.0, ymin, ymax, top + 12, bottom - 12)
                _draw_dashed_segment(draw, left, y0, right, y0, AXIS_LINE, width=1.2, dash=4, gap=5)
            else:
                yc = _map_y(chance_pct, ymin, ymax, top + 12, bottom - 12)
                _draw_dashed_segment(draw, left, yc, right, yc, GRID_LINE, width=1.3, dash=4, gap=4)

            _draw_dashed_segment(draw, head_x, top + 2, head_x, bottom - 2, AXIS_LINE, width=1.4, dash=5, gap=4)

            for var in VARIANT_ORDER:
                vals = _extract_baker_layer_series(report, family, var, col["key"])
                ys = [_map_y(v, ymin, ymax, top + 12, bottom - 12) for v in vals]
                _draw_series(
                    draw,
                    xs,
                    ys,
                    color=VARIANT_COLORS[var],
                    marker=VARIANT_MARKERS[var],
                    dashed=False,
                    width=2.4,
                    radius=3.8,
                )

            draw.line(
                [(left * SCALE, bottom * SCALE), (right * SCALE, bottom * SCALE)],
                fill=AXIS_LINE,
                width=round(1.5 * SCALE),
            )
            draw.line(
                [(left * SCALE, top * SCALE), (left * SCALE, bottom * SCALE)],
                fill=AXIS_LINE,
                width=round(1.5 * SCALE),
            )
            for idx, tlabel in x_ticks_idx.items():
                tx = xs[idx]
                draw.line(
                    [(tx * SCALE, bottom * SCALE), (tx * SCALE, (bottom + 5) * SCALE)],
                    fill=AXIS_LINE,
                    width=SCALE,
                )
                _draw_text(
                    draw,
                    (tx, bottom + 9),
                    tlabel,
                    _font(12, bold=(tlabel == "Pre")),
                    fill=(VARIANT_COLORS["alignet"] if tlabel == "Pre" else TEXT_MUTED),
                    anchor="ma",
                )

    out_img = img.resize((w_1x, h_1x), Image.Resampling.LANCZOS)
    out_img.save(out_path, format="PNG")
    return out_path


def _format_summary_md(report: dict) -> str:
    lines = [
        "# Baker Silhouettes Mechanistic Summary (Studies 1, 3, and 5)",
        "",
        f"- Total images: `{report['n_images']}` (`{report['n_reference']}` reference + `{report['n_test_sources']}` test sources x 3 conditions)",
        f"- Categories ({len(report['categories'])}): `{', '.join(report['categories'])}`",
        "",
        "## Study 1 — Layerwise Progression (`L0..L11` -> `pre_logits` & `triplet_logits`)",
    ]

    s1 = report["study_1"]["families"]
    for family in FAMILIES:
        fam_data = s1[family]
        for pool in fam_data["pools"]:
            lines.extend([
                "",
                f"### `{family}` / `{pool}` (plus `pre_logits` & `triplet_logits`)",
                "",
                "| Layer | Variant | Ref CV | Intact Acc | Global Acc | Local Acc | Global Cost | Local Cost | Global Dist | Local Dist |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for layer_name in (*LAYERS, *REPRESENTATIONS):
                pkey = layer_name if layer_name in REPRESENTATIONS else pool
                for variant in VARIANT_ORDER:
                    nc = fam_data["models"][variant]["layers"][layer_name][pkey]["nearest_centroid"]
                    lines.append(
                        f"| {layer_name} | {variant} | {_fmt(nc['ref_cv']['macro_acc'])} | "
                        f"{_fmt(nc['intact']['macro_acc'])} | {_fmt(nc['global_disrupted']['macro_acc'])} | "
                        f"{_fmt(nc['local_disrupted']['macro_acc'])} | {_fmt(nc['global_cost'], '+.3f')} | "
                        f"{_fmt(nc['local_cost'], '+.3f')} | {_fmt(nc['global_distance'], '.4f')} | "
                        f"{_fmt(nc['local_distance'], '.4f')} |"
                    )

        lines.extend([
            "",
            f"### `{family}` — Nearest-Centroid vs. Linear-Probe Readout Gap (`pre_logits` & `triplet_logits`)",
            "",
            "| Representation | Variant | Readout | Ref CV | Intact Acc | Global Acc | Local Acc | Global Cost | Local Cost |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for rep in REPRESENTATIONS:
            for variant in VARIANT_ORDER:
                entry = fam_data["models"][variant]["layers"][rep][rep]
                for readout in ("nearest_centroid", "linear_probe"):
                    m = entry[readout]
                    lines.append(
                        f"| {rep} | {variant} | {readout} | {_fmt(m['ref_cv']['macro_acc'])} | "
                        f"{_fmt(m['intact']['macro_acc'])} | {_fmt(m['global_disrupted']['macro_acc'])} | "
                        f"{_fmt(m['local_disrupted']['macro_acc'])} | {_fmt(m['global_cost'], '+.3f')} | "
                        f"{_fmt(m['local_cost'], '+.3f')} |"
                    )

    for rep in REPRESENTATIONS:
        s3_rep = report["study_3"][rep]
        lines.extend([
            "",
            f"## Study 3 — Subspace Geometry & Source-Disjoint Decoding (`{rep}`)",
            "",
            "| Family | Variant | PR (Ref / Intact / Global / Local) | Mean Angle (deg) | Min-Max Angle (deg) | Mean cos^2 | 4-Fold Intact | 4-Fold Global | 4-Fold Local |",
            "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ])
        for family in FAMILIES:
            for variant in VARIANT_ORDER:
                d = s3_rep[family][variant]
                pr = d["participation_ratio"]
                ang = d["category_vs_condition_angles"]
                dec = d["source_disjoint_decoding"]
                lines.append(
                    f"| {family} | {variant} | "
                    f"{_fmt(pr['reference']['centered'], '.1f')} / {_fmt(pr['intact']['centered'], '.1f')} / "
                    f"{_fmt(pr['global_disrupted']['centered'], '.1f')} / {_fmt(pr['local_disrupted']['centered'], '.1f')} | "
                    f"{_fmt(ang['mean_principal_angle_deg'], '.2f')} | "
                    f"{_fmt(ang['min_principal_angle_deg'], '.1f')}-{_fmt(ang['max_principal_angle_deg'], '.1f')} | "
                    f"{_fmt(ang['mean_cos2_overlap'])} | "
                    f"{_fmt(dec['intact']['macro_acc'])} | {_fmt(dec['global_disrupted']['macro_acc'])} | "
                    f"{_fmt(dec['local_disrupted']['macro_acc'])} |"
                )

    for rep in REPRESENTATIONS:
        s5_rep = report["study_5"][rep]
        lines.extend([
            "",
            f"## Study 5 — Zero-Training Fixes (`{rep}`)",
            "",
            "### Study 5A — `Base + lambda * (AligNet - UnAligNet)` Score Fusion",
            "",
            "| Family | Readout | lambda | Ref CV | Intact Acc | Global Acc | Local Acc | Global Cost | Local Cost |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for family in FAMILIES:
            for readout in ("nearest_centroid", "linear_probe"):
                for lam in DEFAULT_LAMBDAS:
                    lam_key = f"{lam:g}"
                    m = s5_rep["study_5a"][family][readout][lam_key]
                    lines.append(
                        f"| {family} | {readout} | {lam_key} | {_fmt(m['ref_cv']['macro_acc'])} | "
                        f"{_fmt(m['intact']['macro_acc'])} | {_fmt(m['global_disrupted']['macro_acc'])} | "
                        f"{_fmt(m['local_disrupted']['macro_acc'])} | {_fmt(m['global_cost'], '+.3f')} | "
                        f"{_fmt(m['local_cost'], '+.3f')} |"
                    )

        lines.extend([
            "",
            "### Study 5B — Clean-Fitted ABTT & ZCA Whitening (`nearest_centroid`)",
            "",
            "| Family | Variant | Fit Source | Transform | Ref CV | Intact Acc | Global Acc | Local Acc | Global Cost | Local Cost |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for family in FAMILIES:
            for variant in VARIANT_ORDER:
                for fit_source in FIT_SOURCES:
                    s5b = s5_rep["study_5b"][family][variant][fit_source]
                    for k in BAKER_ABTT_KS:
                        m = s5b["all_but_the_top"][str(k)]
                        lines.append(
                            f"| {family} | {variant} | {fit_source} | abtt k={k} | {_fmt(m['ref_cv']['macro_acc'])} | "
                            f"{_fmt(m['intact']['macro_acc'])} | {_fmt(m['global_disrupted']['macro_acc'])} | "
                            f"{_fmt(m['local_disrupted']['macro_acc'])} | {_fmt(m['global_cost'], '+.3f')} | "
                            f"{_fmt(m['local_cost'], '+.3f')} |"
                        )
                    for eps in BAKER_ZCA_EPS:
                        eps_key = f"{eps:g}"
                        m = s5b["zca"][eps_key]
                        lines.append(
                            f"| {family} | {variant} | {fit_source} | zca eps={eps_key} | {_fmt(m['ref_cv']['macro_acc'])} | "
                            f"{_fmt(m['intact']['macro_acc'])} | {_fmt(m['global_disrupted']['macro_acc'])} | "
                            f"{_fmt(m['local_disrupted']['macro_acc'])} | {_fmt(m['global_cost'], '+.3f')} | "
                            f"{_fmt(m['local_cost'], '+.3f')} |"
                        )

    return "\n".join(lines) + "\n"


def run_baker_mechanistic_analysis(
    manifest_path: Path,
    out_dir: Path,
    clean_manifest_path: Path = Path("outputs/geirhos/data/manifest.json"),
    clean_emb_dir: Path = Path("outputs/geirhos/embeddings"),
    subspace_alpha: float = DEFAULT_SUBSPACE_ALPHA,
    seed: int = 2026,
) -> dict:
    """Run Studies 1, 3, and 5 on extracted Baker caches and write report, summary, and plot."""
    rows = validate_manifest(manifest_path)
    manifest_sha = digest(manifest_path)
    out_dir = Path(out_dir).resolve()
    emb_dir = out_dir / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)

    image_ids = [r["image_id"] for r in rows]
    baker_idx = _index_baker_rows(rows)

    clean_manifest_sha, geirhos_clean_caches = _load_geirhos_clean_embeddings(
        clean_manifest_path=clean_manifest_path,
        clean_emb_dir=clean_emb_dir,
        representations=REPRESENTATIONS,
    )

    emb_hashes: dict[str, str] = {}
    study_1_families: dict[str, dict] = {}
    study_3_out: dict[str, dict] = {rep: {} for rep in REPRESENTATIONS}
    study_5_out: dict[str, dict] = {
        rep: {"study_5a": {}, "study_5b": {}} for rep in REPRESENTATIONS
    }

    for family in FAMILIES:
        pools = FAMILY_POOLS[family]
        expected_keys = _expected_npz_keys(family)
        models_out: dict[str, dict] = {}

        head_embs: dict[str, dict[str, np.ndarray]] = {rep: {} for rep in REPRESENTATIONS}
        head_centroids: dict[str, dict[str, np.ndarray]] = {rep: {} for rep in REPRESENTATIONS}
        head_probes: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
            rep: {} for rep in REPRESENTATIONS
        }
        for rep in REPRESENTATIONS:
            study_3_out[rep][family] = {}
            study_5_out[rep]["study_5b"][family] = {}

        for variant in VARIANTS:
            cname = checkpoint_name(family, variant)
            npz_path = emb_dir / f"{cname}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing Baker embedding cache: {npz_path}")
            emb_hashes[cname] = digest(npz_path)

            layers_out: dict[str, dict] = {}
            with np.load(npz_path, allow_pickle=False) as saved:
                if saved["manifest_sha256"].item() != manifest_sha:
                    raise ValueError(f"Manifest SHA mismatch in {npz_path}")
                if saved["image_ids"].tolist() != image_ids:
                    raise ValueError(f"Image ID order mismatch in {npz_path}")
                for key in expected_keys:
                    if key not in saved:
                        raise KeyError(f"Missing array {key!r} in {npz_path}")

                for layer_name in (*LAYERS, *REPRESENTATIONS):
                    is_head = layer_name in REPRESENTATIONS
                    layer_pools = (layer_name,) if is_head else pools
                    pool_res: dict[str, dict] = {}
                    for pool in layer_pools:
                        arr_key = layer_name if is_head else f"{layer_name}__{pool}"
                        emb = saved[arr_key].astype(np.float64)

                        nc_res = _evaluate_nearest_centroid_on_baker(emb, baker_idx, seed=seed)
                        entry: dict[str, dict] = {"nearest_centroid": nc_res["metrics"]}

                        if is_head:
                            lp_res = _evaluate_linear_probe_on_baker(emb, baker_idx, seed=seed)
                            entry["linear_probe"] = lp_res["metrics"]

                            head_embs[layer_name][variant] = emb
                            head_centroids[layer_name][variant] = nc_res["centroids"]
                            head_probes[layer_name][variant] = lp_res["probe"]

                            study_3_out[layer_name][family][variant] = analyze_baker_subspace_geometry(
                                emb=emb,
                                baker_idx=baker_idx,
                                subspace_alpha=subspace_alpha,
                                seed=seed,
                            )
                            study_5_out[layer_name]["study_5b"][family][variant] = (
                                analyze_baker_abtt_and_zca(
                                    emb=emb,
                                    x_geirhos_clean=geirhos_clean_caches[cname][layer_name],
                                    baker_idx=baker_idx,
                                    abtt_ks=BAKER_ABTT_KS,
                                    zca_eps=BAKER_ZCA_EPS,
                                    seed=seed,
                                )
                            )

                        pool_res[pool] = entry
                    layers_out[layer_name] = pool_res

            models_out[variant] = {"layers": layers_out}

        study_1_families[family] = {"pools": list(pools), "models": models_out}
        for rep in REPRESENTATIONS:
            study_5_out[rep]["study_5a"][family] = analyze_baker_distillation_subtraction(
                embs_by_var=head_embs[rep],
                baker_idx=baker_idx,
                full_centroids=head_centroids[rep],
                full_probes=head_probes[rep],
                lambdas=DEFAULT_LAMBDAS,
                alphas=DEFAULT_ALPHAS,
                seed=seed,
            )

    report = _json_safe(
        {
            "manifest_sha256": manifest_sha,
            "clean_manifest_sha256": clean_manifest_sha,
            "embedding_sha256": emb_hashes,
            "n_images": len(image_ids),
            "n_reference": int(len(baker_idx["ref_indices"])),
            "n_test_sources": int(len(baker_idx["test_sources"])),
            "categories": list(baker_idx["categories"]),
            "conditions": list(CONDITIONS),
            "layers": [*LAYERS, *REPRESENTATIONS],
            "representations": list(REPRESENTATIONS),
            "seed": seed,
            "subspace_alpha": subspace_alpha,
            "study_1": {"families": study_1_families},
            "study_3": study_3_out,
            "study_5": study_5_out,
        }
    )

    report_path = out_dir / "report.json"
    summary_path = out_dir / "summary.md"
    figure_path = out_dir / "figures" / "baker_layer_progression.png"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(_format_summary_md(report), encoding="utf-8")
    plot_baker_layer_progression(report, figure_path)
    print(f"[analyze] Wrote {report_path}, {summary_path}, and {figure_path}", flush=True)
    return report


def cmd_analyze(args: argparse.Namespace) -> None:
    """CLI handler for `analyze` (automatically generates plots too)."""
    run_baker_mechanistic_analysis(
        manifest_path=args.manifest,
        out_dir=args.out,
        clean_manifest_path=args.clean_manifest,
        clean_emb_dir=args.clean_embeddings,
        subspace_alpha=args.subspace_alpha,
        seed=args.seed,
    )


def cmd_plot(args: argparse.Namespace) -> None:
    """CLI handler for `plot` from an existing report.json."""
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    out_dir = Path(args.out).resolve()
    fig_path = plot_baker_layer_progression(report, out_dir / "baker_layer_progression.png")
    print(f"[plot] Wrote {fig_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract per-layer and head embeddings on Baker")
    p_ext.add_argument("--manifest", type=Path, required=True)
    p_ext.add_argument("--out", type=Path, default=Path("outputs/baker_mechanistic"))
    p_ext.add_argument("--family", choices=list(FAMILIES), required=True)
    p_ext.add_argument("--variant", choices=list(VARIANTS), required=True)
    p_ext.add_argument("--models", default="models")
    p_ext.add_argument("--batch-size", type=int, default=16)
    p_ext.add_argument("--overwrite", action="store_true")

    p_ana = sub.add_parser("analyze", help="Run Studies 1, 3, and 5 on CPU and plot progression")
    p_ana.add_argument("--manifest", type=Path, required=True)
    p_ana.add_argument("--out", type=Path, default=Path("outputs/baker_mechanistic"))
    p_ana.add_argument(
        "--clean-manifest",
        type=Path,
        default=Path("outputs/geirhos/data/manifest.json"),
    )
    p_ana.add_argument(
        "--clean-embeddings",
        type=Path,
        default=Path("outputs/geirhos/embeddings"),
    )
    p_ana.add_argument("--subspace-alpha", type=float, default=DEFAULT_SUBSPACE_ALPHA)
    p_ana.add_argument("--seed", type=int, default=2026)

    p_plt = sub.add_parser("plot", help="Render Baker layer progression figure from report.json")
    p_plt.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/baker_mechanistic/report.json"),
    )
    p_plt.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/baker_mechanistic/figures"),
    )

    args = parser.parse_args()
    if args.command == "extract":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        cmd_extract(args)
    elif args.command == "analyze":
        if args.subspace_alpha <= 0.0:
            parser.error("--subspace-alpha must be positive")
        cmd_analyze(args)
    else:
        cmd_plot(args)


if __name__ == "__main__":
    main()
