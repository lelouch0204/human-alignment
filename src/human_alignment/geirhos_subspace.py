"""Subspace decoding, paired object tracking, and zero-training fixes on Geirhos embeddings."""
from __future__ import annotations

import os

# Avoid OpenBLAS/OMP thread thrashing on small linear-probe GEMMs.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import numpy as np

from human_alignment.geirhos import (
    DEFAULT_ALPHAS,
    REPRESENTATIONS,
    _fmt,
    _human_cue_conflict_stats,
    _human_standard_stats,
    _json_safe,
    _load_human_responses,
    _macro_micro_accuracy,
    _select_alpha_cv,
    evaluate_clean_cv_centroid,
    evaluate_clean_cv_linear_probe,
    fit_multinomial_logreg,
    fit_nearest_centroid,
    l2_normalize,
    predict_multinomial_logreg,
    predict_nearest_centroid,
    score_cue_conflict,
    score_standard_dataset,
    stratified_kfold_indices,
    validate_manifest,
)
from human_alignment.geirhos_prepare import CATEGORIES, CORE_DATASETS, sha256_file
from human_alignment.models import FAMILIES, VARIANTS, checkpoint_name

DEFAULT_SUBSPACE_ALPHA = 1.0
DEFAULT_LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
DEFAULT_ABTT_KS = (0, 1, 2, 5, 10, 20)
DEFAULT_ZCA_EPS = (0.01, 0.1, 1.0)


def partition_categories_into_folds(
    n_classes: int,
    n_folds: int = 4,
    seed: int = 2026,
) -> list[np.ndarray]:
    """Deterministically partition class indices into disjoint held-out folds."""
    if n_classes < 2:
        raise ValueError(f"Need at least 2 classes, got {n_classes}")
    k = min(n_folds, n_classes)
    perm = np.random.default_rng(seed).permutation(n_classes)
    return [np.asarray(np.sort(chunk), dtype=np.int64) for chunk in np.array_split(perm, k)]


def cross_validated_cue_conflict_probe(
    x_conf: np.ndarray,
    y_target: np.ndarray,
    y_nuisance: np.ndarray,
    n_classes: int,
    l2_alpha: float = DEFAULT_SUBSPACE_ALPHA,
    n_folds: int = 4,
    seed: int = 2026,
) -> dict:
    """Decode target factor with linear probe while holding out disjoint nuisance categories."""
    folds = partition_categories_into_folds(n_classes=n_classes, n_folds=n_folds, seed=seed)
    oof_preds = np.empty(len(y_target), dtype=np.int64)
    fold_micro_accs: list[float] = []

    for held_out in folds:
        val_mask = np.isin(y_nuisance, held_out)
        train_mask = ~val_mask
        if not np.any(val_mask) or not np.any(train_mask):
            raise ValueError("Empty train or validation split in held-out category CV")
        w, b = fit_multinomial_logreg(
            x_conf[train_mask],
            y_target[train_mask],
            n_classes=n_classes,
            l2_alpha=l2_alpha,
        )
        preds = predict_multinomial_logreg(x_conf[val_mask], w, b)
        oof_preds[val_mask] = preds
        fold_micro_accs.append(float(np.mean(preds == y_target[val_mask])))

    macro_acc, micro_acc = _macro_micro_accuracy(y_target, oof_preds, n_classes)
    wrong_mask = oof_preds != y_target
    nuisance_hits = oof_preds == y_nuisance
    return {
        "macro_acc": macro_acc,
        "micro_acc": micro_acc,
        "fold_micro_accs": fold_micro_accs,
        "fold_micro_std": float(np.std(fold_micro_accs)),
        "nuisance_match_rate": float(np.mean(nuisance_hits)),
        "error_nuisance_frac": (
            float(np.mean(nuisance_hits[wrong_mask])) if np.any(wrong_mask) else 0.0
        ),
    }


def orthonormal_centered_subspace(weights: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormalize the centered column space of a (d, C) weight matrix via SVD."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    w_centered = w - w.mean(axis=1, keepdims=True)
    u, s, _ = np.linalg.svd(w_centered, full_matrices=False)
    if len(s) == 0 or s[0] <= 0.0:
        return np.empty((w.shape[0], 0), dtype=np.float64)
    max_rank = min(w.shape[0], max(w.shape[1] - 1, 1))
    rank = min(max_rank, int(np.sum(s > tol * s[0])))
    return u[:, :rank]


def compute_principal_angles(q_a: np.ndarray, q_b: np.ndarray) -> dict:
    """Compute principal angles (degrees) and cos^2 overlap between orthonormal bases."""
    if q_a.shape[0] != q_b.shape[0]:
        raise ValueError(f"Dimension mismatch: {q_a.shape[0]} vs {q_b.shape[0]}")
    if q_a.shape[1] == 0 or q_b.shape[1] == 0:
        raise ValueError("Cannot compute principal angles for empty subspace")
    svals = np.linalg.svd(q_a.T @ q_b, compute_uv=False)
    svals = np.clip(svals, 0.0, 1.0)
    angles_deg = np.degrees(np.arccos(svals))
    cos2 = svals ** 2
    return {
        "rank_shape": int(q_a.shape[1]),
        "rank_texture": int(q_b.shape[1]),
        "principal_angles_deg": angles_deg.tolist(),
        "mean_principal_angle_deg": float(np.mean(angles_deg)),
        "min_principal_angle_deg": float(np.min(angles_deg)),
        "max_principal_angle_deg": float(np.max(angles_deg)),
        "mean_cos2_overlap": float(np.mean(cos2)),
        "sum_cos2_overlap": float(np.sum(cos2)),
    }


def participation_ratio(x: np.ndarray, normalize_rows: bool = False) -> float:
    """Compute effective rank (participation ratio) (sum s^2)^2 / sum(s^4) of centered rows."""
    arr = l2_normalize(x) if normalize_rows else np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"Expected 2D array with >=2 rows, got shape {arr.shape}")
    xc = arr - arr.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    s2 = s ** 2
    denom = float(np.sum(s2 ** 2))
    if denom <= 1e-24:
        return 0.0
    return float((np.sum(s2) ** 2) / denom)


def analyze_subspace_geometry(
    x_clean: np.ndarray,
    x_conf: np.ndarray,
    y_shape: np.ndarray,
    y_tex: np.ndarray,
    n_classes: int,
    l2_alpha: float = DEFAULT_SUBSPACE_ALPHA,
    n_folds: int = 4,
    seed: int = 2026,
) -> dict:
    """Run Analysis A: held-out cue-conflict decoding, principal angles, and effective rank."""
    shape_cv = cross_validated_cue_conflict_probe(
        x_conf=x_conf,
        y_target=y_shape,
        y_nuisance=y_tex,
        n_classes=n_classes,
        l2_alpha=l2_alpha,
        n_folds=n_folds,
        seed=seed,
    )
    tex_cv = cross_validated_cue_conflict_probe(
        x_conf=x_conf,
        y_target=y_tex,
        y_nuisance=y_shape,
        n_classes=n_classes,
        l2_alpha=l2_alpha,
        n_folds=n_folds,
        seed=seed,
    )
    w_shape, _ = fit_multinomial_logreg(x_conf, y_shape, n_classes=n_classes, l2_alpha=l2_alpha)
    w_tex, _ = fit_multinomial_logreg(x_conf, y_tex, n_classes=n_classes, l2_alpha=l2_alpha)
    q_shape = orthonormal_centered_subspace(w_shape)
    q_tex = orthonormal_centered_subspace(w_tex)
    angles = compute_principal_angles(q_shape, q_tex)

    return {
        "l2_alpha": float(l2_alpha),
        "shape_decoding": shape_cv,
        "texture_decoding": tex_cv,
        "subspace_angles": angles,
        "effective_rank": {
            "clean_centered": participation_ratio(x_clean, normalize_rows=False),
            "conflict_centered": participation_ratio(x_conf, normalize_rows=False),
            "clean_unit_centered": participation_ratio(x_clean, normalize_rows=True),
            "conflict_unit_centered": participation_ratio(x_conf, normalize_rows=True),
        },
    }


def _rate_dict_from_trials(is_shape: np.ndarray, is_tex: np.ndarray) -> dict:
    n = int(len(is_shape))
    if n == 0:
        return {
            "n_trials": 0,
            "shape_rate": float("nan"),
            "texture_rate": float("nan"),
            "other_rate": float("nan"),
            "shape_bias": float("nan"),
        }
    s_rate = float(np.mean(is_shape))
    t_rate = float(np.mean(is_tex))
    o_rate = float(np.mean((~is_shape) & (~is_tex)))
    denom = s_rate + t_rate
    sb = float(s_rate / denom) if denom > 0.0 else float("nan")
    return {
        "n_trials": n,
        "shape_rate": s_rate,
        "texture_rate": t_rate,
        "other_rate": o_rate,
        "shape_bias": sb,
    }


def _conditional_cc_by_mask(
    shared_sids: list[str],
    cond_correct_by_sid: dict[str, bool],
    cc_trial_sids: list[str],
    is_shape: np.ndarray,
    is_tex: np.ndarray,
) -> dict:
    trial_cond = np.asarray([cond_correct_by_sid[sid] for sid in cc_trial_sids], dtype=bool)
    n_obj_corr = sum(1 for sid in shared_sids if cond_correct_by_sid[sid])
    n_obj_wrong = len(shared_sids) - n_obj_corr

    corr_stats = _rate_dict_from_trials(is_shape[trial_cond], is_tex[trial_cond])
    corr_stats["n_objects"] = n_obj_corr
    wrong_stats = _rate_dict_from_trials(is_shape[~trial_cond], is_tex[~trial_cond])
    wrong_stats["n_objects"] = n_obj_wrong

    return {
        "when_correct": corr_stats,
        "when_wrong": wrong_stats,
        "delta_shape_rate": float(corr_stats["shape_rate"] - wrong_stats["shape_rate"]),
        "delta_shape_bias": float(corr_stats["shape_bias"] - wrong_stats["shape_bias"]),
    }


def _bucket_transition_stats(
    bucket_sids: list[str],
    trials_by_sid: dict[str, list[int]],
    un_shape: np.ndarray,
    un_tex: np.ndarray,
    al_shape: np.ndarray,
    al_tex: np.ndarray,
) -> dict:
    trial_idxs = [idx for sid in bucket_sids for idx in trials_by_sid[sid]]
    n_obj = len(bucket_sids)
    if not trial_idxs:
        empty_rates = _rate_dict_from_trials(np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))
        return {
            "n_objects": n_obj,
            "n_trials": 0,
            "unalignet": empty_rates,
            "alignet": empty_rates,
            "delta_shape_rate": float("nan"),
            "delta_texture_rate": float("nan"),
            "delta_other_rate": float("nan"),
            "delta_shape_bias": float("nan"),
            "flip_to_shape_given_un_nonshape": float("nan"),
            "flip_to_texture_given_un_nonshape": float("nan"),
            "net_flip_to_shape_rate": float("nan"),
            "net_flip_to_texture_rate": float("nan"),
            "mean_obj_delta_shape_rate": float("nan"),
            "mean_obj_delta_texture_rate": float("nan"),
            "n_obj_net_shape_gain": 0,
            "n_obj_net_texture_gain": 0,
            "frac_obj_net_shape_gain": float("nan"),
            "frac_obj_net_texture_gain": float("nan"),
        }

    idx_arr = np.asarray(trial_idxs, dtype=np.int64)
    us, ut = un_shape[idx_arr], un_tex[idx_arr]
    als, alt = al_shape[idx_arr], al_tex[idx_arr]
    un_stats = _rate_dict_from_trials(us, ut)
    al_stats = _rate_dict_from_trials(als, alt)

    un_nonshape = ~us
    if np.any(un_nonshape):
        flip_s_nonshape = float(np.mean(als[un_nonshape]))
        flip_t_nonshape = float(np.mean(alt[un_nonshape]))
    else:
        flip_s_nonshape = float("nan")
        flip_t_nonshape = float("nan")

    obj_ds, obj_dt = [], []
    n_obj_s_gain, n_obj_t_gain = 0, 0
    for sid in bucket_sids:
        o_idx = np.asarray(trials_by_sid[sid], dtype=np.int64)
        ds = float(np.mean(al_shape[o_idx]) - np.mean(un_shape[o_idx]))
        dt = float(np.mean(al_tex[o_idx]) - np.mean(un_tex[o_idx]))
        obj_ds.append(ds)
        obj_dt.append(dt)
        if ds > 0.0:
            n_obj_s_gain += 1
        if dt > 0.0:
            n_obj_t_gain += 1

    return {
        "n_objects": n_obj,
        "n_trials": len(idx_arr),
        "unalignet": un_stats,
        "alignet": al_stats,
        "delta_shape_rate": float(al_stats["shape_rate"] - un_stats["shape_rate"]),
        "delta_texture_rate": float(al_stats["texture_rate"] - un_stats["texture_rate"]),
        "delta_other_rate": float(al_stats["other_rate"] - un_stats["other_rate"]),
        "delta_shape_bias": float(al_stats["shape_bias"] - un_stats["shape_bias"]),
        "flip_to_shape_given_un_nonshape": flip_s_nonshape,
        "flip_to_texture_given_un_nonshape": flip_t_nonshape,
        "net_flip_to_shape_rate": float(np.mean((~us) & als)),
        "net_flip_to_texture_rate": float(np.mean((~ut) & alt)),
        "mean_obj_delta_shape_rate": float(np.mean(obj_ds)),
        "mean_obj_delta_texture_rate": float(np.mean(obj_dt)),
        "n_obj_net_shape_gain": n_obj_s_gain,
        "n_obj_net_texture_gain": n_obj_t_gain,
        "frac_obj_net_shape_gain": float(n_obj_s_gain / n_obj),
        "frac_obj_net_texture_gain": float(n_obj_t_gain / n_obj),
    }


def analyze_paired_object_tracking(
    ds_rows: dict[str, list[dict]],
    preds_by_fam_var_readout: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]],
    categories: tuple[str, ...] = CATEGORIES,
) -> dict:
    """Run Analysis B: join silhouette, edge, and incongruent cue-conflict by source_id."""
    cat_to_idx = {c: i for i, c in enumerate(categories)}

    sil_rows = ds_rows["silhouette"]
    edge_rows = ds_rows["edge"]
    cc_rows = ds_rows["cue-conflict"]

    sil_idx_by_sid = {r["source_id"]: i for i, r in enumerate(sil_rows)}
    edge_idx_by_sid = {r["source_id"]: i for i, r in enumerate(edge_rows)}
    conf_local_idx = [i for i, r in enumerate(cc_rows) if not r["is_congruent"]]
    conf_rows = [cc_rows[i] for i in conf_local_idx]
    conf_sids_set = {r["shape_source_id"] for r in conf_rows}

    shared_sids = sorted(set(sil_idx_by_sid) & set(edge_idx_by_sid) & conf_sids_set)
    if not shared_sids:
        raise ValueError("No shared source_ids across silhouette, edge, and cue-conflict")
    shared_set = set(shared_sids)

    kept_conf_pairs = [
        (local_i, r) for local_i, r in zip(conf_local_idx, conf_rows) if r["shape_source_id"] in shared_set
    ]
    kept_conf_indices = np.asarray([p[0] for p in kept_conf_pairs], dtype=np.int64)
    kept_conf_sids = [p[1]["shape_source_id"] for p in kept_conf_pairs]
    conf_sc = np.asarray([cat_to_idx[p[1]["shape_category"]] for p in kept_conf_pairs], dtype=np.int64)
    conf_tc = np.asarray([cat_to_idx[p[1]["texture_category"]] for p in kept_conf_pairs], dtype=np.int64)

    trials_by_sid: dict[str, list[int]] = {sid: [] for sid in shared_sids}
    for trial_pos, sid in enumerate(kept_conf_sids):
        trials_by_sid[sid].append(trial_pos)

    sil_truth = {sid: cat_to_idx[sil_rows[sil_idx_by_sid[sid]]["category"]] for sid in shared_sids}
    edge_truth = {sid: cat_to_idx[edge_rows[edge_idx_by_sid[sid]]["category"]] for sid in shared_sids}

    out: dict[str, dict] = {
        "n_shared_objects": len(shared_sids),
        "n_shared_conflict_trials": len(kept_conf_indices),
        "families": {},
    }

    for family in FAMILIES:
        fam_out: dict[str, dict] = {}
        for readout in ("nearest_centroid", "linear_probe"):
            cond_by_var: dict[str, dict] = {}
            sil_corr_by_var: dict[str, dict[str, bool]] = {}
            edge_corr_by_var: dict[str, dict[str, bool]] = {}
            cc_shape_by_var: dict[str, np.ndarray] = {}
            cc_tex_by_var: dict[str, np.ndarray] = {}

            for variant in VARIANTS:
                p_dict = preds_by_fam_var_readout[family][variant][readout]
                sil_p = p_dict["silhouette"]
                edge_p = p_dict["edge"]
                cc_p = p_dict["cue-conflict"][kept_conf_indices]

                sil_corr = {
                    sid: bool(int(sil_p[sil_idx_by_sid[sid]]) == sil_truth[sid])
                    for sid in shared_sids
                }
                edge_corr = {
                    sid: bool(int(edge_p[edge_idx_by_sid[sid]]) == edge_truth[sid])
                    for sid in shared_sids
                }
                is_s = cc_p == conf_sc
                is_t = cc_p == conf_tc

                sil_corr_by_var[variant] = sil_corr
                edge_corr_by_var[variant] = edge_corr
                cc_shape_by_var[variant] = is_s
                cc_tex_by_var[variant] = is_t

                cond_by_var[variant] = {
                    "given_silhouette": _conditional_cc_by_mask(
                        shared_sids, sil_corr, kept_conf_sids, is_s, is_t
                    ),
                    "given_edge": _conditional_cc_by_mask(
                        shared_sids, edge_corr, kept_conf_sids, is_s, is_t
                    ),
                }

            flips_out: dict[str, dict] = {}
            for probe_ds, corr_map in (("silhouette", sil_corr_by_var), ("edge", edge_corr_by_var)):
                un_c = corr_map["unalignet"]
                al_c = corr_map["alignet"]
                buckets = {
                    "wrong_to_right": [s for s in shared_sids if (not un_c[s]) and al_c[s]],
                    "right_to_wrong": [s for s in shared_sids if un_c[s] and (not al_c[s])],
                    "right_to_right": [s for s in shared_sids if un_c[s] and al_c[s]],
                    "wrong_to_wrong": [s for s in shared_sids if (not un_c[s]) and (not al_c[s])],
                }
                flips_out[probe_ds] = {
                    bname: _bucket_transition_stats(
                        b_sids,
                        trials_by_sid,
                        cc_shape_by_var["unalignet"],
                        cc_tex_by_var["unalignet"],
                        cc_shape_by_var["alignet"],
                        cc_tex_by_var["alignet"],
                    )
                    for bname, b_sids in buckets.items()
                }

            fam_out[readout] = {
                "conditional_cue_conflict": cond_by_var,
                "unalignet_to_alignet_flips": flips_out,
            }
        out["families"][family] = fam_out
    return out


def _per_sample_zscore(scores: np.ndarray) -> np.ndarray:
    centered = scores - scores.mean(axis=1, keepdims=True)
    stds = np.maximum(centered.std(axis=1, keepdims=True), 1e-12)
    return centered / stds


def normalized_centroid_scores(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Compute per-sample z-scored cosine similarities to clean class prototypes."""
    raw = l2_normalize(x) @ centroids.T
    return _per_sample_zscore(raw)


def normalized_linear_probe_scores(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute per-sample centered and z-scored log-probabilities from linear probe logits."""
    logits = l2_normalize(x) @ w + b
    m = logits.max(axis=1, keepdims=True)
    log_probs = logits - (m + np.log(np.sum(np.exp(logits - m), axis=1, keepdims=True)))
    return _per_sample_zscore(log_probs)


def _score_predictions_across_datasets(
    clean_oof_preds: np.ndarray,
    y_clean: np.ndarray,
    ds_preds: dict[str, np.ndarray],
    ds_rows: dict[str, list[dict]],
    human_all: dict[str, dict[str, dict[str, int]]],
    human_baselines: dict[str, dict],
    categories: tuple[str, ...] = CATEGORIES,
) -> dict:
    n_classes = len(categories)
    clean_macro, clean_micro = _macro_micro_accuracy(y_clean, clean_oof_preds, n_classes)
    res: dict[str, dict] = {
        "clean_cv": {"macro_acc": clean_macro, "micro_acc": clean_micro}
    }
    cc_rows = ds_rows["cue-conflict"]
    res["cue-conflict"] = score_cue_conflict(
        preds=ds_preds["cue-conflict"],
        shape_cats=[r["shape_category"] for r in cc_rows],
        tex_cats=[r["texture_category"] for r in cc_rows],
        is_congruent=[bool(r["is_congruent"]) for r in cc_rows],
        human_by_filename=human_all["cue-conflict"],
        filenames=[r["filename"] for r in cc_rows],
        human_stats=human_baselines["cue-conflict"],
        categories=categories,
    )
    for ds in ("silhouette", "edge", "sketch"):
        d_rows = ds_rows[ds]
        res[ds] = score_standard_dataset(
            preds=ds_preds[ds],
            true_cats=[r["category"] for r in d_rows],
            human_by_filename=human_all[ds],
            filenames=[r["filename"] for r in d_rows],
            clean_macro_acc=clean_macro,
            categories=categories,
        )
    return res


def analyze_distillation_tax_subtraction(
    embs_by_var: dict[str, np.ndarray],
    clean_idx: list[int],
    y_clean: np.ndarray,
    ds_indices: dict[str, list[int]],
    ds_rows: dict[str, list[dict]],
    human_all: dict[str, dict[str, dict[str, int]]],
    human_baselines: dict[str, dict],
    full_centroids: dict[str, np.ndarray],
    full_probes: dict[str, tuple[np.ndarray, np.ndarray]],
    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    n_splits: int = 5,
    seed: int = 2026,
    categories: tuple[str, ...] = CATEGORIES,
) -> dict:
    """Run Analysis C1: Base + lambda * (AligNet - UnAligNet) in normalized score space."""
    n_classes = len(categories)
    n_clean = len(y_clean)
    outer_folds = stratified_kfold_indices(y_clean, n_splits=n_splits, seed=seed)
    n_all = np.arange(n_clean)

    # Out-of-fold score matrices on clean (zero leakage) and full-clean score matrices on OOD.
    cent_clean_oof = {v: np.empty((n_clean, n_classes), dtype=np.float64) for v in VARIANTS}
    probe_clean_oof = {v: np.empty((n_clean, n_classes), dtype=np.float64) for v in VARIANTS}

    for fold_id, val_idx in enumerate(outer_folds):
        train_mask = np.ones(n_clean, dtype=bool)
        train_mask[val_idx] = False
        tr_idx = n_all[train_mask]
        for variant in VARIANTS:
            x_c = embs_by_var[variant][clean_idx]
            c_fold = fit_nearest_centroid(x_c[tr_idx], y_clean[tr_idx], n_classes)
            cent_clean_oof[variant][val_idx] = normalized_centroid_scores(x_c[val_idx], c_fold)

            inner_alpha = _select_alpha_cv(
                x_c[tr_idx],
                y_clean[tr_idx],
                n_classes,
                alphas,
                n_splits=min(3, len(outer_folds)),
                seed=seed + fold_id + 1,
            )
            w_f, b_f = fit_multinomial_logreg(
                x_c[tr_idx], y_clean[tr_idx], n_classes, l2_alpha=inner_alpha
            )
            probe_clean_oof[variant][val_idx] = normalized_linear_probe_scores(
                x_c[val_idx], w_f, b_f
            )

    cent_ds_scores = {
        v: {ds: normalized_centroid_scores(embs_by_var[v][ds_indices[ds]], full_centroids[v]) for ds in CORE_DATASETS}
        for v in VARIANTS
    }
    probe_ds_scores = {
        v: {
            ds: normalized_linear_probe_scores(
                embs_by_var[v][ds_indices[ds]], full_probes[v][0], full_probes[v][1]
            )
            for ds in CORE_DATASETS
        }
        for v in VARIANTS
    }

    out: dict[str, dict[str, dict]] = {"nearest_centroid": {}, "linear_probe": {}}
    for readout, clean_oof_map, ds_score_map in (
        ("nearest_centroid", cent_clean_oof, cent_ds_scores),
        ("linear_probe", probe_clean_oof, probe_ds_scores),
    ):
        for lam in lambdas:
            lam_key = f"{lam:g}"
            clean_fused = clean_oof_map["base"] + lam * (
                clean_oof_map["alignet"] - clean_oof_map["unalignet"]
            )
            clean_preds = np.asarray(clean_fused.argmax(axis=1), dtype=np.int64)
            ds_preds = {}
            for ds in CORE_DATASETS:
                fused = ds_score_map["base"][ds] + lam * (
                    ds_score_map["alignet"][ds] - ds_score_map["unalignet"][ds]
                )
                ds_preds[ds] = np.asarray(fused.argmax(axis=1), dtype=np.int64)

            out[readout][lam_key] = _score_predictions_across_datasets(
                clean_oof_preds=clean_preds,
                y_clean=y_clean,
                ds_preds=ds_preds,
                ds_rows=ds_rows,
                human_all=human_all,
                human_baselines=human_baselines,
                categories=categories,
            )
    return out


def fit_abtt(x_train: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean and top-k principal directions on clean training embeddings."""
    x = np.asarray(x_train, dtype=np.float64)
    mu = x.mean(axis=0, keepdims=True)
    if k <= 0:
        return mu, np.empty((x.shape[1], 0), dtype=np.float64)
    xc = x - mu
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    k_eff = min(int(k), vt.shape[0])
    return mu, vt[:k_eff].T


def apply_abtt(x: np.ndarray, mu: np.ndarray, v_top: np.ndarray) -> np.ndarray:
    """Center, remove top-k principal components, and L2-normalize."""
    xc = np.asarray(x, dtype=np.float64) - mu
    if v_top.shape[1] > 0:
        xc = xc - (xc @ v_top) @ v_top.T
    return l2_normalize(xc)


def fit_zca(x_train: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit mean, right singular vectors, and regularized ZCA inverse stds on clean training embeddings."""
    x = np.asarray(x_train, dtype=np.float64)
    mu = x.mean(axis=0, keepdims=True)
    xc = x - mu
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    var = (s ** 2) / max(len(x) - 1, 1)
    inv_sqrt = 1.0 / np.sqrt(var + float(eps))
    return mu, vt, inv_sqrt


def apply_zca(x: np.ndarray, mu: np.ndarray, vt: np.ndarray, inv_sqrt: np.ndarray) -> np.ndarray:
    """Apply regularized ZCA whitening (X - mu) V diag(1/sqrt(var + eps)) V^T and L2-normalize."""
    xc = np.asarray(x, dtype=np.float64) - mu
    whitened = ((xc @ vt.T) * inv_sqrt) @ vt
    return l2_normalize(whitened)


def _evaluate_clean_transform_suite(
    emb: np.ndarray,
    clean_idx: list[int],
    y_clean: np.ndarray,
    ds_indices: dict[str, list[int]],
    ds_rows: dict[str, list[dict]],
    human_all: dict[str, dict[str, dict[str, int]]],
    human_baselines: dict[str, dict],
    fit_apply_fn,
    n_splits: int = 5,
    seed: int = 2026,
    categories: tuple[str, ...] = CATEGORIES,
) -> dict:
    """Evaluate a clean-fitted feature transform + nearest_centroid with leak-free 5-fold CV."""
    n_classes = len(categories)
    x_clean = emb[clean_idx]
    folds = stratified_kfold_indices(y_clean, n_splits=n_splits, seed=seed)
    oof_preds = np.empty(len(y_clean), dtype=np.int64)
    n_all = np.arange(len(y_clean))

    for val_idx in folds:
        train_mask = np.ones(len(y_clean), dtype=bool)
        train_mask[val_idx] = False
        tr_idx = n_all[train_mask]
        x_tr_t, x_val_t = fit_apply_fn(x_clean[tr_idx], [x_clean[val_idx]])
        centroids_f = fit_nearest_centroid(x_tr_t, y_clean[tr_idx], n_classes)
        oof_preds[val_idx] = predict_nearest_centroid(x_val_t[0], centroids_f)

    x_clean_t, ds_transformed = fit_apply_fn(
        x_clean, [emb[ds_indices[ds]] for ds in CORE_DATASETS]
    )
    centroids_full = fit_nearest_centroid(x_clean_t, y_clean, n_classes)
    ds_preds = {
        ds: predict_nearest_centroid(x_ds_t, centroids_full)
        for ds, x_ds_t in zip(CORE_DATASETS, ds_transformed)
    }

    return _score_predictions_across_datasets(
        clean_oof_preds=oof_preds,
        y_clean=y_clean,
        ds_preds=ds_preds,
        ds_rows=ds_rows,
        human_all=human_all,
        human_baselines=human_baselines,
        categories=categories,
    )


def analyze_abtt_and_zca(
    emb: np.ndarray,
    clean_idx: list[int],
    y_clean: np.ndarray,
    ds_indices: dict[str, list[int]],
    ds_rows: dict[str, list[dict]],
    human_all: dict[str, dict[str, dict[str, int]]],
    human_baselines: dict[str, dict],
    abtt_ks: tuple[int, ...] = DEFAULT_ABTT_KS,
    zca_eps: tuple[float, ...] = DEFAULT_ZCA_EPS,
    n_splits: int = 5,
    seed: int = 2026,
    categories: tuple[str, ...] = CATEGORIES,
) -> dict:
    """Run Analysis C2: clean-fitted All-but-the-Top and regularized ZCA whitening."""
    abtt_out: dict[str, dict] = {}
    for k in abtt_ks:
        def _fit_apply_abtt(x_tr: np.ndarray, targets: list[np.ndarray], k_val: int = k):
            mu, v_top = fit_abtt(x_tr, k_val)
            return apply_abtt(x_tr, mu, v_top), [apply_abtt(t, mu, v_top) for t in targets]

        abtt_out[str(k)] = _evaluate_clean_transform_suite(
            emb=emb,
            clean_idx=clean_idx,
            y_clean=y_clean,
            ds_indices=ds_indices,
            ds_rows=ds_rows,
            human_all=human_all,
            human_baselines=human_baselines,
            fit_apply_fn=_fit_apply_abtt,
            n_splits=n_splits,
            seed=seed,
            categories=categories,
        )

    zca_out: dict[str, dict] = {}
    for eps in zca_eps:
        def _fit_apply_zca(x_tr: np.ndarray, targets: list[np.ndarray], eps_val: float = eps):
            mu, vt, inv_sqrt = fit_zca(x_tr, eps_val)
            return apply_zca(x_tr, mu, vt, inv_sqrt), [
                apply_zca(t, mu, vt, inv_sqrt) for t in targets
            ]

        zca_out[f"{eps:g}"] = _evaluate_clean_transform_suite(
            emb=emb,
            clean_idx=clean_idx,
            y_clean=y_clean,
            ds_indices=ds_indices,
            ds_rows=ds_rows,
            human_all=human_all,
            human_baselines=human_baselines,
            fit_apply_fn=_fit_apply_zca,
            n_splits=n_splits,
            seed=seed,
            categories=categories,
        )

    return {"all_but_the_top": abtt_out, "zca": zca_out}


def _format_rep_summary_md(rep: str, rep_res: dict) -> list[str]:
    lines: list[str] = [f"## Representation: `{rep}`", ""]

    # Analysis A
    lines.extend([
        "### Analysis A — Held-Out Cue-Conflict Subspace Decoding & Geometry",
        "",
        "| Family | Variant | Shape Dec (4-fold) | Texture Dec (4-fold) | Mean Angle (°) | Min–Max Angle (°) | cos² Overlap | PR (Clean / Conflict) |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | --- |",
    ])
    for fam in FAMILIES:
        for var in VARIANTS:
            a = rep_res["analysis_a"][fam][var]
            ang = a["subspace_angles"]
            er = a["effective_rank"]
            lines.append(
                f"| {fam} | {var} | {_fmt(a['shape_decoding']['micro_acc'])} | "
                f"{_fmt(a['texture_decoding']['micro_acc'])} | "
                f"{_fmt(ang['mean_principal_angle_deg'], '.2f')} | "
                f"{_fmt(ang['min_principal_angle_deg'], '.1f')}–{_fmt(ang['max_principal_angle_deg'], '.1f')} | "
                f"{_fmt(ang['mean_cos2_overlap'])} | "
                f"{_fmt(er['clean_centered'], '.1f')} / {_fmt(er['conflict_centered'], '.1f')} |"
            )

    # Analysis B
    b = rep_res["analysis_b"]
    lines.extend([
        "",
        f"### Analysis B — Paired Object-Identity Tracking ({b['n_shared_objects']} shared objects, {b['n_shared_conflict_trials']} conflict trials)",
        "",
        "#### Conditional Cue-Conflict Shape Choice Rate Given Silhouette / Edge Correctness",
        "",
        "| Family | Variant | Readout | CC Shape | Sil Right (n_obj) | CC Shape | Sil Wrong (n_obj) | Δ Sil | CC Shape | Edge Right (n_obj) | CC Shape | Edge Wrong (n_obj) | Δ Edge |",
        "| --- | --- | --- | --- | --- | ---: | --- | --- | ---: |",
    ])
    # Fix header pipes cleanly without unescaped pipe inside cell:
    lines[-2] = (
        "| Family | Variant | Readout | CC Shape given Sil✓ (n) | CC Shape given Sil✗ (n) | Δ Sil | "
        "CC Shape given Edge✓ (n) | CC Shape given Edge✗ (n) | Δ Edge |"
    )
    for fam in FAMILIES:
        for readout in ("nearest_centroid", "linear_probe"):
            cond_map = b["families"][fam][readout]["conditional_cue_conflict"]
            for var in VARIANTS:
                gs = cond_map[var]["given_silhouette"]
                ge = cond_map[var]["given_edge"]
                lines.append(
                    f"| {fam} | {var} | {readout} | "
                    f"{_fmt(gs['when_correct']['shape_rate'])} ({gs['when_correct']['n_objects']}) | "
                    f"{_fmt(gs['when_wrong']['shape_rate'])} ({gs['when_wrong']['n_objects']}) | "
                    f"{_fmt(gs['delta_shape_rate'], '+.3f')} | "
                    f"{_fmt(ge['when_correct']['shape_rate'])} ({ge['when_correct']['n_objects']}) | "
                    f"{_fmt(ge['when_wrong']['shape_rate'])} ({ge['when_wrong']['n_objects']}) | "
                    f"{_fmt(ge['delta_shape_rate'], '+.3f')} |"
                )

    lines.extend([
        "",
        "#### Object-Level `UnAligNet -> AligNet` Flips (`wrong -> right` on Silhouette / Edge)",
        "",
        "| Family | Readout | Probe | Flipped W→R (obj / trials) | UnAligNet S / T / O | AligNet S / T / O | ΔS / ΔT | Flip→S / T (given Un≠S) | Obj Net S / T Gain |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- |",
    ])
    for fam in FAMILIES:
        for readout in ("nearest_centroid", "linear_probe"):
            flips = b["families"][fam][readout]["unalignet_to_alignet_flips"]
            for probe_ds in ("silhouette", "edge"):
                wr = flips[probe_ds]["wrong_to_right"]
                un = wr["unalignet"]
                al = wr["alignet"]
                lines.append(
                    f"| {fam} | {readout} | {probe_ds} | {wr['n_objects']} / {wr['n_trials']} | "
                    f"{_fmt(un['shape_rate'], '.2f')}/{_fmt(un['texture_rate'], '.2f')}/{_fmt(un['other_rate'], '.2f')} | "
                    f"{_fmt(al['shape_rate'], '.2f')}/{_fmt(al['texture_rate'], '.2f')}/{_fmt(al['other_rate'], '.2f')} | "
                    f"{_fmt(wr['delta_shape_rate'], '+.3f')} / {_fmt(wr['delta_texture_rate'], '+.3f')} | "
                    f"{_fmt(wr['flip_to_shape_given_un_nonshape'])} / {_fmt(wr['flip_to_texture_given_un_nonshape'])} | "
                    f"{wr['n_obj_net_shape_gain']} / {wr['n_obj_net_texture_gain']} |"
                )

    # Analysis C1
    lines.extend([
        "",
        "### Analysis C1 — Distillation-Tax Subtraction (`Base + λ * (AligNet - UnAligNet)`)",
        "",
        "| Family | Readout | λ | Clean CV | Cue-Conflict SB (S/T/O) | Silhouette | Edge | Sketch |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ])
    for fam in FAMILIES:
        c1 = rep_res["analysis_c"]["distillation_tax_subtraction"][fam]
        for readout in ("nearest_centroid", "linear_probe"):
            for lam in DEFAULT_LAMBDAS:
                lam_key = f"{lam:g}"
                m = c1[readout][lam_key]
                cc = m["cue-conflict"]
                lines.append(
                    f"| {fam} | {readout} | {lam_key} | {_fmt(m['clean_cv']['macro_acc'])} | "
                    f"{_fmt(cc['shape_bias'])} ({_fmt(cc['shape_rate'], '.2f')}/{_fmt(cc['texture_rate'], '.2f')}/{_fmt(cc['other_rate'], '.2f')}) | "
                    f"{_fmt(m['silhouette']['macro_acc'])} | {_fmt(m['edge']['macro_acc'])} | {_fmt(m['sketch']['macro_acc'])} |"
                )

    # Analysis C2
    lines.extend([
        "",
        "### Analysis C2 — Clean-Fitted All-but-the-Top & ZCA Whitening (`nearest_centroid`)",
        "",
        "| Family | Variant | Transform | Clean CV | Cue-Conflict SB (S/T/O) | Silhouette | Edge | Sketch |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for fam in FAMILIES:
        for var in VARIANTS:
            c2 = rep_res["analysis_c"]["abtt_and_zca"][fam][var]
            base_m = rep_res["baselines"][fam][var]["nearest_centroid"]
            cc_b = base_m["cue-conflict"]
            lines.append(
                f"| {fam} | {var} | baseline (raw L2) | {_fmt(base_m['clean_cv']['macro_acc'])} | "
                f"{_fmt(cc_b['shape_bias'])} ({_fmt(cc_b['shape_rate'], '.2f')}/{_fmt(cc_b['texture_rate'], '.2f')}/{_fmt(cc_b['other_rate'], '.2f')}) | "
                f"{_fmt(base_m['silhouette']['macro_acc'])} | {_fmt(base_m['edge']['macro_acc'])} | {_fmt(base_m['sketch']['macro_acc'])} |"
            )
            for k in DEFAULT_ABTT_KS:
                m = c2["all_but_the_top"][str(k)]
                cc = m["cue-conflict"]
                lines.append(
                    f"| {fam} | {var} | abtt k={k} | {_fmt(m['clean_cv']['macro_acc'])} | "
                    f"{_fmt(cc['shape_bias'])} ({_fmt(cc['shape_rate'], '.2f')}/{_fmt(cc['texture_rate'], '.2f')}/{_fmt(cc['other_rate'], '.2f')}) | "
                    f"{_fmt(m['silhouette']['macro_acc'])} | {_fmt(m['edge']['macro_acc'])} | {_fmt(m['sketch']['macro_acc'])} |"
                )
            for eps in DEFAULT_ZCA_EPS:
                eps_key = f"{eps:g}"
                m = c2["zca"][eps_key]
                cc = m["cue-conflict"]
                lines.append(
                    f"| {fam} | {var} | zca eps={eps_key} | {_fmt(m['clean_cv']['macro_acc'])} | "
                    f"{_fmt(cc['shape_bias'])} ({_fmt(cc['shape_rate'], '.2f')}/{_fmt(cc['texture_rate'], '.2f')}/{_fmt(cc['other_rate'], '.2f')}) | "
                    f"{_fmt(m['silhouette']['macro_acc'])} | {_fmt(m['edge']['macro_acc'])} | {_fmt(m['sketch']['macro_acc'])} |"
                )
    lines.append("")
    return lines


def format_summary_md(report: dict) -> str:
    """Format the multi-representation subspace & fix report as Markdown."""
    lines = ["# Geirhos Subspace, Tracking & Zero-Training Fix Summary", ""]
    for rep in report["representation_order"]:
        lines.extend(_format_rep_summary_md(rep, report["representations"][rep]))
    return "\n".join(lines) + "\n"


def run_subspace_analysis(
    manifest_path: Path,
    geirhos_out: Path,
    out_dir: Path,
    representations: list[str] | tuple[str, ...] = ("pre_logits", "triplet_logits"),
    subspace_alpha: float = DEFAULT_SUBSPACE_ALPHA,
    seed: int = 2026,
) -> dict:
    """Execute Analyses A, B, and C across all 6 checkpoints and write report.json + summary.md."""
    manifest, rows = validate_manifest(manifest_path)
    manifest_sha = sha256_file(manifest_path)
    data_dir = Path(manifest_path).resolve().parent
    emb_dir = Path(geirhos_out).resolve() / "embeddings"
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    image_ids = [r["image_id"] for r in rows]
    cat_to_idx = {c: i for i, c in enumerate(CATEGORIES)}
    n_classes = len(CATEGORIES)

    ds_indices: dict[str, list[int]] = {}
    ds_rows: dict[str, list[dict]] = {}
    for idx, row in enumerate(rows):
        ds_indices.setdefault(row["dataset"], []).append(idx)
        ds_rows.setdefault(row["dataset"], []).append(row)

    human_all = _load_human_responses(data_dir, manifest["human_csvs"], CATEGORIES)
    cc_rows = ds_rows["cue-conflict"]
    human_baselines = {
        "cue-conflict": _human_cue_conflict_stats(
            filenames=[r["filename"] for r in cc_rows],
            shape_cats=[r["shape_category"] for r in cc_rows],
            tex_cats=[r["texture_category"] for r in cc_rows],
            is_congruent=[bool(r["is_congruent"]) for r in cc_rows],
            human_by_file=human_all["cue-conflict"],
            categories=CATEGORIES,
        )
    }
    for ds in ("silhouette", "edge", "sketch"):
        d_rows = ds_rows[ds]
        human_baselines[ds] = _human_standard_stats(
            filenames=[r["filename"] for r in d_rows],
            true_cats=[r["category"] for r in d_rows],
            human_by_file=human_all[ds],
            categories=CATEGORIES,
        )

    caches: dict[str, dict[str, np.ndarray]] = {}
    emb_hashes: dict[str, str] = {}
    for family in FAMILIES:
        for variant in VARIANTS:
            cname = checkpoint_name(family, variant)
            npz_path = emb_dir / f"{cname}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing embedding cache: {npz_path}")
            emb_hashes[cname] = sha256_file(npz_path)
            with np.load(npz_path, allow_pickle=False) as saved:
                if saved["manifest_sha256"].item() != manifest_sha:
                    raise ValueError(f"Manifest SHA mismatch in {npz_path}")
                if saved["image_ids"].tolist() != image_ids:
                    raise ValueError(f"Image ID order mismatch in {npz_path}")
                caches[cname] = {rep: saved[rep].astype(np.float64) for rep in representations}

    clean_idx = ds_indices["clean"]
    y_clean = np.asarray([cat_to_idx[r["category"]] for r in ds_rows["clean"]], dtype=np.int64)
    conf_local_idx = [i for i, r in enumerate(cc_rows) if not r["is_congruent"]]
    conf_rows = [cc_rows[i] for i in conf_local_idx]
    y_conf_shape = np.asarray([cat_to_idx[r["shape_category"]] for r in conf_rows], dtype=np.int64)
    y_conf_tex = np.asarray([cat_to_idx[r["texture_category"]] for r in conf_rows], dtype=np.int64)

    reps_out: dict[str, dict] = {}
    for rep in representations:
        baselines_out: dict[str, dict] = {}
        analysis_a_out: dict[str, dict] = {}
        preds_for_b: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
        c1_out: dict[str, dict] = {}
        c2_out: dict[str, dict] = {}

        for family in FAMILIES:
            baselines_out[family] = {}
            analysis_a_out[family] = {}
            preds_for_b[family] = {}
            c2_out[family] = {}

            embs_by_var: dict[str, np.ndarray] = {}
            full_centroids: dict[str, np.ndarray] = {}
            full_probes: dict[str, tuple[np.ndarray, np.ndarray]] = {}

            for variant in VARIANTS:
                cname = checkpoint_name(family, variant)
                emb = caches[cname][rep]
                embs_by_var[variant] = emb
                x_clean = emb[clean_idx]
                x_conf = emb[ds_indices["cue-conflict"]][conf_local_idx]

                # Analysis A
                analysis_a_out[family][variant] = analyze_subspace_geometry(
                    x_clean=x_clean,
                    x_conf=x_conf,
                    y_shape=y_conf_shape,
                    y_tex=y_conf_tex,
                    n_classes=n_classes,
                    l2_alpha=subspace_alpha,
                    n_folds=4,
                    seed=seed,
                )

                # Baselines + predictions for Analysis B and C1
                cent_cv = evaluate_clean_cv_centroid(x_clean, y_clean, n_classes, seed=seed)
                centroids = cent_cv["centroids"]
                full_centroids[variant] = centroids

                probe_cv = evaluate_clean_cv_linear_probe(x_clean, y_clean, n_classes, seed=seed)
                w_probe, b_probe = probe_cv["W"], probe_cv["b"]
                full_probes[variant] = (w_probe, b_probe)

                cent_res = {
                    "clean_cv": {"macro_acc": cent_cv["macro_acc"], "micro_acc": cent_cv["micro_acc"]}
                }
                probe_res = {
                    "clean_cv": {
                        "macro_acc": probe_cv["macro_acc"],
                        "micro_acc": probe_cv["micro_acc"],
                        "best_alpha": probe_cv["best_alpha"],
                    }
                }
                preds_for_b[family][variant] = {"nearest_centroid": {}, "linear_probe": {}}

                for readout_name, pred_fn, res_dict in (
                    ("nearest_centroid", lambda x, c=centroids: predict_nearest_centroid(x, c), cent_res),
                    ("linear_probe", lambda x, w=w_probe, b=b_probe: predict_multinomial_logreg(x, w, b), probe_res),
                ):
                    for ds in CORE_DATASETS:
                        p = pred_fn(emb[ds_indices[ds]])
                        preds_for_b[family][variant][readout_name][ds] = p
                        if ds == "cue-conflict":
                            res_dict[ds] = score_cue_conflict(
                                preds=p,
                                shape_cats=[r["shape_category"] for r in cc_rows],
                                tex_cats=[r["texture_category"] for r in cc_rows],
                                is_congruent=[bool(r["is_congruent"]) for r in cc_rows],
                                human_by_filename=human_all[ds],
                                filenames=[r["filename"] for r in cc_rows],
                                human_stats=human_baselines["cue-conflict"],
                                categories=CATEGORIES,
                            )
                        else:
                            d_rows = ds_rows[ds]
                            res_dict[ds] = score_standard_dataset(
                                preds=p,
                                true_cats=[r["category"] for r in d_rows],
                                human_by_filename=human_all[ds],
                                filenames=[r["filename"] for r in d_rows],
                                clean_macro_acc=res_dict["clean_cv"]["macro_acc"],
                                categories=CATEGORIES,
                            )

                baselines_out[family][variant] = {
                    "nearest_centroid": cent_res,
                    "linear_probe": probe_res,
                }

                # Analysis C2
                c2_out[family][variant] = analyze_abtt_and_zca(
                    emb=emb,
                    clean_idx=clean_idx,
                    y_clean=y_clean,
                    ds_indices=ds_indices,
                    ds_rows=ds_rows,
                    human_all=human_all,
                    human_baselines=human_baselines,
                    abtt_ks=DEFAULT_ABTT_KS,
                    zca_eps=DEFAULT_ZCA_EPS,
                    n_splits=5,
                    seed=seed,
                    categories=CATEGORIES,
                )

            # Analysis C1
            c1_out[family] = analyze_distillation_tax_subtraction(
                embs_by_var=embs_by_var,
                clean_idx=clean_idx,
                y_clean=y_clean,
                ds_indices=ds_indices,
                ds_rows=ds_rows,
                human_all=human_all,
                human_baselines=human_baselines,
                full_centroids=full_centroids,
                full_probes=full_probes,
                lambdas=DEFAULT_LAMBDAS,
                alphas=DEFAULT_ALPHAS,
                n_splits=5,
                seed=seed,
                categories=CATEGORIES,
            )

        analysis_b_out = analyze_paired_object_tracking(
            ds_rows=ds_rows,
            preds_by_fam_var_readout=preds_for_b,
            categories=CATEGORIES,
        )

        reps_out[rep] = {
            "baselines": baselines_out,
            "analysis_a": analysis_a_out,
            "analysis_b": analysis_b_out,
            "analysis_c": {
                "distillation_tax_subtraction": c1_out,
                "abtt_and_zca": c2_out,
            },
        }

    human_report = {
        k: {hk: hv for hk, hv in v.items() if hk != "confusion_matrix"}
        for k, v in human_baselines.items()
    }
    report = _json_safe(
        {
            "manifest_sha256": manifest_sha,
            "embedding_sha256": emb_hashes,
            "seed": seed,
            "subspace_alpha": subspace_alpha,
            "categories": list(CATEGORIES),
            "representation_order": list(representations),
            "human_baselines": human_report,
            "representations": reps_out,
        }
    )

    report_path = out_dir / "report.json"
    summary_path = out_dir / "summary.md"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(format_summary_md(report), encoding="utf-8")
    print(f"[subspace] Wrote {report_path} and {summary_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--geirhos-out", type=Path, default=Path("outputs/geirhos"))
    parser.add_argument("--out", type=Path, default=Path("outputs/geirhos_subspace"))
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=list(REPRESENTATIONS),
        default=list(REPRESENTATIONS),
    )
    parser.add_argument("--subspace-alpha", type=float, default=DEFAULT_SUBSPACE_ALPHA)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.subspace_alpha <= 0.0:
        parser.error("--subspace-alpha must be positive")
    run_subspace_analysis(
        manifest_path=args.manifest,
        geirhos_out=args.geirhos_out,
        out_dir=args.out,
        representations=args.representations,
        subspace_alpha=args.subspace_alpha,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
