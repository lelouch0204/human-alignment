"""Validate, embed, and analyze the core Geirhos model-vs-human suite."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from human_alignment.geirhos_prepare import (
    CATEGORIES,
    CORE_DATASETS,
    extract_stimulus_filename,
    sha256_file,
)
from human_alignment.models import FAMILIES, VARIANTS, checkpoint_name

REPRESENTATIONS = ("pre_logits", "triplet_logits")
DEFAULT_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Safely L2-normalize rows of a 2D array."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """Assign 1-based average ranks with tie handling (pure NumPy)."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Spearman rank correlation over finite pairs."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if len(x) != len(y):
        raise ValueError("Input arrays must have equal length")
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan")
    rx = _rankdata_average(x[mask])
    ry = _rankdata_average(y[mask])
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


def binary_error_consistency(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """Compute Geirhos et al. Cohen's kappa on binary trial-level correctness."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    p_a = float(a.mean())
    p_b = float(b.mean())
    c_obs = float(np.mean(a == b))
    c_exp = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
    if 1.0 - c_exp <= 1e-12:
        return float("nan")
    return float((c_obs - c_exp) / (1.0 - c_exp))


def multiclass_cohens_kappa(pred_a: np.ndarray, pred_b: np.ndarray, n_classes: int) -> float:
    """Compute multiclass Cohen's kappa on discrete category choices."""
    a = np.asarray(pred_a, dtype=np.int64)
    b = np.asarray(pred_b, dtype=np.int64)
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    n = float(len(a))
    p_o = float(np.mean(a == b))
    counts_a = np.bincount(a, minlength=n_classes).astype(np.float64) / n
    counts_b = np.bincount(b, minlength=n_classes).astype(np.float64) / n
    p_e = float(np.dot(counts_a, counts_b))
    if 1.0 - p_e <= 1e-12:
        return float("nan")
    return float((p_o - p_e) / (1.0 - p_e))


def compute_cue_conflict_rsa(
    embeddings: np.ndarray,
    shape_cats: list[str],
    tex_cats: list[str],
    shape_srcs: list[str],
    tex_srcs: list[str],
    human_confusion: np.ndarray | None,
    categories: tuple[str, ...] = CATEGORIES,
) -> dict:
    """Compute readout-free cosine RSA on incongruent cue-conflict embeddings."""
    n = len(shape_cats)
    if n < 2:
        raise ValueError("Need at least 2 conflict embeddings for RSA")
    emb_unit = l2_normalize(embeddings)
    sim = emb_unit @ emb_unit.T

    sc = np.asarray(shape_cats)
    tc = np.asarray(tex_cats)
    ss = np.asarray(shape_srcs)
    ts = np.asarray(tex_srcs)

    tri_i, tri_j = np.triu_indices(n, k=1)
    pair_sims = sim[tri_i, tri_j]

    same_shape = sc[tri_i] == sc[tri_j]
    same_tex = tc[tri_i] == tc[tri_j]
    cross_src = (ss[tri_i] != ss[tri_j]) & (ts[tri_i] != ts[tri_j])

    def _mean(mask: np.ndarray) -> float:
        return float(pair_sims[mask].mean()) if np.any(mask) else float("nan")

    ss_dt_all = _mean(same_shape & ~same_tex)
    ds_st_all = _mean(~same_shape & same_tex)
    ds_dt_all = _mean(~same_shape & ~same_tex)

    ss_dt_cross = _mean(same_shape & ~same_tex & cross_src)
    ds_st_cross = _mean(~same_shape & same_tex & cross_src)
    ds_dt_cross = _mean(~same_shape & ~same_tex & cross_src)

    def _effects(ss_dt: float, ds_st: float, ds_dt: float) -> dict:
        s_eff = ss_dt - ds_dt
        t_eff = ds_st - ds_dt
        denom = s_eff + t_eff
        ratio = s_eff / denom if np.isfinite(denom) and abs(denom) > 1e-12 else float("nan")
        return {
            "same_shape_diff_texture": ss_dt,
            "diff_shape_same_texture": ds_st,
            "diff_shape_diff_texture": ds_dt,
            "shape_effect": float(s_eff),
            "texture_effect": float(t_eff),
            "shape_minus_texture": float(s_eff - t_eff),
            "shape_ratio": float(ratio),
        }

    # 16x16 category similarity matrix grouped by shape category.
    n_classes = len(categories)
    cat_to_idx = {c: idx for idx, c in enumerate(categories)}
    cat_sim = np.full((n_classes, n_classes), np.nan, dtype=np.float64)
    sc_idx = np.asarray([cat_to_idx[c] for c in shape_cats], dtype=np.int64)
    for ci in range(n_classes):
        idx_i = np.flatnonzero(sc_idx == ci)
        if len(idx_i) == 0:
            continue
        for cj in range(ci, n_classes):
            idx_j = np.flatnonzero(sc_idx == cj)
            if len(idx_j) == 0:
                continue
            sub = sim[np.ix_(idx_i, idx_j)]
            if ci == cj:
                if len(idx_i) < 2:
                    continue
                vals = sub[np.triu_indices(len(idx_i), k=1)]
                val = float(vals.mean())
            else:
                val = float(sub.mean())
            cat_sim[ci, cj] = val
            cat_sim[cj, ci] = val

    human_rdm_spearman = float("nan")
    if human_confusion is not None:
        hc = np.asarray(human_confusion, dtype=np.float64)
        hc_sym = 0.5 * (hc + hc.T)
        u_i, u_j = np.triu_indices(n_classes, k=1)
        human_rdm_spearman = spearman_corr(cat_sim[u_i, u_j], hc_sym[u_i, u_j])

    return {
        "all_pairs": _effects(ss_dt_all, ds_st_all, ds_dt_all),
        "cross_source": _effects(ss_dt_cross, ds_st_cross, ds_dt_cross),
        "human_confusion_spearman": human_rdm_spearman,
    }


def fit_nearest_centroid(x_train: np.ndarray, y_train: np.ndarray, n_classes: int) -> np.ndarray:
    """Average raw clean embeddings per class, then cosine-normalize centroids."""
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.int64)
    centroids = []
    for c in range(n_classes):
        mask = y == c
        if not np.any(mask):
            raise ValueError(f"Missing class {c} in centroid fit")
        centroids.append(x[mask].mean(axis=0))
    return l2_normalize(np.stack(centroids, axis=0))


def predict_nearest_centroid(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Predict class indices by maximum cosine similarity to centroids."""
    scores = l2_normalize(x) @ centroids.T
    return np.asarray(scores.argmax(axis=1), dtype=np.int64)


def _multinomial_logreg_loss_and_grad(
    params: np.ndarray,
    x_unit: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    n_classes: int,
    l2_alpha: float,
) -> tuple[float, np.ndarray]:
    """Class-balanced multinomial logistic loss with L2 penalty on weights only."""
    n, d = x_unit.shape
    w = params[: d * n_classes].reshape(d, n_classes)
    b = params[d * n_classes :]

    logits = x_unit @ w + b
    logits_shift = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits_shift)
    sum_exp = exp_logits.sum(axis=1, keepdims=True)
    log_probs = logits_shift - np.log(sum_exp)
    probs = exp_logits / sum_exp

    nll = -float(np.sum(weights * log_probs[np.arange(n), y]))
    reg = 0.5 * float(l2_alpha) * float(np.sum(w * w))

    diff = probs
    diff[np.arange(n), y] -= 1.0
    diff *= weights[:, None]
    grad_w = x_unit.T @ diff + float(l2_alpha) * w
    grad_b = diff.sum(axis=0)
    return nll + reg, np.concatenate([grad_w.ravel(), grad_b])


def fit_multinomial_logreg(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    l2_alpha: float,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized multinomial logistic regression via pure-NumPy two-loop L-BFGS."""
    x_unit = l2_normalize(x_train)
    y = np.asarray(y_train, dtype=np.int64)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("All classes must be present when fitting multinomial logistic regression")
    weights = 1.0 / (n_classes * counts[y])

    d = x_unit.shape[1]
    params = np.zeros(d * n_classes + n_classes, dtype=np.float64)
    loss, grad = _multinomial_logreg_loss_and_grad(params, x_unit, y, weights, n_classes, l2_alpha)

    m = 10
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []
    c1 = 1e-4

    for _ in range(max_iter):
        if float(np.max(np.abs(grad))) <= tol:
            break

        # Two-loop L-BFGS search direction.
        q = grad.copy()
        alphas: list[float] = []
        for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_k = rho_k * float(np.dot(s_k, q))
            alphas.append(a_k)
            q = q - a_k * y_k
        if s_hist:
            sy_last = float(np.dot(s_hist[-1], y_hist[-1]))
            yy_last = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = sy_last / max(yy_last, 1e-18)
        else:
            gamma = 1.0
        r = gamma * q
        for (s_k, y_k, rho_k), a_k in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            b_k = rho_k * float(np.dot(y_k, r))
            r = r + s_k * (a_k - b_k)
        direction = -r

        slope = float(np.dot(grad, direction))
        if slope >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            direction = -grad
            slope = float(np.dot(grad, direction))

        step = 1.0
        accepted = False
        next_params = params
        next_loss = loss
        next_grad = grad
        for _ in range(30):
            cand = params + step * direction
            cand_loss, cand_grad = _multinomial_logreg_loss_and_grad(
                cand, x_unit, y, weights, n_classes, l2_alpha
            )
            if cand_loss <= loss + c1 * step * slope:
                next_params, next_loss, next_grad = cand, cand_loss, cand_grad
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        s_k = next_params - params
        y_k = next_grad - grad
        sy = float(np.dot(s_k, y_k))
        norm_prod = float(np.linalg.norm(s_k) * np.linalg.norm(y_k))
        if sy > 1e-12 * max(norm_prod, 1e-18):
            if len(s_hist) == m:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_k)
            y_hist.append(y_k)
            rho_hist.append(1.0 / sy)

        params, loss, grad = next_params, next_loss, next_grad

    w = params[: d * n_classes].reshape(d, n_classes)
    b = params[d * n_classes :]
    return w, b


def predict_multinomial_logreg(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Predict class indices from fitted multinomial logistic weights."""
    logits = l2_normalize(x) @ w + b
    return np.asarray(logits.argmax(axis=1), dtype=np.int64)


def stratified_kfold_indices(y: np.ndarray, n_splits: int = 5, seed: int = 2026) -> list[np.ndarray]:
    """Create deterministic stratified k-fold validation index arrays."""
    y_arr = np.asarray(y, dtype=np.int64)
    counts = np.bincount(y_arr)
    min_count = int(counts[counts > 0].min())
    k = min(n_splits, min_count)
    if k < 2:
        raise ValueError("Need at least 2 examples per class for stratified cross-validation")
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    for c in np.unique(y_arr):
        idx = np.flatnonzero(y_arr == c)
        rng.shuffle(idx)
        for pos, sample_idx in enumerate(idx):
            folds[pos % k].append(int(sample_idx))
    return [np.asarray(sorted(f), dtype=np.int64) for f in folds]


def _macro_micro_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> tuple[float, float]:
    micro = float(np.mean(y_true == y_pred))
    per_class = []
    for c in range(n_classes):
        mask = y_true == c
        if np.any(mask):
            per_class.append(float(np.mean(y_pred[mask] == c)))
    macro = float(np.mean(per_class)) if per_class else float("nan")
    return macro, micro


def evaluate_clean_cv_centroid(
    x_clean: np.ndarray,
    y_clean: np.ndarray,
    n_classes: int,
    n_splits: int = 5,
    seed: int = 2026,
) -> dict:
    """Evaluate nearest-centroid on clean embeddings via stratified CV."""
    folds = stratified_kfold_indices(y_clean, n_splits=n_splits, seed=seed)
    oof_preds = np.empty(len(y_clean), dtype=np.int64)
    n_all = np.arange(len(y_clean))
    for val_idx in folds:
        train_mask = np.ones(len(y_clean), dtype=bool)
        train_mask[val_idx] = False
        tr_idx = n_all[train_mask]
        centroids = fit_nearest_centroid(x_clean[tr_idx], y_clean[tr_idx], n_classes)
        oof_preds[val_idx] = predict_nearest_centroid(x_clean[val_idx], centroids)
    macro, micro = _macro_micro_accuracy(y_clean, oof_preds, n_classes)
    full_centroids = fit_nearest_centroid(x_clean, y_clean, n_classes)
    return {"macro_acc": macro, "micro_acc": micro, "centroids": full_centroids}


def _select_alpha_cv(
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    alphas: tuple[float, ...],
    n_splits: int,
    seed: int,
) -> float:
    folds = stratified_kfold_indices(y, n_splits=n_splits, seed=seed)
    n_all = np.arange(len(y))
    best_alpha = alphas[0]
    best_macro = -1.0
    for alpha in alphas:
        oof = np.empty(len(y), dtype=np.int64)
        for val_idx in folds:
            train_mask = np.ones(len(y), dtype=bool)
            train_mask[val_idx] = False
            tr_idx = n_all[train_mask]
            w, b = fit_multinomial_logreg(x[tr_idx], y[tr_idx], n_classes, l2_alpha=alpha)
            oof[val_idx] = predict_multinomial_logreg(x[val_idx], w, b)
        macro, _ = _macro_micro_accuracy(y, oof, n_classes)
        if macro > best_macro:
            best_macro = macro
            best_alpha = alpha
    return float(best_alpha)


def evaluate_clean_cv_linear_probe(
    x_clean: np.ndarray,
    y_clean: np.ndarray,
    n_classes: int,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    n_splits: int = 5,
    seed: int = 2026,
) -> dict:
    """Nested CV for held-out clean accuracy, plus full-clean CV alpha selection."""
    outer_folds = stratified_kfold_indices(y_clean, n_splits=n_splits, seed=seed)
    oof_preds = np.empty(len(y_clean), dtype=np.int64)
    n_all = np.arange(len(y_clean))
    for fold_id, val_idx in enumerate(outer_folds):
        train_mask = np.ones(len(y_clean), dtype=bool)
        train_mask[val_idx] = False
        tr_idx = n_all[train_mask]
        inner_alpha = _select_alpha_cv(
            x_clean[tr_idx], y_clean[tr_idx], n_classes, alphas, n_splits=min(3, n_splits), seed=seed + fold_id + 1
        )
        w_f, b_f = fit_multinomial_logreg(x_clean[tr_idx], y_clean[tr_idx], n_classes, l2_alpha=inner_alpha)
        oof_preds[val_idx] = predict_multinomial_logreg(x_clean[val_idx], w_f, b_f)

    macro, micro = _macro_micro_accuracy(y_clean, oof_preds, n_classes)
    best_alpha = _select_alpha_cv(x_clean, y_clean, n_classes, alphas, n_splits=n_splits, seed=seed)
    w_full, b_full = fit_multinomial_logreg(x_clean, y_clean, n_classes, l2_alpha=best_alpha)
    return {
        "macro_acc": macro,
        "micro_acc": micro,
        "best_alpha": best_alpha,
        "W": w_full,
        "b": b_full,
    }


def _load_human_responses(
    data_dir: Path,
    human_csvs: dict[str, list[str]],
    categories: tuple[str, ...] = CATEGORIES,
) -> dict[str, dict[str, dict[str, int]]]:
    """Load `{dataset: {filename: {subj: class_idx}}}` ignoring `'na'` trials."""
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    out: dict[str, dict[str, dict[str, int]]] = {}
    for ds, rel_paths in human_csvs.items():
        ds_map: dict[str, dict[str, int]] = {}
        for rel in rel_paths:
            with (data_dir / rel).open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    resp = row["object_response"].strip()
                    if resp.lower() == "na" or resp not in cat_to_idx:
                        continue
                    fname = extract_stimulus_filename(row["imagename"])
                    ds_map.setdefault(fname, {})[row["subj"]] = cat_to_idx[resp]
        out[ds] = ds_map
    return out


def _human_cue_conflict_stats(
    filenames: list[str],
    shape_cats: list[str],
    tex_cats: list[str],
    is_congruent: list[bool],
    human_by_file: dict[str, dict[str, int]],
    categories: tuple[str, ...] = CATEGORIES,
) -> dict:
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    subjects = sorted({s for m in human_by_file.values() for s in m})
    n_classes = len(categories)
    confusion = np.zeros((n_classes, n_classes), dtype=np.float64)

    subj_shape: dict[str, list[float]] = {s: [] for s in subjects}
    subj_tex: dict[str, list[float]] = {s: [] for s in subjects}
    subj_other: dict[str, list[float]] = {s: [] for s in subjects}
    subj_cong: dict[str, list[float]] = {s: [] for s in subjects}

    cat_shape_counts = {c: 0 for c in categories}
    cat_tex_counts = {c: 0 for c in categories}

    for fname, sc, tc, cong in zip(filenames, shape_cats, tex_cats, is_congruent):
        s_idx = cat_to_idx[sc]
        t_idx = cat_to_idx[tc]
        trial_resps = human_by_file.get(fname, {})
        for subj, resp in trial_resps.items():
            if cong:
                subj_cong[subj].append(float(resp == s_idx))
            else:
                confusion[s_idx, resp] += 1.0
                is_s = float(resp == s_idx)
                is_t = float(resp == t_idx)
                subj_shape[subj].append(is_s)
                subj_tex[subj].append(is_t)
                subj_other[subj].append(float(resp != s_idx and resp != t_idx))
                if resp == s_idx:
                    cat_shape_counts[sc] += 1
                elif resp == t_idx:
                    cat_tex_counts[sc] += 1

    def _mean_subj(d: dict[str, list[float]]) -> float:
        vals = [float(np.mean(v)) for v in d.values() if v]
        return float(np.mean(vals)) if vals else float("nan")

    s_rate = _mean_subj(subj_shape)
    t_rate = _mean_subj(subj_tex)
    o_rate = _mean_subj(subj_other)
    sb_list = []
    for s in subjects:
        sr = float(np.mean(subj_shape[s])) if subj_shape[s] else 0.0
        tr = float(np.mean(subj_tex[s])) if subj_tex[s] else 0.0
        if sr + tr > 0:
            sb_list.append(sr / (sr + tr))
    per_cat_sb = {}
    for c in categories:
        denom = cat_shape_counts[c] + cat_tex_counts[c]
        per_cat_sb[c] = float(cat_shape_counts[c] / denom) if denom > 0 else float("nan")

    # Human-vs-human ceiling kappa across subject pairs on shared conflict trials.
    conflict_files = [(f, cat_to_idx[sc]) for f, sc, c in zip(filenames, shape_cats, is_congruent) if not c]
    bin_kappas, multi_kappas = [], []
    for i in range(len(subjects)):
        for j in range(i + 1, len(subjects)):
            sa, sb = subjects[i], subjects[j]
            ca, cb, pa, pb = [], [], [], []
            for fname, s_idx in conflict_files:
                m = human_by_file.get(fname, {})
                if sa in m and sb in m:
                    pa.append(m[sa])
                    pb.append(m[sb])
                    ca.append(m[sa] == s_idx)
                    cb.append(m[sb] == s_idx)
            if ca:
                bk = binary_error_consistency(np.asarray(ca), np.asarray(cb))
                mk = multiclass_cohens_kappa(np.asarray(pa), np.asarray(pb), n_classes)
                if np.isfinite(bk):
                    bin_kappas.append(bk)
                if np.isfinite(mk):
                    multi_kappas.append(mk)

    row_sums = confusion.sum(axis=1, keepdims=True)
    confusion_norm = np.divide(confusion, row_sums, out=np.zeros_like(confusion), where=row_sums > 0)

    return {
        "n_subjects": len(subjects),
        "shape_rate": s_rate,
        "texture_rate": t_rate,
        "other_rate": o_rate,
        "shape_bias": float(np.mean(sb_list)) if sb_list else float("nan"),
        "congruent_acc": _mean_subj(subj_cong),
        "per_category_shape_bias": per_cat_sb,
        "human_vs_human_binary_kappa": float(np.mean(bin_kappas)) if bin_kappas else float("nan"),
        "human_vs_human_multiclass_kappa": float(np.mean(multi_kappas)) if multi_kappas else float("nan"),
        "confusion_matrix": confusion_norm,
    }


def _human_standard_stats(
    filenames: list[str],
    true_cats: list[str],
    human_by_file: dict[str, dict[str, int]],
    categories: tuple[str, ...] = CATEGORIES,
) -> dict:
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    n_classes = len(categories)
    subjects = sorted({s for m in human_by_file.values() for s in m})
    subj_accs = []
    for s in subjects:
        vals = [
            float(human_by_file[f][s] == cat_to_idx[c])
            for f, c in zip(filenames, true_cats)
            if f in human_by_file and s in human_by_file[f]
        ]
        if vals:
            subj_accs.append(float(np.mean(vals)))

    bin_kappas, multi_kappas = [], []
    for i in range(len(subjects)):
        for j in range(i + 1, len(subjects)):
            sa, sb = subjects[i], subjects[j]
            ca, cb, pa, pb = [], [], [], []
            for f, c in zip(filenames, true_cats):
                m = human_by_file.get(f, {})
                if sa in m and sb in m:
                    t_idx = cat_to_idx[c]
                    pa.append(m[sa])
                    pb.append(m[sb])
                    ca.append(m[sa] == t_idx)
                    cb.append(m[sb] == t_idx)
            if ca:
                bk = binary_error_consistency(np.asarray(ca), np.asarray(cb))
                mk = multiclass_cohens_kappa(np.asarray(pa), np.asarray(pb), n_classes)
                if np.isfinite(bk):
                    bin_kappas.append(bk)
                if np.isfinite(mk):
                    multi_kappas.append(mk)

    return {
        "n_subjects": len(subjects),
        "accuracy": float(np.mean(subj_accs)) if subj_accs else float("nan"),
        "human_vs_human_binary_kappa": float(np.mean(bin_kappas)) if bin_kappas else float("nan"),
        "human_vs_human_multiclass_kappa": float(np.mean(multi_kappas)) if multi_kappas else float("nan"),
    }


def _human_kappa_for_model(
    preds: np.ndarray,
    truth: np.ndarray,
    filenames: list[str],
    human_by_file: dict[str, dict[str, int]],
    n_classes: int,
) -> tuple[float, float]:
    """Mean binary error consistency and 16-way choice kappa across human observers."""
    subjects = sorted({s for m in human_by_file.values() for s in m})
    bin_ks, multi_ks = [], []
    for s in subjects:
        m_corr, h_corr, m_pred, h_pred = [], [], [], []
        for idx, fname in enumerate(filenames):
            subj_resps = human_by_file.get(fname, {})
            if s in subj_resps:
                hp = subj_resps[s]
                mp = int(preds[idx])
                gt = int(truth[idx])
                m_pred.append(mp)
                h_pred.append(hp)
                m_corr.append(mp == gt)
                h_corr.append(hp == gt)
        if m_corr:
            bk = binary_error_consistency(np.asarray(m_corr), np.asarray(h_corr))
            mk = multiclass_cohens_kappa(np.asarray(m_pred), np.asarray(h_pred), n_classes)
            if np.isfinite(bk):
                bin_ks.append(bk)
            if np.isfinite(mk):
                multi_ks.append(mk)
    mean_b = float(np.mean(bin_ks)) if bin_ks else float("nan")
    mean_m = float(np.mean(multi_ks)) if multi_ks else float("nan")
    return mean_b, mean_m


def score_cue_conflict(
    preds: np.ndarray,
    shape_cats: list[str],
    tex_cats: list[str],
    is_congruent: list[bool],
    human_by_filename: dict[str, dict[str, int]],
    filenames: list[str],
    human_stats: dict | None = None,
    categories: tuple[str, ...] = CATEGORIES,
) -> dict:
    """Score 16-way predictions on cue-conflict (3-way breakdown, shape bias, human agreement)."""
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    n_classes = len(categories)
    preds_arr = np.asarray(preds, dtype=np.int64)
    sc_idx = np.asarray([cat_to_idx[c] for c in shape_cats], dtype=np.int64)
    tc_idx = np.asarray([cat_to_idx[c] for c in tex_cats], dtype=np.int64)
    cong_mask = np.asarray(is_congruent, dtype=bool)
    conf_mask = ~cong_mask

    conf_preds = preds_arr[conf_mask]
    conf_sc = sc_idx[conf_mask]
    conf_tc = tc_idx[conf_mask]
    conf_files = [f for f, is_c in zip(filenames, is_congruent) if not is_c]

    is_shape = conf_preds == conf_sc
    is_tex = conf_preds == conf_tc
    is_other = (~is_shape) & (~is_tex)

    shape_rate = float(is_shape.mean()) if len(conf_preds) else float("nan")
    tex_rate = float(is_tex.mean()) if len(conf_preds) else float("nan")
    other_rate = float(is_other.mean()) if len(conf_preds) else float("nan")
    sb_denom = shape_rate + tex_rate
    shape_bias = float(shape_rate / sb_denom) if np.isfinite(sb_denom) and sb_denom > 0 else float("nan")

    cong_acc = float(np.mean(preds_arr[cong_mask] == sc_idx[cong_mask])) if np.any(cong_mask) else float("nan")

    per_cat_sb: dict[str, float] = {}
    for idx, cat in enumerate(categories):
        c_mask = conf_sc == idx
        if not np.any(c_mask):
            per_cat_sb[cat] = float("nan")
            continue
        s_cnt = int(np.sum(is_shape[c_mask]))
        t_cnt = int(np.sum(is_tex[c_mask]))
        per_cat_sb[cat] = float(s_cnt / (s_cnt + t_cnt)) if (s_cnt + t_cnt) > 0 else float("nan")

    model_conf = np.zeros((n_classes, n_classes), dtype=np.float64)
    for gt, pr in zip(conf_sc, conf_preds):
        model_conf[int(gt), int(pr)] += 1.0
    row_sums = model_conf.sum(axis=1, keepdims=True)
    model_conf = np.divide(model_conf, row_sums, out=np.zeros_like(model_conf), where=row_sums > 0)

    bin_k, multi_k = _human_kappa_for_model(conf_preds, conf_sc, conf_files, human_by_filename, n_classes)

    cat_sb_spearman = float("nan")
    conf_spearman = float("nan")
    if human_stats is not None:
        h_sb = human_stats.get("per_category_shape_bias", {})
        cat_sb_spearman = spearman_corr(
            np.asarray([per_cat_sb[c] for c in categories], dtype=np.float64),
            np.asarray([h_sb.get(c, float("nan")) for c in categories], dtype=np.float64),
        )
        h_conf = human_stats.get("confusion_matrix")
        if h_conf is not None:
            off_diag = ~np.eye(n_classes, dtype=bool)
            conf_spearman = spearman_corr(model_conf[off_diag], np.asarray(h_conf)[off_diag])

    return {
        "shape_rate": shape_rate,
        "texture_rate": tex_rate,
        "other_rate": other_rate,
        "shape_bias": shape_bias,
        "congruent_acc": cong_acc,
        "per_category_shape_bias": per_cat_sb,
        "human_per_category_shape_bias_spearman": cat_sb_spearman,
        "human_binary_kappa": bin_k,
        "human_multiclass_kappa": multi_k,
        "human_confusion_spearman": conf_spearman,
    }


def score_standard_dataset(
    preds: np.ndarray,
    true_cats: list[str],
    human_by_filename: dict[str, dict[str, int]],
    filenames: list[str],
    clean_macro_acc: float,
    categories: tuple[str, ...] = CATEGORIES,
) -> dict:
    """Score 16-way accuracy, drop vs clean, and human agreement on standard OOD sets."""
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    n_classes = len(categories)
    preds_arr = np.asarray(preds, dtype=np.int64)
    truth_arr = np.asarray([cat_to_idx[c] for c in true_cats], dtype=np.int64)
    macro, micro = _macro_micro_accuracy(truth_arr, preds_arr, n_classes)
    bin_k, multi_k = _human_kappa_for_model(preds_arr, truth_arr, filenames, human_by_filename, n_classes)
    return {
        "macro_acc": macro,
        "micro_acc": micro,
        "drop_vs_clean": float(clean_macro_acc - macro),
        "human_binary_kappa": bin_k,
        "human_multiclass_kappa": multi_k,
    }


def paired_source_bootstrap(
    metric_fn,
    cluster_ids: list[str],
    strata: list[str],
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    """Resample clusters with replacement within each stratum for paired bootstrap CIs."""
    n = len(cluster_ids)
    if n == 0 or len(strata) != n:
        raise ValueError("cluster_ids and strata must have matching nonempty length")

    # Group sample indices by (stratum, cluster_id).
    stratum_clusters: dict[str, list[np.ndarray]] = {}
    tmp: dict[tuple[str, str], list[int]] = {}
    for idx, (cid, st) in enumerate(zip(cluster_ids, strata)):
        tmp.setdefault((st, cid), []).append(idx)
    for (st, _), idxs in sorted(tmp.items()):
        stratum_clusters.setdefault(st, []).append(np.asarray(idxs, dtype=np.int64))

    ordered_strata = [stratum_clusters[st] for st in sorted(stratum_clusters)]
    point = float(metric_fn(np.arange(n, dtype=np.int64)))

    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked: list[np.ndarray] = []
        for clusters in ordered_strata:
            chosen = rng.integers(0, len(clusters), size=len(clusters))
            for c_idx in chosen:
                picked.append(clusters[int(c_idx)])
        boot_idx = np.concatenate(picked)
        draws[b] = float(metric_fn(boot_idx))

    finite = draws[np.isfinite(draws)]
    if len(finite) == 0:
        return {"diff": point, "ci_low": float("nan"), "ci_high": float("nan")}
    lo, hi = np.quantile(finite, [0.025, 0.975])
    return {"diff": point, "ci_low": float(lo), "ci_high": float(hi)}


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def validate_manifest(manifest_path: Path) -> tuple[dict, list[dict]]:
    """Validate Geirhos manifest schema, file hashes, clean disjointness, and CSV paths."""
    manifest_path = Path(manifest_path).resolve()
    data_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Expected schema_version 1, got {manifest.get('schema_version')}")

    rows = manifest.get("images", [])
    if not rows:
        raise ValueError("Manifest contains no images")

    seen_ids: set[str] = set()
    clean_hashes: set[str] = set()
    test_hashes: set[str] = set()
    cats_by_ds: dict[str, set[str]] = {}
    cat_set = set(CATEGORIES)

    for row in rows:
        img_id = row["image_id"]
        if img_id in seen_ids:
            raise ValueError(f"Duplicate image_id: {img_id}")
        seen_ids.add(img_id)

        ds = row["dataset"]
        cat = row["category"]
        if cat not in cat_set:
            raise ValueError(f"Invalid category {cat!r} in {img_id}")
        cats_by_ds.setdefault(ds, set()).add(cat)

        img_path = (data_dir / row["rel_path"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing image file: {img_path}")
        actual_hash = sha256_file(img_path)
        if actual_hash != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {img_path}")
        if ds == "clean":
            clean_hashes.add(actual_hash)
        else:
            test_hashes.add(actual_hash)
        row["_abs_path"] = str(img_path)

    overlap = clean_hashes & test_hashes
    if overlap:
        raise ValueError(f"Found {len(overlap)} overlapping SHA-256 hashes between clean and test sets")

    for ds in ("clean", *CORE_DATASETS):
        present = cats_by_ds.get(ds, set())
        if present != cat_set:
            missing = sorted(cat_set - present)
            raise ValueError(f"Dataset {ds!r} missing categories: {missing}")

    human_csvs = manifest.get("human_csvs", {})
    for ds in CORE_DATASETS:
        rels = human_csvs.get(ds, [])
        if not rels:
            raise ValueError(f"Missing human CSV list for {ds}")
        for rel in rels:
            csv_path = (data_dir / rel).resolve()
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing human CSV: {csv_path}")

    return manifest, rows


def cmd_validate(args: argparse.Namespace) -> None:
    manifest, rows = validate_manifest(args.manifest)
    counts = manifest.get("summary", {}).get("dataset_counts", {})
    print(f"Validated {len(rows)} images in {args.manifest} (counts={counts}).")


def cmd_embed(args: argparse.Namespace) -> None:
    from human_alignment.models import VisionModel, load_images

    _, rows = validate_manifest(args.manifest)
    manifest_sha = sha256_file(args.manifest)
    image_ids = [r["image_id"] for r in rows]

    out_dir = Path(args.out).resolve()
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    name = checkpoint_name(args.family, args.variant)
    npz_path = emb_dir / f"{name}.npz"
    meta_path = emb_dir / f"{name}.meta.json"

    if npz_path.is_file() and not args.overwrite:
        with np.load(npz_path, allow_pickle=False) as cached:
            if (
                cached["manifest_sha256"].item() == manifest_sha
                and cached["image_ids"].tolist() == image_ids
            ):
                print(f"[embed] Reusing validated cache: {npz_path}", flush=True)
                return

    model = VisionModel(args.family, args.variant, cache_dir=args.models, download=args.download)
    spec_shape = model.input_spec.shape.as_list()
    height = int(spec_shape[1]) if spec_shape[1] else 224
    width = int(spec_shape[2]) if spec_shape[2] else 224

    paths = [r["_abs_path"] for r in rows]
    pre_chunks, tri_chunks = [], []
    batch_size = int(args.batch_size)
    for start in range(0, len(paths), batch_size):
        batch = load_images(paths[start : start + batch_size], size=(width, height))
        outputs = model.predict(batch)
        pre = np.asarray(outputs["pre_logits"], dtype=np.float32)
        tri = np.asarray(outputs["triplet_logits"], dtype=np.float32)
        if not np.isfinite(pre).all() or not np.isfinite(tri).all():
            raise ValueError(f"Non-finite embeddings produced for {name} at batch {start}")
        pre_chunks.append(pre)
        tri_chunks.append(tri)

    pre_all = np.concatenate(pre_chunks, axis=0)
    tri_all = np.concatenate(tri_chunks, axis=0)

    np.savez(
        npz_path,
        manifest_sha256=np.asarray(manifest_sha),
        image_ids=np.asarray(image_ids),
        pre_logits=pre_all,
        triplet_logits=tri_all,
    )
    meta = {
        "checkpoint_name": name,
        "family": args.family,
        "variant": args.variant,
        "manifest_sha256": manifest_sha,
        "n_images": len(image_ids),
        "input_size": [height, width],
        "pre_logits_shape": list(pre_all.shape),
        "triplet_logits_shape": list(tri_all.shape),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[embed] Saved {npz_path} ({pre_all.shape}, {tri_all.shape})", flush=True)


def _compute_contrasts(
    per_variant_metrics: dict[str, dict],
    preds_by_variant: dict[str, dict[str, np.ndarray]],
    ds_rows: dict[str, list[dict]],
    categories: tuple[str, ...],
    n_boot: int,
    seed: int,
) -> dict:
    """Compute paired AligNet - UnAligNet and UnAligNet - Base contrasts with CIs."""
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    contrasts: dict[str, dict] = {}
    pairs = (("alignet_minus_unalignet", "alignet", "unalignet"), ("unalignet_minus_base", "unalignet", "base"))

    # Cue-conflict conflict trials clustered by shape_source_id within shape_category.
    cc_rows = ds_rows["cue-conflict"]
    conf_indices = [i for i, r in enumerate(cc_rows) if not r["is_congruent"]]
    conf_sc = np.asarray([cat_to_idx[cc_rows[i]["shape_category"]] for i in conf_indices], dtype=np.int64)
    conf_tc = np.asarray([cat_to_idx[cc_rows[i]["texture_category"]] for i in conf_indices], dtype=np.int64)
    conf_clusters = [cc_rows[i]["shape_source_id"] for i in conf_indices]
    conf_strata = [cc_rows[i]["shape_category"] for i in conf_indices]

    for cname, va, vb in pairs:
        cc_pair: dict[str, dict] = {}
        pa = preds_by_variant[va]["cue-conflict"][conf_indices]
        pb = preds_by_variant[vb]["cue-conflict"][conf_indices]

        def _sb_from_preds(pr: np.ndarray, idx: np.ndarray) -> float:
            s_hits = float(np.sum(pr[idx] == conf_sc[idx]))
            t_hits = float(np.sum(pr[idx] == conf_tc[idx]))
            return s_hits / (s_hits + t_hits) if (s_hits + t_hits) > 0 else float("nan")

        cc_pair["shape_rate"] = paired_source_bootstrap(
            lambda idx: float(np.mean(pa[idx] == conf_sc[idx]) - np.mean(pb[idx] == conf_sc[idx])),
            conf_clusters,
            conf_strata,
            n_boot=n_boot,
            seed=seed,
        )
        cc_pair["texture_rate"] = paired_source_bootstrap(
            lambda idx: float(np.mean(pa[idx] == conf_tc[idx]) - np.mean(pb[idx] == conf_tc[idx])),
            conf_clusters,
            conf_strata,
            n_boot=n_boot,
            seed=seed,
        )
        cc_pair["other_rate"] = paired_source_bootstrap(
            lambda idx: float(
                np.mean((pa[idx] != conf_sc[idx]) & (pa[idx] != conf_tc[idx]))
                - np.mean((pb[idx] != conf_sc[idx]) & (pb[idx] != conf_tc[idx]))
            ),
            conf_clusters,
            conf_strata,
            n_boot=n_boot,
            seed=seed,
        )
        cc_pair["shape_bias"] = paired_source_bootstrap(
            lambda idx: _sb_from_preds(pa, idx) - _sb_from_preds(pb, idx),
            conf_clusters,
            conf_strata,
            n_boot=n_boot,
            seed=seed,
        )
        c_dict: dict[str, dict] = {"cue-conflict": cc_pair}

        for ds in ("silhouette", "edge", "sketch"):
            d_rows = ds_rows[ds]
            truth = np.asarray([cat_to_idx[r["category"]] for r in d_rows], dtype=np.int64)
            clusters = [r["source_id"] for r in d_rows]
            strata = [r["category"] for r in d_rows]
            da = preds_by_variant[va][ds]
            db = preds_by_variant[vb][ds]

            def _macro_diff(idx: np.ndarray) -> float:
                m_a, _ = _macro_micro_accuracy(truth[idx], da[idx], len(categories))
                m_b, _ = _macro_micro_accuracy(truth[idx], db[idx], len(categories))
                return m_a - m_b

            c_dict[ds] = {
                "macro_acc": paired_source_bootstrap(
                    _macro_diff, clusters, strata, n_boot=n_boot, seed=seed
                )
            }
        contrasts[cname] = c_dict
    return contrasts


def _fmt(val: float | None, spec: str = ".3f") -> str:
    if val is None:
        return "nan"
    return format(val, spec)


def _format_summary_md(report: dict) -> str:
    rep = report["representation"]
    lines = [
        f"# Geirhos Core Benchmark Summary (`{rep}`)",
        "",
        "## Human Baselines",
        "",
        "| Dataset | Accuracy / Shape Bias | Human-Human Binary κ | Human-Human 16-Way κ |",
        "| --- | ---: | ---: | ---: |",
    ]
    h = report["human_baselines"]
    h_cc = h["cue-conflict"]
    lines.append(
        f"| cue-conflict | SB={_fmt(h_cc['shape_bias'])} (S={_fmt(h_cc['shape_rate'])}, "
        f"T={_fmt(h_cc['texture_rate'])}, O={_fmt(h_cc['other_rate'])}) | "
        f"{_fmt(h_cc['human_vs_human_binary_kappa'])} | {_fmt(h_cc['human_vs_human_multiclass_kappa'])} |"
    )
    for ds in ("silhouette", "edge", "sketch"):
        hs = h[ds]
        lines.append(
            f"| {ds} | acc={_fmt(hs['accuracy'])} | {_fmt(hs['human_vs_human_binary_kappa'])} | "
            f"{_fmt(hs['human_vs_human_multiclass_kappa'])} |"
        )

    lines.extend([
        "",
        "## Readout-Free Cue-Conflict RSA (`cross_source`)",
        "",
        "| Family | Variant | Shape Effect | Texture Effect | Shape − Texture | Human Confusion ρ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for fam in FAMILIES:
        for var in VARIANTS:
            rsa = report["families"][fam]["models"][var]["rsa"]
            cs = rsa["cross_source"]
            lines.append(
                f"| {fam} | {var} | {_fmt(cs['shape_effect'], '.4f')} | {_fmt(cs['texture_effect'], '.4f')} | "
                f"{_fmt(cs['shape_minus_texture'], '.4f')} | {_fmt(rsa['human_confusion_spearman'])} |"
            )

    for readout in ("nearest_centroid", "linear_probe"):
        lines.extend([
            "",
            f"## Behavioral Readout: `{readout}`",
            "",
            "| Family | Variant | Clean CV | Cue-Conflict SB (S / T / O) | CC κ_bin | Silhouette | Edge | Sketch |",
            "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ])
        for fam in FAMILIES:
            for var in VARIANTS:
                m = report["families"][fam]["models"][var][readout]
                cc = m["cue-conflict"]
                lines.append(
                    f"| {fam} | {var} | {_fmt(m['clean_cv']['macro_acc'])} | "
                    f"{_fmt(cc['shape_bias'])} ({_fmt(cc['shape_rate'], '.2f')}/{_fmt(cc['texture_rate'], '.2f')}/{_fmt(cc['other_rate'], '.2f')}) | "
                    f"{_fmt(cc['human_binary_kappa'])} | "
                    f"{_fmt(m['silhouette']['macro_acc'])} | {_fmt(m['edge']['macro_acc'])} | {_fmt(m['sketch']['macro_acc'])} |"
                )
            lines.append("")
            lines.append(f"**{fam} paired contrasts (`{readout}`, 95% source-clustered bootstrap CI):**")
            for cname in ("alignet_minus_unalignet", "unalignet_minus_base"):
                c = report["families"][fam]["contrasts"][readout][cname]
                sb = c["cue-conflict"]["shape_bias"]
                sil = c["silhouette"]["macro_acc"]
                edg = c["edge"]["macro_acc"]
                ske = c["sketch"]["macro_acc"]
                lines.append(
                    f"- `{cname}`: CC shape_bias `{_fmt(sb['diff'], '+.3f')}` [{_fmt(sb['ci_low'], '+.3f')}, {_fmt(sb['ci_high'], '+.3f')}], "
                    f"silhouette `{_fmt(sil['diff'], '+.3f')}` [{_fmt(sil['ci_low'], '+.3f')}, {_fmt(sil['ci_high'], '+.3f')}], "
                    f"edge `{_fmt(edg['diff'], '+.3f')}` [{_fmt(edg['ci_low'], '+.3f')}, {_fmt(edg['ci_high'], '+.3f')}], "
                    f"sketch `{_fmt(ske['diff'], '+.3f')}` [{_fmt(ske['ci_low'], '+.3f')}, {_fmt(ske['ci_high'], '+.3f')}]"
                )
    return "\n".join(lines) + "\n"


def cmd_analyze(args: argparse.Namespace) -> None:
    manifest, rows = validate_manifest(args.manifest)
    manifest_sha = sha256_file(args.manifest)
    data_dir = Path(args.manifest).resolve().parent
    out_dir = Path(args.out).resolve()
    emb_dir = out_dir / "embeddings"
    analysis_dir = out_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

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

    # Load all 6 caches once.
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
                caches[cname] = {rep: saved[rep].astype(np.float64) for rep in args.representations}

    clean_idx = ds_indices["clean"]
    y_clean = np.asarray([cat_to_idx[r["category"]] for r in ds_rows["clean"]], dtype=np.int64)
    conf_local_idx = [i for i, r in enumerate(cc_rows) if not r["is_congruent"]]
    conf_rows = [cc_rows[i] for i in conf_local_idx]
    human_cc_conf = human_baselines["cue-conflict"]["confusion_matrix"]

    for rep in args.representations:
        families_out: dict[str, dict] = {}
        pred_csv_rows: list[dict] = []

        for family in FAMILIES:
            models_out: dict[str, dict] = {}
            preds_by_readout_var: dict[str, dict[str, np.ndarray]] = {
                "nearest_centroid": {},
                "linear_probe": {},
            }
            for variant in VARIANTS:
                cname = checkpoint_name(family, variant)
                emb = caches[cname][rep]
                x_clean = emb[clean_idx]

                # 1. Readout-free RSA on incongruent cue-conflict trials.
                cc_all_emb = emb[ds_indices["cue-conflict"]]
                rsa = compute_cue_conflict_rsa(
                    embeddings=cc_all_emb[conf_local_idx],
                    shape_cats=[r["shape_category"] for r in conf_rows],
                    tex_cats=[r["texture_category"] for r in conf_rows],
                    shape_srcs=[r["shape_source_id"] for r in conf_rows],
                    tex_srcs=[r["texture_source_id"] for r in conf_rows],
                    human_confusion=human_cc_conf,
                    categories=CATEGORIES,
                )

                # 2. Nearest-centroid readout.
                cent_cv = evaluate_clean_cv_centroid(x_clean, y_clean, n_classes, seed=args.seed)
                centroids = cent_cv["centroids"]
                cent_res: dict[str, dict] = {
                    "clean_cv": {"macro_acc": cent_cv["macro_acc"], "micro_acc": cent_cv["micro_acc"]}
                }

                # 3. Linear probe readout.
                probe_cv = evaluate_clean_cv_linear_probe(x_clean, y_clean, n_classes, seed=args.seed)
                w_probe, b_probe = probe_cv["W"], probe_cv["b"]
                probe_res: dict[str, dict] = {
                    "clean_cv": {
                        "macro_acc": probe_cv["macro_acc"],
                        "micro_acc": probe_cv["micro_acc"],
                        "best_alpha": probe_cv["best_alpha"],
                    }
                }

                for readout_name, pred_fn, out_dict in (
                    ("nearest_centroid", lambda x: predict_nearest_centroid(x, centroids), cent_res),
                    ("linear_probe", lambda x: predict_multinomial_logreg(x, w_probe, b_probe), probe_res),
                ):
                    ds_preds: dict[str, np.ndarray] = {}
                    for ds in CORE_DATASETS:
                        p = pred_fn(emb[ds_indices[ds]])
                        ds_preds[ds] = p
                        if ds == "cue-conflict":
                            out_dict[ds] = score_cue_conflict(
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
                            out_dict[ds] = score_standard_dataset(
                                preds=p,
                                true_cats=[r["category"] for r in d_rows],
                                human_by_filename=human_all[ds],
                                filenames=[r["filename"] for r in d_rows],
                                clean_macro_acc=out_dict["clean_cv"]["macro_acc"],
                                categories=CATEGORIES,
                            )

                        for row, pred_idx in zip(ds_rows[ds], p):
                            pred_csv_rows.append(
                                {
                                    "family": family,
                                    "variant": variant,
                                    "readout": readout_name,
                                    "dataset": ds,
                                    "image_id": row["image_id"],
                                    "filename": row["filename"],
                                    "category": row["category"],
                                    "texture_category": row.get("texture_category", ""),
                                    "is_congruent": row.get("is_congruent", ""),
                                    "prediction": CATEGORIES[int(pred_idx)],
                                }
                            )
                    preds_by_readout_var[readout_name][variant] = ds_preds

                models_out[variant] = {
                    "rsa": rsa,
                    "nearest_centroid": cent_res,
                    "linear_probe": probe_res,
                }

            contrasts_out = {
                readout_name: _compute_contrasts(
                    per_variant_metrics={v: models_out[v][readout_name] for v in VARIANTS},
                    preds_by_variant=preds_by_readout_var[readout_name],
                    ds_rows=ds_rows,
                    categories=CATEGORIES,
                    n_boot=args.n_boot,
                    seed=args.seed,
                )
                for readout_name in ("nearest_centroid", "linear_probe")
            }
            families_out[family] = {"models": models_out, "contrasts": contrasts_out}

        # Strip large confusion matrix array before JSON report serialization.
        human_report = {
            k: {hk: hv for hk, hv in v.items() if hk != "confusion_matrix"}
            for k, v in human_baselines.items()
        }
        report = _json_safe(
            {
                "representation": rep,
                "manifest_sha256": manifest_sha,
                "embedding_sha256": emb_hashes,
                "n_boot": args.n_boot,
                "seed": args.seed,
                "categories": list(CATEGORIES),
                "human_baselines": human_report,
                "families": families_out,
            }
        )

        report_path = analysis_dir / f"report_{rep}.json"
        summary_path = analysis_dir / f"summary_{rep}.md"
        preds_path = analysis_dir / f"predictions_{rep}.csv"

        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        summary_path.write_text(_format_summary_md(report), encoding="utf-8")
        with preds_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "family",
                    "variant",
                    "readout",
                    "dataset",
                    "image_id",
                    "filename",
                    "category",
                    "texture_category",
                    "is_congruent",
                    "prediction",
                ],
            )
            writer.writeheader()
            writer.writerows(pred_csv_rows)
        print(f"[analyze] Wrote {report_path}, {summary_path}, {preds_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate prepared Geirhos manifest and files")
    p_val.add_argument("--manifest", type=Path, required=True)

    p_emb = sub.add_parser("embed", help="Extract frozen embeddings for one checkpoint")
    p_emb.add_argument("--manifest", type=Path, required=True)
    p_emb.add_argument("--out", type=Path, default=Path("outputs/geirhos"))
    p_emb.add_argument("--family", choices=list(FAMILIES), required=True)
    p_emb.add_argument("--variant", choices=list(VARIANTS), required=True)
    p_emb.add_argument("--models", default="models")
    p_emb.add_argument("--batch-size", type=int, default=32)
    p_emb.add_argument("--download", action="store_true")
    p_emb.add_argument("--overwrite", action="store_true")

    p_ana = sub.add_parser("analyze", help="Analyze cached embeddings against human baselines")
    p_ana.add_argument("--manifest", type=Path, required=True)
    p_ana.add_argument("--out", type=Path, default=Path("outputs/geirhos"))
    p_ana.add_argument(
        "--representations",
        nargs="+",
        choices=list(REPRESENTATIONS),
        default=list(REPRESENTATIONS),
    )
    p_ana.add_argument("--n-boot", type=int, default=2000)
    p_ana.add_argument("--seed", type=int, default=2026)

    args = parser.parse_args()
    if args.command == "validate":
        cmd_validate(args)
    elif args.command == "embed":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        cmd_embed(args)
    else:
        if args.n_boot < 1:
            parser.error("--n-boot must be positive")
        cmd_analyze(args)


if __name__ == "__main__":
    main()
