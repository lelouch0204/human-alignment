"""Mechanistic layer-by-layer and spatial-region probing for Geirhos models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from human_alignment.geirhos import (
    _human_cue_conflict_stats,
    _human_standard_stats,
    _json_safe,
    _load_human_responses,
    compute_cue_conflict_rsa,
    evaluate_clean_cv_centroid,
    predict_nearest_centroid,
    score_cue_conflict,
    score_standard_dataset,
)
from human_alignment.geirhos_prepare import CATEGORIES, sha256_file
from human_alignment.models import FAMILIES, VARIANTS, checkpoint_name

TARGET_DATASETS = ("clean", "cue-conflict", "silhouette", "edge")
STANDARD_EVAL_DATASETS = ("silhouette", "edge")
HUMAN_EVAL_DATASETS = ("cue-conflict", "silhouette", "edge")
LAYERS = tuple(f"layer_{i}" for i in range(12))
REGION_LAYERS = ("layer_3", "layer_6", "layer_9", "layer_11")
REGIONS = ("boundary", "interior", "background")
FAMILY_GRID_SIZES = {"dino": 37, "siglip": 14}
FAMILY_POOLS = {"dino": ("cls", "mean_patch"), "siglip": ("mean_patch",)}


def split_silhouette_mask_regions(mask_path: Path | str, grid_size: int) -> dict[str, np.ndarray]:
    """Partition a silhouette mask into boundary, interior, and background patch grids.

    Loads the grayscale silhouette (black object on white background -> ``mask < 128``),
    downsamples with ``INTER_AREA`` (>0.5 threshold) to ``(grid_size, grid_size)``, and
    computes a 1-patch morphological boundary band around the foreground edge. Thin
    objects whose erosion is empty fall back to all-foreground for ``boundary`` and an
    empty ``interior`` mask.
    """
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, got {grid_size}")
    mask_file = Path(mask_path)
    gray = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read grayscale silhouette mask: {mask_file}")

    fg_full = (gray < 128).astype(np.float32)
    fg_area = cv2.resize(fg_full, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    fg = fg_area > 0.5
    if not np.any(fg) and np.any(fg_full > 0):
        fg_near = cv2.resize(fg_full, (grid_size, grid_size), interpolation=cv2.INTER_NEAREST)
        fg = fg_near > 0.5
        if not np.any(fg):
            fg = fg_area > 0.0

    fg_u8 = fg.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(fg_u8, kernel, iterations=1) > 0
    dilated = cv2.dilate(fg_u8, kernel, iterations=1) > 0

    if np.any(eroded):
        boundary = dilated ^ eroded
        interior = eroded
    else:
        # Thin objects: every foreground patch lies on the boundary.
        boundary = fg.copy()
        interior = np.zeros_like(fg, dtype=bool)
    background = ~dilated

    return {
        "boundary": boundary,
        "interior": interior,
        "background": background,
    }


def pool_patch_regions(patches: np.ndarray, region_masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Average spatial patch tokens ``[N_patches, D]`` per region, falling back to mean patch."""
    arr = np.asarray(patches, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2D nonempty patch array, got shape {arr.shape}")
    mean_patch = arr.mean(axis=0)
    pooled: dict[str, np.ndarray] = {}
    for region in REGIONS:
        flat_mask = np.asarray(region_masks[region], dtype=bool).reshape(-1)
        if flat_mask.shape[0] != arr.shape[0]:
            raise ValueError(
                f"Region {region!r} mask length {flat_mask.shape[0]} != patch count {arr.shape[0]}"
            )
        if np.any(flat_mask):
            pooled[region] = arr[flat_mask].mean(axis=0)
        else:
            pooled[region] = mean_patch.copy()
    return pooled


def _resolve_silhouette_mask_path(
    row: dict,
    data_dir: Path,
    sil_paths_by_source: dict[str, Path],
) -> Path:
    src_id = row["shape_source_id"]
    if src_id in sil_paths_by_source:
        return sil_paths_by_source[src_id]
    fallback = (data_dir / "mvh" / "silhouette" / row["shape_category"] / f"{src_id}.png").resolve()
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"Missing silhouette mask for shape_source_id={src_id!r} (checked manifest and {fallback})"
    )


def load_mechanistic_manifest(manifest_path: Path) -> tuple[dict, list[dict], dict[str, Path]]:
    """Validate and filter Geirhos manifest to ``clean``, ``cue-conflict``, ``silhouette``, ``edge``."""
    manifest_path = Path(manifest_path).resolve()
    data_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Expected schema_version 1, got {manifest.get('schema_version')}")

    all_rows = manifest.get("images", [])
    if not all_rows:
        raise ValueError("Manifest contains no images")

    target_set = set(TARGET_DATASETS)
    cat_set = set(CATEGORIES)
    seen_ids: set[str] = set()
    clean_hashes: set[str] = set()
    test_hashes: set[str] = set()
    cats_by_ds: dict[str, set[str]] = {}
    filtered_rows: list[dict] = []
    sil_paths_by_source: dict[str, Path] = {}

    for row in all_rows:
        img_id = row["image_id"]
        if img_id in seen_ids:
            raise ValueError(f"Duplicate image_id: {img_id}")
        seen_ids.add(img_id)

        ds = row["dataset"]
        if ds not in target_set:
            continue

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

        row_copy = dict(row)
        row_copy["_abs_path"] = str(img_path)
        filtered_rows.append(row_copy)

        if ds == "silhouette":
            sil_paths_by_source[row["source_id"]] = img_path

    overlap = clean_hashes & test_hashes
    if overlap:
        raise ValueError(f"Found {len(overlap)} overlapping SHA-256 hashes between clean and test sets")

    for ds in TARGET_DATASETS:
        present = cats_by_ds.get(ds, set())
        if present != cat_set:
            missing = sorted(cat_set - present)
            raise ValueError(f"Dataset {ds!r} missing categories: {missing}")

    # Verify every incongruent cue-conflict image has a matched silhouette mask.
    for row in filtered_rows:
        if row["dataset"] == "cue-conflict" and not row["is_congruent"]:
            _resolve_silhouette_mask_path(row, data_dir, sil_paths_by_source)

    human_csvs = manifest.get("human_csvs", {})
    for ds in HUMAN_EVAL_DATASETS:
        rels = human_csvs.get(ds, [])
        if not rels:
            raise ValueError(f"Missing human CSV list for {ds}")
        for rel in rels:
            csv_path = (data_dir / rel).resolve()
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing human CSV: {csv_path}")

    return manifest, filtered_rows, sil_paths_by_source


def _expected_npz_keys(family: str) -> list[str]:
    keys = ["pre_logits"]
    for layer_name in LAYERS:
        for pool in FAMILY_POOLS[family]:
            keys.append(f"{layer_name}__{pool}")
    for layer_name in REGION_LAYERS:
        for region in REGIONS:
            keys.append(f"{layer_name}__conflict_{region}")
    return keys


def cmd_extract(args: argparse.Namespace) -> None:
    from human_alignment.models import VisionModel, load_images

    _, rows, sil_paths_by_source = load_mechanistic_manifest(args.manifest)
    data_dir = Path(args.manifest).resolve().parent
    manifest_sha = sha256_file(args.manifest)
    image_ids = [r["image_id"] for r in rows]

    conflict_indices = [
        i for i, r in enumerate(rows) if r["dataset"] == "cue-conflict" and not r["is_congruent"]
    ]
    conflict_rows = [rows[i] for i in conflict_indices]
    conflict_image_ids = [r["image_id"] for r in conflict_rows]
    global_to_conflict_pos = {g_idx: c_pos for c_pos, g_idx in enumerate(conflict_indices)}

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
                and "conflict_image_ids" in cached
                and cached["manifest_sha256"].item() == manifest_sha
                and cached["image_ids"].tolist() == image_ids
                and cached["conflict_image_ids"].tolist() == conflict_image_ids
                and all(k in cached for k in expected_keys)
            ):
                print(f"[extract] Reusing validated cache: {npz_path}", flush=True)
                return

    grid_size = FAMILY_GRID_SIZES[args.family]
    n_patches = grid_size * grid_size

    # Precompute region masks once per unique silhouette source.
    region_masks_by_src: dict[str, dict[str, np.ndarray]] = {}
    empty_region_counts = {region: 0 for region in REGIONS}
    for row in conflict_rows:
        src_id = row["shape_source_id"]
        if src_id not in region_masks_by_src:
            mask_path = _resolve_silhouette_mask_path(row, data_dir, sil_paths_by_source)
            region_masks_by_src[src_id] = split_silhouette_mask_regions(mask_path, grid_size)
        for region in REGIONS:
            if not np.any(region_masks_by_src[src_id][region]):
                empty_region_counts[region] += 1

    model = VisionModel(args.family, args.variant, cache_dir=args.models, download=False)
    spec_shape = model.input_spec.shape.as_list()
    height = int(spec_shape[1]) if spec_shape[1] else 224
    width = int(spec_shape[2]) if spec_shape[2] else 224

    paths = [r["_abs_path"] for r in rows]
    batch_size = int(args.batch_size)
    layer_chunks: dict[str, list[np.ndarray]] = {
        k: [] for k in ["pre_logits", *(f"{ln}__{p}" for ln in LAYERS for p in FAMILY_POOLS[args.family])]
    }
    region_arrays: dict[str, np.ndarray] = {}
    embed_dim: int | None = None

    for start in range(0, len(paths), batch_size):
        end = min(start + batch_size, len(paths))
        batch = load_images(paths[start:end], size=(width, height))
        outputs = model.predict(batch)

        pre = np.array(outputs["pre_logits"], dtype=np.float32, copy=True)
        if pre.ndim != 2 or not np.isfinite(pre).all():
            raise ValueError(f"Invalid pre_logits for {name} at batch {start}")
        if embed_dim is None:
            embed_dim = int(pre.shape[1])
            for ln in REGION_LAYERS:
                for reg in REGIONS:
                    region_arrays[f"{ln}__conflict_{reg}"] = np.empty(
                        (len(conflict_rows), embed_dim), dtype=np.float32
                    )
        layer_chunks["pre_logits"].append(pre)

        batch_conflict_slots = [
            (local_i, global_to_conflict_pos[start + local_i], rows[start + local_i]["shape_source_id"])
            for local_i in range(end - start)
            if (start + local_i) in global_to_conflict_pos
        ]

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
                layer_chunks[f"{layer_name}__mean_patch"].append(patches.mean(axis=1))
            else:
                if tok.shape[1] != n_patches:
                    raise ValueError(
                        f"Expected {n_patches} tokens for siglip {layer_name}, got {tok.shape}"
                    )
                patches = tok
                layer_chunks[f"{layer_name}__mean_patch"].append(patches.mean(axis=1))

            if layer_name in REGION_LAYERS and batch_conflict_slots:
                for local_i, c_pos, src_id in batch_conflict_slots:
                    pooled = pool_patch_regions(patches[local_i], region_masks_by_src[src_id])
                    for reg in REGIONS:
                        region_arrays[f"{layer_name}__conflict_{reg}"][c_pos] = pooled[reg]

        del outputs

    payload: dict[str, np.ndarray] = {
        "manifest_sha256": np.asarray(manifest_sha),
        "family": np.asarray(args.family),
        "variant": np.asarray(args.variant),
        "image_ids": np.asarray(image_ids),
        "conflict_image_ids": np.asarray(conflict_image_ids),
    }
    for key, chunks in layer_chunks.items():
        arr = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in {key} for {name}")
        payload[key] = arr
    for key, arr in region_arrays.items():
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
        "n_conflict": len(conflict_image_ids),
        "grid_size": grid_size,
        "input_size": [height, width],
        "embed_dim": embed_dim,
        "empty_region_fallbacks": empty_region_counts,
        "arrays": {k: list(v.shape) for k, v in payload.items() if v.ndim >= 1},
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[extract] Saved {npz_path} ({len(image_ids)} images, {len(conflict_image_ids)} conflict)", flush=True)


def _fmt(val: float | None, spec: str = ".3f") -> str:
    if val is None or not np.isfinite(val):
        return "nan"
    return format(val, spec)


def _format_summary_md(report: dict) -> str:
    lines = [
        "# Geirhos Mechanistic Layer & Spatial-Region Probing Summary",
        "",
        f"- Filtered images: `{report['n_images']}` (`clean`, `cue-conflict`, `silhouette`, `edge`)",
        f"- Incongruent cue-conflict trials: `{report['n_conflict']}`",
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
    for ds in STANDARD_EVAL_DATASETS:
        hs = h[ds]
        lines.append(
            f"| {ds} | acc={_fmt(hs['accuracy'])} | {_fmt(hs['human_vs_human_binary_kappa'])} | "
            f"{_fmt(hs['human_vs_human_multiclass_kappa'])} |"
        )

    for family in FAMILIES:
        fam_data = report["families"][family]
        lines.extend(["", f"## Family: `{family}` — Layerwise Probing"])
        for pool in fam_data["pools"]:
            lines.extend([
                "",
                f"### `{family}` / `{pool}` (plus `pre_logits`)",
                "",
                "| Layer | Variant | RSA Shape Eff | RSA Tex Eff | RSA S−T | Clean CV | CC Shape Bias (S/T/O) | Silhouette | Edge |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
            ])
            for layer_name in (*LAYERS, "pre_logits"):
                pool_key = "pre_logits" if layer_name == "pre_logits" else pool
                for variant in VARIANTS:
                    entry = fam_data["models"][variant]["layers"][layer_name][pool_key]
                    cs = entry["rsa"]["cross_source"]
                    nc = entry["nearest_centroid"]
                    cc = nc["cue-conflict"]
                    lines.append(
                        f"| {layer_name} | {variant} | {_fmt(cs['shape_effect'], '.4f')} | "
                        f"{_fmt(cs['texture_effect'], '.4f')} | {_fmt(cs['shape_minus_texture'], '.4f')} | "
                        f"{_fmt(nc['clean_cv']['macro_acc'])} | "
                        f"{_fmt(cc['shape_bias'])} ({_fmt(cc['shape_rate'], '.2f')}/{_fmt(cc['texture_rate'], '.2f')}/{_fmt(cc['other_rate'], '.2f')}) | "
                        f"{_fmt(nc['silhouette']['macro_acc'])} | {_fmt(nc['edge']['macro_acc'])} |"
                    )

            lines.extend([
                "",
                f"### `{family}` / `{pool}` — AligNet − UnAligNet Layerwise Deltas",
                "",
                "| Layer | Δ RSA S−T | Δ CC Shape Bias | Δ Silhouette Acc | Δ Edge Acc |",
                "| --- | ---: | ---: | ---: | ---: |",
            ])
            for layer_name in (*LAYERS, "pre_logits"):
                pool_key = "pre_logits" if layer_name == "pre_logits" else pool
                al = fam_data["models"]["alignet"]["layers"][layer_name][pool_key]
                un = fam_data["models"]["unalignet"]["layers"][layer_name][pool_key]
                d_rsa = al["rsa"]["cross_source"]["shape_minus_texture"] - un["rsa"]["cross_source"]["shape_minus_texture"]
                d_sb = al["nearest_centroid"]["cue-conflict"]["shape_bias"] - un["nearest_centroid"]["cue-conflict"]["shape_bias"]
                d_sil = al["nearest_centroid"]["silhouette"]["macro_acc"] - un["nearest_centroid"]["silhouette"]["macro_acc"]
                d_edg = al["nearest_centroid"]["edge"]["macro_acc"] - un["nearest_centroid"]["edge"]["macro_acc"]
                lines.append(
                    f"| {layer_name} | {_fmt(d_rsa, '+.4f')} | {_fmt(d_sb, '+.3f')} | "
                    f"{_fmt(d_sil, '+.3f')} | {_fmt(d_edg, '+.3f')} |"
                )

        lines.extend([
            "",
            f"## Family: `{family}` — Spatial Region Probing (Layers 3, 6, 9, 11)",
            "",
            "| Layer | Region | Variant | RSA Shape Eff | RSA Tex Eff | RSA S−T | CC Shape Bias (S/T/O) |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ])
        for layer_name in REGION_LAYERS:
            for region in REGIONS:
                for variant in VARIANTS:
                    reg_entry = fam_data["models"][variant]["regions"][layer_name][region]
                    cs = reg_entry["rsa"]["cross_source"]
                    cc = reg_entry["nearest_centroid"]["cue-conflict"]
                    lines.append(
                        f"| {layer_name} | {region} | {variant} | {_fmt(cs['shape_effect'], '.4f')} | "
                        f"{_fmt(cs['texture_effect'], '.4f')} | {_fmt(cs['shape_minus_texture'], '.4f')} | "
                        f"{_fmt(cc['shape_bias'])} ({_fmt(cc['shape_rate'], '.2f')}/{_fmt(cc['texture_rate'], '.2f')}/{_fmt(cc['other_rate'], '.2f')}) |"
                    )

        lines.extend([
            "",
            f"### `{family}` — Boundary vs. Interior & AligNet − UnAligNet Region Deltas",
            "",
            "| Layer | Variant | Boundary − Interior (RSA S−T) | Boundary − Interior (CC SB) | AligNet − UnAligNet Boundary SB | AligNet − UnAligNet Interior SB |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for layer_name in REGION_LAYERS:
            al_b = fam_data["models"]["alignet"]["regions"][layer_name]["boundary"]["nearest_centroid"]["cue-conflict"]["shape_bias"]
            un_b = fam_data["models"]["unalignet"]["regions"][layer_name]["boundary"]["nearest_centroid"]["cue-conflict"]["shape_bias"]
            al_i = fam_data["models"]["alignet"]["regions"][layer_name]["interior"]["nearest_centroid"]["cue-conflict"]["shape_bias"]
            un_i = fam_data["models"]["unalignet"]["regions"][layer_name]["interior"]["nearest_centroid"]["cue-conflict"]["shape_bias"]
            for variant in VARIANTS:
                b_entry = fam_data["models"][variant]["regions"][layer_name]["boundary"]
                i_entry = fam_data["models"][variant]["regions"][layer_name]["interior"]
                b_minus_i_rsa = b_entry["rsa"]["cross_source"]["shape_minus_texture"] - i_entry["rsa"]["cross_source"]["shape_minus_texture"]
                b_minus_i_sb = b_entry["nearest_centroid"]["cue-conflict"]["shape_bias"] - i_entry["nearest_centroid"]["cue-conflict"]["shape_bias"]
                al_un_b = (al_b - un_b) if variant == "alignet" else None
                al_un_i = (al_i - un_i) if variant == "alignet" else None
                lines.append(
                    f"| {layer_name} | {variant} | {_fmt(b_minus_i_rsa, '+.4f')} | "
                    f"{_fmt(b_minus_i_sb, '+.3f')} | {_fmt(al_un_b, '+.3f')} | {_fmt(al_un_i, '+.3f')} |"
                )

    return "\n".join(lines) + "\n"


def cmd_analyze(args: argparse.Namespace) -> None:
    manifest, rows, _ = load_mechanistic_manifest(args.manifest)
    manifest_sha = sha256_file(args.manifest)
    data_dir = Path(args.manifest).resolve().parent
    out_dir = Path(args.out).resolve()
    emb_dir = out_dir / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)

    image_ids = [r["image_id"] for r in rows]
    cat_to_idx = {c: i for i, c in enumerate(CATEGORIES)}
    n_classes = len(CATEGORIES)

    ds_indices: dict[str, list[int]] = {}
    ds_rows: dict[str, list[dict]] = {}
    for idx, row in enumerate(rows):
        ds_indices.setdefault(row["dataset"], []).append(idx)
        ds_rows.setdefault(row["dataset"], []).append(row)

    cc_rows = ds_rows["cue-conflict"]
    conf_local_idx = [i for i, r in enumerate(cc_rows) if not r["is_congruent"]]
    conf_rows = [cc_rows[i] for i in conf_local_idx]
    conflict_image_ids = [r["image_id"] for r in conf_rows]

    human_csv_subset = {ds: manifest["human_csvs"][ds] for ds in HUMAN_EVAL_DATASETS}
    human_all = _load_human_responses(data_dir, human_csv_subset, CATEGORIES)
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
    for ds in STANDARD_EVAL_DATASETS:
        d_rows = ds_rows[ds]
        human_baselines[ds] = _human_standard_stats(
            filenames=[r["filename"] for r in d_rows],
            true_cats=[r["category"] for r in d_rows],
            human_by_file=human_all[ds],
            categories=CATEGORIES,
        )

    clean_idx = ds_indices["clean"]
    y_clean = np.asarray([cat_to_idx[r["category"]] for r in ds_rows["clean"]], dtype=np.int64)
    human_cc_conf = human_baselines["cue-conflict"]["confusion_matrix"]

    conf_shape_cats = [r["shape_category"] for r in conf_rows]
    conf_tex_cats = [r["texture_category"] for r in conf_rows]
    conf_shape_srcs = [r["shape_source_id"] for r in conf_rows]
    conf_tex_srcs = [r["texture_source_id"] for r in conf_rows]
    conf_filenames = [r["filename"] for r in conf_rows]
    conf_false_flags = [False] * len(conf_rows)

    emb_hashes: dict[str, str] = {}
    families_out: dict[str, dict] = {}

    for family in FAMILIES:
        pools = FAMILY_POOLS[family]
        models_out: dict[str, dict] = {}
        expected_keys = _expected_npz_keys(family)

        for variant in VARIANTS:
            cname = checkpoint_name(family, variant)
            npz_path = emb_dir / f"{cname}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing embedding cache: {npz_path}")
            emb_hashes[cname] = sha256_file(npz_path)

            layers_out: dict[str, dict] = {}
            regions_out: dict[str, dict] = {}
            mean_patch_centroids: dict[str, np.ndarray] = {}

            with np.load(npz_path, allow_pickle=False) as saved:
                if saved["manifest_sha256"].item() != manifest_sha:
                    raise ValueError(f"Manifest SHA mismatch in {npz_path}")
                if saved["image_ids"].tolist() != image_ids:
                    raise ValueError(f"Image ID order mismatch in {npz_path}")
                if saved["conflict_image_ids"].tolist() != conflict_image_ids:
                    raise ValueError(f"Conflict image ID order mismatch in {npz_path}")
                for key in expected_keys:
                    if key not in saved:
                        raise KeyError(f"Missing array {key!r} in {npz_path}")

                for layer_name in (*LAYERS, "pre_logits"):
                    layer_pools = ("pre_logits",) if layer_name == "pre_logits" else pools
                    pool_res: dict[str, dict] = {}
                    for pool in layer_pools:
                        arr_key = "pre_logits" if layer_name == "pre_logits" else f"{layer_name}__{pool}"
                        emb = saved[arr_key].astype(np.float64)

                        cc_all_emb = emb[ds_indices["cue-conflict"]]
                        rsa = compute_cue_conflict_rsa(
                            embeddings=cc_all_emb[conf_local_idx],
                            shape_cats=conf_shape_cats,
                            tex_cats=conf_tex_cats,
                            shape_srcs=conf_shape_srcs,
                            tex_srcs=conf_tex_srcs,
                            human_confusion=human_cc_conf,
                            categories=CATEGORIES,
                        )

                        cent_cv = evaluate_clean_cv_centroid(emb[clean_idx], y_clean, n_classes, seed=args.seed)
                        centroids = cent_cv["centroids"]
                        if pool == "mean_patch" and layer_name in REGION_LAYERS:
                            mean_patch_centroids[layer_name] = centroids

                        cc_preds = predict_nearest_centroid(cc_all_emb, centroids)
                        nc_res: dict[str, dict] = {
                            "clean_cv": {"macro_acc": cent_cv["macro_acc"], "micro_acc": cent_cv["micro_acc"]},
                            "cue-conflict": score_cue_conflict(
                                preds=cc_preds,
                                shape_cats=[r["shape_category"] for r in cc_rows],
                                tex_cats=[r["texture_category"] for r in cc_rows],
                                is_congruent=[bool(r["is_congruent"]) for r in cc_rows],
                                human_by_filename=human_all["cue-conflict"],
                                filenames=[r["filename"] for r in cc_rows],
                                human_stats=human_baselines["cue-conflict"],
                                categories=CATEGORIES,
                            ),
                        }
                        for ds in STANDARD_EVAL_DATASETS:
                            d_rows = ds_rows[ds]
                            d_preds = predict_nearest_centroid(emb[ds_indices[ds]], centroids)
                            nc_res[ds] = score_standard_dataset(
                                preds=d_preds,
                                true_cats=[r["category"] for r in d_rows],
                                human_by_filename=human_all[ds],
                                filenames=[r["filename"] for r in d_rows],
                                clean_macro_acc=cent_cv["macro_acc"],
                                categories=CATEGORIES,
                            )

                        pool_res[pool] = {"rsa": rsa, "nearest_centroid": nc_res}
                    layers_out[layer_name] = pool_res

                for layer_name in REGION_LAYERS:
                    centroids_mp = mean_patch_centroids[layer_name]
                    reg_res: dict[str, dict] = {}
                    for region in REGIONS:
                        x_reg = saved[f"{layer_name}__conflict_{region}"].astype(np.float64)
                        rsa_reg = compute_cue_conflict_rsa(
                            embeddings=x_reg,
                            shape_cats=conf_shape_cats,
                            tex_cats=conf_tex_cats,
                            shape_srcs=conf_shape_srcs,
                            tex_srcs=conf_tex_srcs,
                            human_confusion=human_cc_conf,
                            categories=CATEGORIES,
                        )
                        preds_reg = predict_nearest_centroid(x_reg, centroids_mp)
                        cc_reg = score_cue_conflict(
                            preds=preds_reg,
                            shape_cats=conf_shape_cats,
                            tex_cats=conf_tex_cats,
                            is_congruent=conf_false_flags,
                            human_by_filename=human_all["cue-conflict"],
                            filenames=conf_filenames,
                            human_stats=human_baselines["cue-conflict"],
                            categories=CATEGORIES,
                        )
                        reg_res[region] = {
                            "rsa": rsa_reg,
                            "nearest_centroid": {"cue-conflict": cc_reg},
                        }
                    regions_out[layer_name] = reg_res

            models_out[variant] = {"layers": layers_out, "regions": regions_out}

        families_out[family] = {"pools": list(pools), "models": models_out}

    human_report = {
        k: {hk: hv for hk, hv in v.items() if hk != "confusion_matrix"}
        for k, v in human_baselines.items()
    }
    report = _json_safe(
        {
            "manifest_sha256": manifest_sha,
            "embedding_sha256": emb_hashes,
            "n_images": len(image_ids),
            "n_conflict": len(conflict_image_ids),
            "layers": [*LAYERS, "pre_logits"],
            "region_layers": list(REGION_LAYERS),
            "regions": list(REGIONS),
            "seed": args.seed,
            "categories": list(CATEGORIES),
            "human_baselines": human_report,
            "families": families_out,
        }
    )

    report_path = out_dir / "report.json"
    summary_path = out_dir / "summary.md"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(_format_summary_md(report), encoding="utf-8")
    print(f"[analyze] Wrote {report_path} and {summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract per-layer and spatial-region embeddings")
    p_ext.add_argument("--manifest", type=Path, required=True)
    p_ext.add_argument("--out", type=Path, default=Path("outputs/geirhos_mechanistic"))
    p_ext.add_argument("--family", choices=list(FAMILIES), required=True)
    p_ext.add_argument("--variant", choices=list(VARIANTS), required=True)
    p_ext.add_argument("--models", default="models")
    p_ext.add_argument("--batch-size", type=int, default=16)
    p_ext.add_argument("--overwrite", action="store_true")

    p_ana = sub.add_parser("analyze", help="Run mechanistic layer and region analysis on CPU")
    p_ana.add_argument("--manifest", type=Path, required=True)
    p_ana.add_argument("--out", type=Path, default=Path("outputs/geirhos_mechanistic"))
    p_ana.add_argument("--seed", type=int, default=2026)

    args = parser.parse_args()
    if args.command == "extract":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        cmd_extract(args)
    else:
        cmd_analyze(args)


if __name__ == "__main__":
    main()
