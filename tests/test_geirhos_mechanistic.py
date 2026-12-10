"""Offline CPU unit tests for mechanistic layer and spatial-region probing."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from human_alignment.geirhos_mechanistic import (
    LAYERS,
    REGION_LAYERS,
    REGIONS,
    cmd_analyze,
    load_mechanistic_manifest,
    pool_patch_regions,
    split_silhouette_mask_regions,
)
from human_alignment.geirhos_prepare import CATEGORIES, sha256_file
from human_alignment.models import FAMILIES, VARIANTS, checkpoint_name


class TestSilhouetteMaskRegions(unittest.TestCase):
    def test_no_tensorflow_top_level_import(self) -> None:
        self.assertNotIn("tensorflow", sys.modules)

    def test_split_37_and_14_solid_square(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mask_path = Path(tmp) / "square.png"
            img = np.full((224, 224), 255, dtype=np.uint8)
            img[56:168, 56:168] = 0
            cv2.imwrite(str(mask_path), img)

            for grid_size in (37, 14):
                regions = split_silhouette_mask_regions(mask_path, grid_size)
                self.assertEqual(set(regions.keys()), set(REGIONS))
                for r in REGIONS:
                    self.assertEqual(regions[r].shape, (grid_size, grid_size))
                    self.assertEqual(regions[r].dtype, bool)
                    self.assertTrue(np.any(regions[r]), f"Expected non-empty {r} at grid={grid_size}")

                # Boundary, interior, and background are mutually disjoint and partition the grid.
                b, i, bg = regions["boundary"], regions["interior"], regions["background"]
                self.assertFalse(np.any(b & i))
                self.assertFalse(np.any(b & bg))
                self.assertFalse(np.any(i & bg))
                self.assertTrue(np.all(b | i | bg))

    def test_thin_object_fallback_and_pooling_no_nans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            thin_path = Path(tmp) / "thin.png"
            img_thin = np.full((224, 224), 255, dtype=np.uint8)
            # 12px wide vertical bar -> ~0.75 patches at 14x14, ~1px wide after threshold.
            img_thin[32:192, 106:118] = 0
            cv2.imwrite(str(thin_path), img_thin)

            regions_14 = split_silhouette_mask_regions(thin_path, 14)
            self.assertFalse(np.any(regions_14["interior"]))
            self.assertTrue(np.any(regions_14["boundary"]))
            self.assertTrue(np.any(regions_14["background"]))

            # Also test all-foreground mask (empty background).
            full_path = Path(tmp) / "full.png"
            cv2.imwrite(str(full_path), np.zeros((224, 224), dtype=np.uint8))
            regions_full = split_silhouette_mask_regions(full_path, 14)
            self.assertFalse(np.any(regions_full["background"]))

            rng = np.random.default_rng(11)
            patches = rng.normal(size=(14 * 14, 16)).astype(np.float32)
            mean_patch = patches.mean(axis=0)

            pooled_thin = pool_patch_regions(patches, regions_14)
            for reg in REGIONS:
                self.assertTrue(np.isfinite(pooled_thin[reg]).all())
            np.testing.assert_allclose(pooled_thin["interior"], mean_patch, atol=1e-6)
            expected_b = patches[regions_14["boundary"].reshape(-1)].mean(axis=0)
            np.testing.assert_allclose(pooled_thin["boundary"], expected_b, atol=1e-6)

            pooled_full = pool_patch_regions(patches, regions_full)
            np.testing.assert_allclose(pooled_full["background"], mean_patch, atol=1e-6)


class TestMechanisticEndToEndAnalyze(unittest.TestCase):
    def test_end_to_end_analyze_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "out"
            emb_dir = out_dir / "embeddings"
            data_dir.mkdir(parents=True)
            emb_dir.mkdir(parents=True)

            images: list[dict] = []
            human_csvs: dict[str, list[str]] = {}
            rng = np.random.default_rng(2026)

            def _make_bytes_file(rel: str, payload: bytes) -> tuple[str, str]:
                p = data_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload)
                return rel, sha256_file(p)

            def _make_sil_png(rel: str) -> tuple[str, str]:
                p = data_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                arr = np.full((64, 64), 255, dtype=np.uint8)
                arr[16:48, 16:48] = 0
                cv2.imwrite(str(p), arr)
                return rel, sha256_file(p)

            # 6 clean images per category (96 total).
            for cat in CATEGORIES:
                for k in range(6):
                    rel, h = _make_bytes_file(f"clean/{cat}/v2_{k}.jpg", f"clean-{cat}-{k}".encode())
                    images.append(
                        {
                            "image_id": f"clean:{cat}_{k}",
                            "dataset": "clean",
                            "filename": f"v2_{k}.jpg",
                            "rel_path": rel,
                            "sha256": h,
                            "category": cat,
                            "source_id": f"v2_{cat}_{k}",
                        }
                    )

            # cue-conflict: 1 congruent + 2 incongruent per category (48 total, 32 incongruent).
            cc_files: list[tuple[str, str]] = []
            for c_idx, sc in enumerate(CATEGORIES):
                rel0, h0 = _make_bytes_file(f"mvh/cue-conflict/{sc}/{sc}1-{sc}2.png", f"cc-{sc}-cong".encode())
                images.append(
                    {
                        "image_id": f"cue-conflict:{sc}1-{sc}2",
                        "dataset": "cue-conflict",
                        "filename": f"{sc}1-{sc}2.png",
                        "rel_path": rel0,
                        "sha256": h0,
                        "category": sc,
                        "shape_category": sc,
                        "texture_category": sc,
                        "shape_source_id": f"{sc}1",
                        "texture_source_id": f"{sc}2",
                        "source_id": f"{sc}1",
                        "is_congruent": True,
                    }
                )
                cc_files.append((f"{sc}1-{sc}2.png", sc))

                for m in (1, 2):
                    tc = CATEGORIES[(c_idx + m) % len(CATEGORIES)]
                    fname = f"{sc}{m}-{tc}{m}.png"
                    rel, h = _make_bytes_file(f"mvh/cue-conflict/{sc}/{fname}", f"cc-{fname}".encode())
                    images.append(
                        {
                            "image_id": f"cue-conflict:{Path(fname).stem}",
                            "dataset": "cue-conflict",
                            "filename": fname,
                            "rel_path": rel,
                            "sha256": h,
                            "category": sc,
                            "shape_category": sc,
                            "texture_category": tc,
                            "shape_source_id": f"{sc}{m}",
                            "texture_source_id": f"{tc}{m}",
                            "source_id": f"{sc}{m}",
                            "is_congruent": False,
                        }
                    )
                    cc_files.append((fname, sc))

            # silhouette (real small PNGs), edge, and sketch (sketch must be ignored).
            std_files: dict[str, list[tuple[str, str]]] = {}
            for ds in ("silhouette", "edge", "sketch"):
                std_files[ds] = []
                for cat in CATEGORIES:
                    for m in (1, 2):
                        fname = f"{cat}{m}.png"
                        if ds == "silhouette":
                            rel, h = _make_sil_png(f"mvh/{ds}/{cat}/{fname}")
                        else:
                            rel, h = _make_bytes_file(f"mvh/{ds}/{cat}/{fname}", f"{ds}-{fname}".encode())
                        images.append(
                            {
                                "image_id": f"{ds}:{cat}{m}",
                                "dataset": ds,
                                "filename": fname,
                                "rel_path": rel,
                                "sha256": h,
                                "category": cat,
                                "source_id": f"{cat}{m}",
                            }
                        )
                        std_files[ds].append((fname, cat))

            for ds in ("cue-conflict", "silhouette", "edge", "sketch"):
                human_csvs[ds] = []
                file_list = cc_files if ds == "cue-conflict" else std_files[ds]
                for s_idx in (1, 2):
                    rel_csv = f"human/{ds}/{ds}_subject-{s_idx:02d}_session_1.csv"
                    csv_path = data_dir / rel_csv
                    csv_path.parent.mkdir(parents=True, exist_ok=True)
                    with csv_path.open("w", encoding="utf-8", newline="") as handle:
                        writer = csv.DictWriter(
                            handle,
                            fieldnames=[
                                "subj",
                                "session",
                                "trial",
                                "rt",
                                "object_response",
                                "category",
                                "condition",
                                "imagename",
                            ],
                        )
                        writer.writeheader()
                        for t_idx, (fname, gt_cat) in enumerate(file_list, start=1):
                            writer.writerow(
                                {
                                    "subj": f"subject-{s_idx:02d}",
                                    "session": 1,
                                    "trial": t_idx,
                                    "rt": 0.9,
                                    "object_response": gt_cat,
                                    "category": gt_cat,
                                    "condition": 0,
                                    "imagename": f"{t_idx:04d}_xx_s01_0_{gt_cat}_00_{fname}",
                                }
                            )
                    human_csvs[ds].append(rel_csv)

            manifest_path = data_dir / "manifest.json"
            manifest = {
                "schema_version": 1,
                "provenance": {"synthetic": True},
                "categories": list(CATEGORIES),
                "summary": {
                    "dataset_counts": {
                        "clean": 96,
                        "cue-conflict": 48,
                        "silhouette": 32,
                        "edge": 32,
                        "sketch": 32,
                    }
                },
                "human_csvs": human_csvs,
                "images": images,
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            manifest_sha = sha256_file(manifest_path)

            _, filtered_rows, _ = load_mechanistic_manifest(manifest_path)
            # 96 clean + 48 cue-conflict + 32 silhouette + 32 edge = 208 (32 sketch skipped).
            self.assertEqual(len(filtered_rows), 208)
            filtered_ids = [r["image_id"] for r in filtered_rows]
            conflict_rows = [r for r in filtered_rows if r["dataset"] == "cue-conflict" and not r["is_congruent"]]
            conflict_ids = [r["image_id"] for r in conflict_rows]
            self.assertEqual(len(conflict_ids), 32)

            d = 24
            basis = np.linalg.qr(rng.normal(size=(d, len(CATEGORIES))))[0].T
            cat_to_idx = {c: i for i, c in enumerate(CATEGORIES)}

            def _make_emb(shape_weight: float) -> np.ndarray:
                arr = np.zeros((len(filtered_rows), d), dtype=np.float32)
                for idx, row in enumerate(filtered_rows):
                    s_vec = basis[cat_to_idx[row["category"]]]
                    if row["dataset"] == "cue-conflict" and not row["is_congruent"]:
                        t_vec = basis[cat_to_idx[row["texture_category"]]]
                        vec = shape_weight * s_vec + (1.0 - shape_weight) * t_vec
                    else:
                        vec = s_vec
                    arr[idx] = (vec + 0.04 * rng.normal(size=d)).astype(np.float32)
                return arr

            def _make_conflict_emb(shape_weight: float) -> np.ndarray:
                arr = np.zeros((len(conflict_rows), d), dtype=np.float32)
                for idx, row in enumerate(conflict_rows):
                    s_vec = basis[cat_to_idx[row["shape_category"]]]
                    t_vec = basis[cat_to_idx[row["texture_category"]]]
                    vec = shape_weight * s_vec + (1.0 - shape_weight) * t_vec
                    arr[idx] = (vec + 0.04 * rng.normal(size=d)).astype(np.float32)
                return arr

            for fam in FAMILIES:
                for var in VARIANTS:
                    payload: dict[str, np.ndarray] = {
                        "manifest_sha256": np.asarray(manifest_sha),
                        "family": np.asarray(fam),
                        "variant": np.asarray(var),
                        "image_ids": np.asarray(filtered_ids),
                        "conflict_image_ids": np.asarray(conflict_ids),
                    }
                    # Late layers: alignet is shape-biased (0.9), unalignet/base are texture-biased (0.15).
                    late_sw = 0.9 if var == "alignet" else 0.15
                    payload["pre_logits"] = _make_emb(late_sw)

                    for l_idx, layer_name in enumerate(LAYERS):
                        sw = 0.2 if l_idx < 6 else late_sw
                        payload[f"{layer_name}__mean_patch"] = _make_emb(sw)
                        if fam == "dino":
                            payload[f"{layer_name}__cls"] = _make_emb(sw)

                    for layer_name in REGION_LAYERS:
                        # Boundary encodes more shape than interior/background for alignet.
                        payload[f"{layer_name}__conflict_boundary"] = _make_conflict_emb(0.9 if var == "alignet" else 0.25)
                        payload[f"{layer_name}__conflict_interior"] = _make_conflict_emb(0.5 if var == "alignet" else 0.15)
                        payload[f"{layer_name}__conflict_background"] = _make_conflict_emb(0.15)

                    np.savez(emb_dir / f"{checkpoint_name(fam, var)}.npz", **payload)

            cmd_analyze(argparse.Namespace(manifest=manifest_path, out=out_dir, seed=2026))

            report_path = out_dir / "report.json"
            summary_path = out_dir / "summary.md"
            self.assertTrue(report_path.is_file())
            self.assertTrue(summary_path.is_file())

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["n_images"], 208)
            self.assertEqual(report["n_conflict"], 32)
            self.assertEqual(report["layers"], [*LAYERS, "pre_logits"])

            for fam in FAMILIES:
                pools = report["families"][fam]["pools"]
                expected_pools = ["cls", "mean_patch"] if fam == "dino" else ["mean_patch"]
                self.assertEqual(pools, expected_pools)

                for pool in expected_pools:
                    al_l9 = report["families"][fam]["models"]["alignet"]["layers"]["layer_9"][pool]
                    un_l9 = report["families"][fam]["models"]["unalignet"]["layers"]["layer_9"][pool]
                    self.assertGreater(al_l9["rsa"]["cross_source"]["shape_minus_texture"], 0.4)
                    self.assertLess(un_l9["rsa"]["cross_source"]["shape_minus_texture"], -0.4)
                    self.assertGreater(al_l9["nearest_centroid"]["cue-conflict"]["shape_bias"], 0.8)
                    self.assertLess(un_l9["nearest_centroid"]["cue-conflict"]["shape_bias"], 0.2)
                    self.assertGreater(al_l9["nearest_centroid"]["silhouette"]["macro_acc"], 0.9)
                    self.assertGreater(al_l9["nearest_centroid"]["edge"]["macro_acc"], 0.9)

                # Region probing checks at layer_9.
                al_b = report["families"][fam]["models"]["alignet"]["regions"]["layer_9"]["boundary"]
                al_bg = report["families"][fam]["models"]["alignet"]["regions"]["layer_9"]["background"]
                self.assertGreater(
                    al_b["nearest_centroid"]["cue-conflict"]["shape_bias"],
                    al_bg["nearest_centroid"]["cue-conflict"]["shape_bias"] + 0.5,
                )
                self.assertGreater(
                    al_b["rsa"]["cross_source"]["shape_minus_texture"],
                    al_bg["rsa"]["cross_source"]["shape_minus_texture"] + 0.5,
                )

            summary_text = summary_path.read_text(encoding="utf-8")
            self.assertIn("Spatial Region Probing", summary_text)
            self.assertIn("AligNet − UnAligNet Layerwise Deltas", summary_text)

            from human_alignment.geirhos_mechanistic_vis import (
                plot_layer_progression,
                plot_region_progression,
            )

            fig_dir = out_dir / "figures"
            layer_png = plot_layer_progression(report, fig_dir / "layers.png")
            region_png = plot_region_progression(report, fig_dir / "regions.png")
            for png in (layer_png, region_png):
                self.assertTrue(png.is_file())
                self.assertGreater(png.stat().st_size, 10_000)
                with Image.open(png) as rendered:
                    self.assertEqual(rendered.format, "PNG")


if __name__ == "__main__":
    unittest.main()
