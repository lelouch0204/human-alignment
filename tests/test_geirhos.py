"""Offline CPU unit tests for the Geirhos model-vs-human core pipeline."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import io
import tarfile
import tempfile
import unittest

import numpy as np

from human_alignment.geirhos import (
    _multinomial_logreg_loss_and_grad,
    binary_error_consistency,
    cmd_analyze,
    compute_cue_conflict_rsa,
    fit_multinomial_logreg,
    fit_nearest_centroid,
    l2_normalize,
    multiclass_cohens_kappa,
    predict_multinomial_logreg,
    predict_nearest_centroid,
    spearman_corr,
)
from human_alignment.geirhos_prepare import (
    CATEGORIES,
    CORE_DATASETS,
    extract_imagenet_v2_subset,
    extract_stimulus_filename,
    infer_category_from_path,
    parse_cue_conflict_filename,
    select_balanced_clean_images,
    sha256_file,
)
from human_alignment.models import FAMILIES, VARIANTS, checkpoint_name


class TestGeirhosPrepareHelpers(unittest.TestCase):
    def test_parse_cue_conflict_filename(self) -> None:
        conflict = parse_cue_conflict_filename("bird3-clock12.png")
        self.assertEqual(conflict["shape_category"], "bird")
        self.assertEqual(conflict["texture_category"], "clock")
        self.assertEqual(conflict["shape_source_id"], "bird3")
        self.assertEqual(conflict["texture_source_id"], "clock12")
        self.assertFalse(conflict["is_congruent"])

        congruent = parse_cue_conflict_filename("dog1-dog4.png")
        self.assertTrue(congruent["is_congruent"])
        self.assertEqual(congruent["shape_source_id"], "dog1")
        self.assertEqual(congruent["texture_source_id"], "dog4")

        with self.assertRaises(ValueError):
            parse_cue_conflict_filename("invalid_name.png")
        with self.assertRaises(ValueError):
            parse_cue_conflict_filename("zebra1-cat2.png")

    def test_extract_stimulus_filename(self) -> None:
        self.assertEqual(
            extract_stimulus_filename("0001_s5n_s01_0_bird_00_bird3-bird2.png"),
            "bird3-bird2.png",
        )
        self.assertEqual(
            extract_stimulus_filename("0001_sif_s01_0_boat_00_boat5.png"),
            "boat5.png",
        )
        self.assertEqual(
            extract_stimulus_filename("0001_edg_s01_0_oven_00_oven10.png"),
            "oven10.png",
        )
        self.assertEqual(
            extract_stimulus_filename("0001_ske_s01_0_boat_00_boat-0068-sketch-23.png"),
            "boat-0068-sketch-23.png",
        )
        self.assertEqual(
            extract_stimulus_filename("0001_ske_dnn_0_airplane_00_airplane-0001-sketch-0.png"),
            "airplane-0001-sketch-0.png",
        )
        self.assertEqual(extract_stimulus_filename("plain.png"), "plain.png")

    def test_infer_category_from_path_sketch_dnn_prefix(self) -> None:
        sketch_path = Path("mvh/sketch/dnn/session-1/0001_ske_dnn_0_airplane_00_airplane-0001-sketch-0.png")
        self.assertEqual(infer_category_from_path(sketch_path), "airplane")
        self.assertEqual(
            extract_stimulus_filename(sketch_path.name),
            extract_stimulus_filename("0042_ske_s01_0_airplane_00_airplane-0001-sketch-0.png"),
        )

    def test_select_balanced_clean_images(self) -> None:
        records_by_cat: dict[str, list[dict]] = {}
        for c_idx, cat in enumerate(CATEGORIES):
            recs = []
            # Two synsets with uneven counts + one duplicate sha256 across items.
            for k in range(4):
                recs.append(
                    {
                        "category": cat,
                        "imagenet_class_idx": 100 + c_idx * 2,
                        "v2_split": "matched-frequency",
                        "rel_path": f"clean/{cat}/a_{k}.jpg",
                        "sha256": f"hash_{cat}_a_{k}",
                    }
                )
            recs.append(
                {
                    "category": cat,
                    "imagenet_class_idx": 101 + c_idx * 2,
                    "v2_split": "top-images",
                    "rel_path": f"clean/{cat}/b_0.jpg",
                    "sha256": f"hash_{cat}_b_0",
                }
            )
            recs.append(
                {
                    "category": cat,
                    "imagenet_class_idx": 101 + c_idx * 2,
                    "v2_split": "top-images",
                    "rel_path": f"clean/{cat}/dup.jpg",
                    "sha256": f"hash_{cat}_a_0",
                }
            )
            records_by_cat[cat] = recs

        sel1 = select_balanced_clean_images(records_by_cat, max_per_class=3, seed=2026)
        sel2 = select_balanced_clean_images(records_by_cat, max_per_class=3, seed=2026)
        self.assertEqual(sel1, sel2)
        self.assertEqual(len(sel1), 3 * len(CATEGORIES))
        self.assertEqual(len({r["sha256"] for r in sel1}), len(sel1))
        # Round-robin across the two synsets ensures both synsets appear in each category.
        for cat in CATEGORIES:
            cat_idxs = {r["imagenet_class_idx"] for r in sel1 if r["category"] == cat}
            self.assertEqual(len(cat_idxs), 2)

    def test_extract_imagenet_v2_subset_uncompressed_tar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "fake.tar.gz"
            with tarfile.open(archive, "w") as bundle:
                for member_name, data in (
                    ("v2/404/plane.jpeg", b"plane-bytes"),
                    ("v2/999/other.jpeg", b"ignore-bytes"),
                ):
                    info = tarfile.TarInfo(name=member_name)
                    info.size = len(data)
                    bundle.addfile(info, io.BytesIO(data))

            recs = extract_imagenet_v2_subset(archive, "matched-frequency", root / "out", {404: "airplane"})
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["category"], "airplane")
            self.assertEqual(recs[0]["imagenet_class_idx"], 404)
            self.assertTrue((root / "out" / "airplane" / "matched-frequency_404_plane.jpeg").is_file())


class TestGeirhosMathAndMetrics(unittest.TestCase):
    def test_spearman_corr(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(spearman_corr(a, a * 2.0), 1.0, places=6)
        self.assertAlmostEqual(spearman_corr(a, -a), -1.0, places=6)
        tied_a = np.array([1.0, 2.0, 2.0, 4.0, np.nan])
        tied_b = np.array([10.0, 20.0, 20.0, 40.0, 50.0])
        self.assertAlmostEqual(spearman_corr(tied_a, tied_b), 1.0, places=6)
        self.assertTrue(np.isnan(spearman_corr(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0]))))
        self.assertTrue(np.isnan(spearman_corr(np.array([1.0, 2.0]), np.array([1.0, 2.0]))))

    def test_error_consistency_and_multiclass_kappa(self) -> None:
        a = np.array([True, True, False, False, True, False])
        self.assertAlmostEqual(binary_error_consistency(a, a), 1.0, places=6)
        self.assertTrue(np.isnan(binary_error_consistency(np.ones(4, dtype=bool), np.ones(4, dtype=bool))))

        pa = np.array([0, 1, 2, 0, 1, 2])
        self.assertAlmostEqual(multiclass_cohens_kappa(pa, pa, 3), 1.0, places=6)
        pb = np.array([0, 2, 0, 1, 2, 1])
        # Chance agreement = 1/3, observed = 1/6 -> kappa = (1/6 - 1/3) / (2/3) = -0.25
        self.assertAlmostEqual(multiclass_cohens_kappa(pa, pb, 3), -0.25, places=6)

    def test_compute_cue_conflict_rsa(self) -> None:
        # 4 conflict trials across 2 shape categories x 2 texture categories, disjoint sources.
        shape_cats = ["bird", "bird", "dog", "dog"]
        tex_cats = ["car", "oven", "car", "oven"]
        shape_srcs = ["bird1", "bird2", "dog1", "dog2"]
        tex_srcs = ["car1", "oven1", "car2", "oven2"]
        # Pure shape-aligned embeddings.
        emb_shape = np.array(
            [
                [1.0, 0.1, 0.0, 0.0],
                [1.0, -0.1, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.1],
                [0.0, 0.0, 1.0, -0.1],
            ]
        )
        rsa_s = compute_cue_conflict_rsa(
            emb_shape, shape_cats, tex_cats, shape_srcs, tex_srcs, None, CATEGORIES
        )
        self.assertGreater(rsa_s["cross_source"]["shape_minus_texture"], 0.8)
        self.assertAlmostEqual(rsa_s["cross_source"]["shape_effect"], rsa_s["all_pairs"]["shape_effect"], places=6)

        # Pure texture-aligned embeddings.
        emb_tex = np.array(
            [
                [1.0, 0.1, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.1],
                [1.0, -0.1, 0.0, 0.0],
                [0.0, 0.0, 1.0, -0.1],
            ]
        )
        rsa_t = compute_cue_conflict_rsa(
            emb_tex, shape_cats, tex_cats, shape_srcs, tex_srcs, None, CATEGORIES
        )
        self.assertLess(rsa_t["cross_source"]["shape_minus_texture"], -0.8)

    def test_logreg_gradient_and_convergence(self) -> None:
        rng = np.random.default_rng(7)
        n_classes = 4
        d = 12
        # Imbalanced counts per class to verify class-balanced weighting path.
        y = np.array([0] * 12 + [1] * 8 + [2] * 6 + [3] * 10, dtype=np.int64)
        centers = rng.normal(size=(n_classes, d)) * 3.0
        x = centers[y] + 0.25 * rng.normal(size=(len(y), d))
        x_unit = l2_normalize(x)
        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        weights = 1.0 / (n_classes * counts[y])

        params = rng.normal(scale=0.1, size=d * n_classes + n_classes)
        loss, grad = _multinomial_logreg_loss_and_grad(params, x_unit, y, weights, n_classes, l2_alpha=0.1)

        # Central finite-difference check.
        eps = 1e-6
        fd_grad = np.zeros_like(grad)
        for i in range(len(params)):
            p_plus = params.copy()
            p_minus = params.copy()
            p_plus[i] += eps
            p_minus[i] -= eps
            l_plus, _ = _multinomial_logreg_loss_and_grad(p_plus, x_unit, y, weights, n_classes, l2_alpha=0.1)
            l_minus, _ = _multinomial_logreg_loss_and_grad(p_minus, x_unit, y, weights, n_classes, l2_alpha=0.1)
            fd_grad[i] = (l_plus - l_minus) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(grad - fd_grad))), 1e-6)

        w, b = fit_multinomial_logreg(x, y, n_classes, l2_alpha=1e-2)
        final_params = np.concatenate([w.ravel(), b])
        _, final_grad = _multinomial_logreg_loss_and_grad(final_params, x_unit, y, weights, n_classes, l2_alpha=1e-2)
        self.assertLess(float(np.max(np.abs(final_grad))), 1e-4)

        preds = predict_multinomial_logreg(x, w, b)
        self.assertGreater(float(np.mean(preds == y)), 0.95)

        centroids = fit_nearest_centroid(x, y, n_classes)
        c_preds = predict_nearest_centroid(x, centroids)
        self.assertGreater(float(np.mean(c_preds == y)), 0.95)


class TestGeirhosEndToEndAnalyze(unittest.TestCase):
    def test_end_to_end_analyze_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            emb_dir = root / "out" / "embeddings"
            data_dir.mkdir(parents=True)
            emb_dir.mkdir(parents=True)

            images = []
            human_csvs = {}
            rng = np.random.default_rng(2026)

            def _make_img(rel: str, payload: str) -> tuple[str, str]:
                p = data_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload.encode("utf-8"))
                return rel, sha256_file(p)

            # 6 clean images per category (to allow 5-fold CV).
            for c_idx, cat in enumerate(CATEGORIES):
                for k in range(6):
                    rel, h = _make_img(f"clean/{cat}/v2_{k}.jpg", f"clean-{cat}-{k}")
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

            # cue-conflict: 1 congruent + 2 conflict per shape category (48 total).
            cc_files = []
            for c_idx, sc in enumerate(CATEGORIES):
                tc_same = sc
                rel0, h0 = _make_img(f"mvh/cue-conflict/{sc}1-{tc_same}2.png", f"cc-{sc}-cong")
                images.append(
                    {
                        "image_id": f"cue-conflict:{sc}1-{tc_same}2",
                        "dataset": "cue-conflict",
                        "filename": f"{sc}1-{tc_same}2.png",
                        "rel_path": rel0,
                        "sha256": h0,
                        "category": sc,
                        "shape_category": sc,
                        "texture_category": tc_same,
                        "shape_source_id": f"{sc}1",
                        "texture_source_id": f"{tc_same}2",
                        "source_id": f"{sc}1",
                        "is_congruent": True,
                    }
                )
                cc_files.append((f"{sc}1-{tc_same}2.png", sc))

                for m in (1, 2):
                    tc = CATEGORIES[(c_idx + m) % len(CATEGORIES)]
                    fname = f"{sc}{m}-{tc}{m}.png"
                    rel, h = _make_img(f"mvh/cue-conflict/{fname}", f"cc-{fname}")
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

            # silhouette, edge, sketch: 2 images per category each.
            std_files: dict[str, list[tuple[str, str]]] = {}
            for ds in ("silhouette", "edge", "sketch"):
                std_files[ds] = []
                for cat in CATEGORIES:
                    for m in (1, 2):
                        fname = f"{cat}{m}.png"
                        rel, h = _make_img(f"mvh/{ds}/{cat}/{fname}", f"{ds}-{fname}")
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

            # Human CSVs (2 synthetic subjects per dataset, including one 'na' trial).
            for ds in CORE_DATASETS:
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
                            resp = "na" if (s_idx == 1 and t_idx == 1) else gt_cat
                            writer.writerow(
                                {
                                    "subj": f"subject-{s_idx:02d}",
                                    "session": 1,
                                    "trial": t_idx,
                                    "rt": 0.9,
                                    "object_response": resp,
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
                "summary": {"dataset_counts": {"clean": 96, "cue-conflict": 48, "silhouette": 32, "edge": 32, "sketch": 32}},
                "human_csvs": human_csvs,
                "images": images,
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            manifest_sha = sha256_file(manifest_path)
            image_ids = [r["image_id"] for r in images]

            # Build 6 synthetic NPZs where alignet follows shape and unalignet follows texture on cue-conflict.
            n_classes = len(CATEGORIES)
            cat_to_idx = {c: i for i, c in enumerate(CATEGORIES)}
            d = 24
            basis = np.linalg.qr(rng.normal(size=(d, n_classes)))[0].T  # (16, 24) orthonormal class axes

            for fam in FAMILIES:
                for var in VARIANTS:
                    pre = np.zeros((len(images), d), dtype=np.float32)
                    for i, row in enumerate(images):
                        s_vec = basis[cat_to_idx[row["category"]]]
                        if row["dataset"] == "cue-conflict" and not row["is_congruent"]:
                            t_vec = basis[cat_to_idx[row["texture_category"]]]
                            if var == "alignet":
                                vec = 0.9 * s_vec + 0.1 * t_vec
                            else:
                                vec = 0.15 * s_vec + 0.85 * t_vec
                        else:
                            vec = s_vec
                        pre[i] = (vec + 0.05 * rng.normal(size=d)).astype(np.float32)
                    tri = np.concatenate([pre, pre[:, :8]], axis=1).astype(np.float32)
                    np.savez(
                        emb_dir / f"{checkpoint_name(fam, var)}.npz",
                        manifest_sha256=np.asarray(manifest_sha),
                        image_ids=np.asarray(image_ids),
                        pre_logits=pre,
                        triplet_logits=tri,
                    )

            cmd_analyze(
                argparse.Namespace(
                    manifest=manifest_path,
                    out=root / "out",
                    representations=["pre_logits"],
                    n_boot=25,
                    seed=2026,
                )
            )

            report_path = root / "out" / "analysis" / "report_pre_logits.json"
            summary_path = root / "out" / "analysis" / "summary_pre_logits.md"
            preds_path = root / "out" / "analysis" / "predictions_pre_logits.csv"
            self.assertTrue(report_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertTrue(preds_path.is_file())

            report = json.loads(report_path.read_text(encoding="utf-8"))
            for fam in FAMILIES:
                fam_res = report["families"][fam]
                self.assertGreater(fam_res["models"]["alignet"]["rsa"]["cross_source"]["shape_minus_texture"], 0.4)
                self.assertLess(fam_res["models"]["unalignet"]["rsa"]["cross_source"]["shape_minus_texture"], -0.4)
                for readout in ("nearest_centroid", "linear_probe"):
                    sb_diff = fam_res["contrasts"][readout]["alignet_minus_unalignet"]["cue-conflict"]["shape_bias"]
                    self.assertGreater(sb_diff["diff"], 0.5)
                    self.assertGreater(sb_diff["ci_low"], 0.0)


if __name__ == "__main__":
    unittest.main()
