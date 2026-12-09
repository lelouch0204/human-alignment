"""Offline CPU unit tests for Geirhos subspace, paired tracking, and zero-training fixes."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from human_alignment.geirhos_subspace import (
    DEFAULT_ABTT_KS,
    DEFAULT_LAMBDAS,
    DEFAULT_ZCA_EPS,
    analyze_subspace_geometry,
    apply_abtt,
    apply_zca,
    compute_principal_angles,
    cross_validated_cue_conflict_probe,
    fit_abtt,
    fit_zca,
    orthonormal_centered_subspace,
    participation_ratio,
    partition_categories_into_folds,
    run_subspace_analysis,
)
import numpy as np

from human_alignment.geirhos import (
    fit_nearest_centroid,
    l2_normalize,
    predict_nearest_centroid,
)
from human_alignment.geirhos_prepare import CATEGORIES, CORE_DATASETS, sha256_file
from human_alignment.models import FAMILIES, VARIANTS, checkpoint_name


class TestSubspaceGeometry(unittest.TestCase):
    def test_orthonormal_centered_subspace_shift_invariance_and_rank(self) -> None:
        rng = np.random.default_rng(7)
        w = rng.normal(size=(32, 16))
        shift = rng.normal(size=(32, 1))
        q1 = orthonormal_centered_subspace(w)
        q2 = orthonormal_centered_subspace(w + shift)

        self.assertEqual(q1.shape, (32, 15))
        self.assertTrue(np.allclose(q1.T @ q1, np.eye(15), atol=1e-10))
        angles = compute_principal_angles(q1, q2)
        self.assertAlmostEqual(angles["mean_principal_angle_deg"], 0.0, places=6)
        self.assertAlmostEqual(angles["mean_cos2_overlap"], 1.0, places=6)

    def test_principal_angles_orthogonal_and_tilted(self) -> None:
        d = 20
        eye = np.eye(d)
        q_a = eye[:, :4]
        q_b_orth = eye[:, 4:8]
        orth = compute_principal_angles(q_a, q_b_orth)
        self.assertAlmostEqual(orth["mean_principal_angle_deg"], 90.0, places=6)
        self.assertAlmostEqual(orth["mean_cos2_overlap"], 0.0, places=6)

        # Tilt the first axis by 30 degrees into axis 4, keep axes 1..3 orthogonal to q_b.
        theta = np.deg2rad(30.0)
        q_b_tilt = np.zeros((d, 4), dtype=np.float64)
        q_b_tilt[:, 0] = np.cos(theta) * eye[:, 0] + np.sin(theta) * eye[:, 4]
        q_b_tilt[:, 1:] = eye[:, 5:8]
        tilted = compute_principal_angles(q_a, q_b_tilt)
        self.assertAlmostEqual(tilted["min_principal_angle_deg"], 30.0, places=6)
        self.assertAlmostEqual(tilted["max_principal_angle_deg"], 90.0, places=6)
        self.assertAlmostEqual(tilted["mean_cos2_overlap"], (np.cos(theta) ** 2) / 4.0, places=6)

    def test_participation_ratio_isotropic_and_scale_invariant(self) -> None:
        # Construct N=20 samples with exact equal variance across k=5 orthonormal directions.
        k = 5
        q, _ = np.linalg.qr(np.random.default_rng(11).normal(size=(20, k)))
        q = q - q.mean(axis=0, keepdims=True)
        # Orthonormalize columns after centering so non-zero singular values are equal.
        u, _, _ = np.linalg.svd(q, full_matrices=False)
        x_iso = u[:, :k]
        pr = participation_ratio(x_iso)
        self.assertAlmostEqual(pr, float(k), places=5)
        self.assertAlmostEqual(participation_ratio(7.5 * x_iso), pr, places=6)


class TestHeldOutCueConflictCV(unittest.TestCase):
    def test_partition_categories_into_folds(self) -> None:
        folds = partition_categories_into_folds(16, n_folds=4, seed=2026)
        self.assertEqual(len(folds), 4)
        self.assertEqual([len(f) for f in folds], [4, 4, 4, 4])
        merged = sorted(int(x) for f in folds for x in f)
        self.assertEqual(merged, list(range(16)))

    def test_held_out_shape_and_texture_decoding_orthogonal_subspaces(self) -> None:
        rng = np.random.default_rng(42)
        n_classes = 16
        d = 48
        orth, _ = np.linalg.qr(rng.normal(size=(d, 32)))
        u_shape = orth[:, :16].T  # (16, 48)
        u_tex = orth[:, 16:32].T  # (16, 48)

        xs, ys, yt = [], [], []
        for s in range(n_classes):
            for t in range(n_classes):
                if s == t:
                    continue
                for _ in range(2):
                    xs.append(u_shape[s] + 0.8 * u_tex[t] + 0.05 * rng.normal(size=d))
                    ys.append(s)
                    yt.append(t)

        x_conf = np.asarray(xs, dtype=np.float64)
        y_shape = np.asarray(ys, dtype=np.int64)
        y_tex = np.asarray(yt, dtype=np.int64)

        shape_cv = cross_validated_cue_conflict_probe(
            x_conf, y_shape, y_tex, n_classes=n_classes, l2_alpha=1.0, n_folds=4, seed=2026
        )
        tex_cv = cross_validated_cue_conflict_probe(
            x_conf, y_tex, y_shape, n_classes=n_classes, l2_alpha=1.0, n_folds=4, seed=2026
        )
        self.assertGreater(shape_cv["micro_acc"], 0.95)
        self.assertGreater(tex_cv["micro_acc"], 0.95)

        geom = analyze_subspace_geometry(
            x_clean=x_conf[:100],
            x_conf=x_conf,
            y_shape=y_shape,
            y_tex=y_tex,
            n_classes=n_classes,
            l2_alpha=1.0,
        )
        self.assertGreater(geom["subspace_angles"]["mean_principal_angle_deg"], 80.0)
        self.assertLess(geom["subspace_angles"]["mean_cos2_overlap"], 0.05)


class TestABTTAndZCA(unittest.TestCase):
    def test_abtt_removes_dominant_nuisance_pcs(self) -> None:
        rng = np.random.default_rng(123)
        n_classes = 8
        d = 24
        orth, _ = np.linalg.qr(rng.normal(size=(d, n_classes + 2)))
        nuisance = orth[:, :2]  # (24, 2)
        class_axes = orth[:, 2:].T  # (8, 24)

        n_per = 10
        x_train = []
        y_train = []
        for c in range(n_classes):
            for _ in range(n_per):
                spike = rng.normal(scale=25.0, size=2) @ nuisance.T
                x_train.append(spike + class_axes[c] + 0.05 * rng.normal(size=d))
                y_train.append(c)
        x_train_arr = np.asarray(x_train, dtype=np.float64)
        y_train_arr = np.asarray(y_train, dtype=np.int64)

        mu0, v0 = fit_abtt(x_train_arr, k=0)
        x_k0 = apply_abtt(x_train_arr, mu0, v0)
        self.assertTrue(np.allclose(np.linalg.norm(x_k0, axis=1), 1.0, atol=1e-8))
        c_k0 = fit_nearest_centroid(x_k0, y_train_arr, n_classes)
        acc_k0 = float(np.mean(predict_nearest_centroid(x_k0, c_k0) == y_train_arr))

        mu2, v2 = fit_abtt(x_train_arr, k=2)
        x_k2 = apply_abtt(x_train_arr, mu2, v2)
        self.assertTrue(np.allclose(np.linalg.norm(x_k2, axis=1), 1.0, atol=1e-8))
        # Check centered data had its top-2 PCs projected out before normalization.
        xc_proj = ((x_train_arr - mu2) - ((x_train_arr - mu2) @ v2) @ v2.T) @ v2
        self.assertTrue(np.allclose(xc_proj, 0.0, atol=1e-10))

        c_k2 = fit_nearest_centroid(x_k2, y_train_arr, n_classes)
        acc_k2 = float(np.mean(predict_nearest_centroid(x_k2, c_k2) == y_train_arr))
        self.assertLess(acc_k0, 0.5)
        self.assertGreater(acc_k2, 0.95)

    def test_zca_recovers_anisotropic_signal(self) -> None:
        rng = np.random.default_rng(99)
        n_classes = 4
        d = 12
        # Large noise on dims 0..3, clean class separation on dims 4..7 (small amplitude).
        x_list, y_list = [], []
        for c in range(n_classes):
            for _ in range(30):
                vec = np.zeros(d, dtype=np.float64)
                vec[:4] = rng.normal(scale=12.0, size=4)
                vec[4 + c] = 0.8
                vec[4:] += rng.normal(scale=0.05, size=d - 4)
                x_list.append(vec)
                y_list.append(c)
        x = np.asarray(x_list, dtype=np.float64)
        y = np.asarray(y_list, dtype=np.int64)

        raw_c = fit_nearest_centroid(x, y, n_classes)
        raw_acc = float(np.mean(predict_nearest_centroid(x, raw_c) == y))

        mu, vt, inv_sqrt = fit_zca(x, eps=0.01)
        xw = apply_zca(x, mu, vt, inv_sqrt)
        self.assertTrue(np.allclose(np.linalg.norm(xw, axis=1), 1.0, atol=1e-8))
        zca_c = fit_nearest_centroid(xw, y, n_classes)
        zca_acc = float(np.mean(predict_nearest_centroid(xw, zca_c) == y))

        self.assertLess(raw_acc, 0.65)
        self.assertGreater(zca_acc, 0.95)


class TestEndToEndSubspacePipeline(unittest.TestCase):
    def test_end_to_end_subspace_execution(self) -> None:
        rng = np.random.default_rng(2026)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            geirhos_out = root / "geirhos"
            emb_dir = geirhos_out / "embeddings"
            sub_out = root / "subspace"
            emb_dir.mkdir(parents=True)

            images = []
            human_csvs: dict[str, list[str]] = {}

            def _make_img(rel_path: str, payload: str) -> tuple[str, str]:
                p = data_dir / rel_path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload.encode("utf-8"))
                return rel_path, sha256_file(p)

            # 6 clean images per category -> 96 clean images (enough for 5-fold CV).
            for cat in CATEGORIES:
                for k in range(6):
                    rel, h = _make_img(f"clean/{cat}/clean_{cat}_{k}.png", f"clean-{cat}-{k}")
                    images.append(
                        {
                            "image_id": f"clean:{cat}_{k}",
                            "dataset": "clean",
                            "filename": f"clean_{cat}_{k}.png",
                            "rel_path": rel,
                            "sha256": h,
                            "category": cat,
                            "imagenet_class_idx": 1,
                            "v2_split": "matched-frequency",
                            "source_id": f"clean_{cat}_{k}",
                        }
                    )

            # Cue-conflict: 16 congruent + 80 incongruent (5 distinct textures per shape) sharing source_id with silhouette & edge.
            cc_files: list[tuple[str, str]] = []
            for c_idx, sc in enumerate(CATEGORIES):
                tc_same = sc
                rel0, h0 = _make_img(f"mvh/cue-conflict/{sc}1-{tc_same}2.png", f"cc-cong-{sc}")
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

                for offset in range(1, 9):
                    tc = CATEGORIES[(c_idx + offset) % len(CATEGORIES)]
                    src_num = 1 if offset <= 4 else 2
                    fname = f"{sc}{src_num}-{tc}{offset}.png"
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
                            "shape_source_id": f"{sc}{src_num}",
                            "texture_source_id": f"{tc}{offset}",
                            "source_id": f"{sc}{src_num}",
                            "is_congruent": False,
                        }
                    )
                    cc_files.append((fname, sc))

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

            for ds in CORE_DATASETS:
                human_csvs[ds] = []
                file_list = cc_files if ds == "cue-conflict" else std_files[ds]
                rel_csv = f"human/{ds}/{ds}_subject-01_session_1.csv"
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
                                "subj": "subject-01",
                                "session": 1,
                                "trial": t_idx,
                                "rt": 0.8,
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
                "categories": list(CATEGORIES),
                "human_csvs": human_csvs,
                "images": images,
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            manifest_sha = sha256_file(manifest_path)
            image_ids = [r["image_id"] for r in images]

            n_classes = len(CATEGORIES)
            cat_to_idx = {c: i for i, c in enumerate(CATEGORIES)}
            d = 48
            orth, _ = np.linalg.qr(rng.normal(size=(d, n_classes * 2 + 1)))
            shape_basis = orth[:, :n_classes].T
            tex_basis = orth[:, n_classes : 2 * n_classes].T
            spike_dir = orth[:, 2 * n_classes]

            for fam in FAMILIES:
                for var in VARIANTS:
                    pre = np.zeros((len(images), d), dtype=np.float32)
                    for i, row in enumerate(images):
                        s_idx = cat_to_idx[row["category"]]
                        s_vec = shape_basis[s_idx]
                        if row["dataset"] == "cue-conflict" and not row["is_congruent"]:
                            t_vec = tex_basis[cat_to_idx[row["texture_category"]]]
                            if var == "alignet":
                                vec = 0.85 * s_vec + 0.45 * t_vec
                            elif var == "unalignet":
                                vec = 0.15 * s_vec + 0.85 * t_vec
                            else:
                                vec = 0.45 * s_vec + 0.55 * t_vec
                        elif row["dataset"] == "silhouette" and var == "unalignet":
                            # Force UnAligNet to miss silhouette so AligNet produces W->R flips.
                            wrong_idx = (s_idx + 1) % n_classes
                            vec = shape_basis[wrong_idx]
                        elif row["dataset"] in ("silhouette", "edge"):
                            vec = s_vec
                        else:
                            t_same = tex_basis[s_idx]
                            vec = s_vec + t_same + (2.0 * spike_dir if var == "base" else 0.0)
                        pre[i] = (vec + 0.03 * rng.normal(size=d)).astype(np.float32)

                    np.savez(
                        emb_dir / f"{checkpoint_name(fam, var)}.npz",
                        manifest_sha256=np.asarray(manifest_sha),
                        image_ids=np.asarray(image_ids),
                        pre_logits=pre,
                        triplet_logits=pre,
                    )

            report = run_subspace_analysis(
                manifest_path=manifest_path,
                geirhos_out=geirhos_out,
                out_dir=sub_out,
                representations=("pre_logits",),
                seed=2026,
            )

            self.assertTrue((sub_out / "report.json").is_file())
            self.assertTrue((sub_out / "summary.md").is_file())

            rep = report["representations"]["pre_logits"]
            for fam in FAMILIES:
                # Analysis A: shape & texture subspaces are separated and decodable.
                geom_al = rep["analysis_a"][fam]["alignet"]
                self.assertGreater(geom_al["shape_decoding"]["micro_acc"], 0.8)
                self.assertEqual(geom_al["subspace_angles"]["rank_shape"], 15)
                self.assertEqual(geom_al["subspace_angles"]["rank_texture"], 15)
                self.assertGreater(geom_al["subspace_angles"]["mean_principal_angle_deg"], 50.0)

                # Analysis B: UnAligNet -> AligNet flips wrong->right on silhouette also flip to shape on cue-conflict.
                flips = rep["analysis_b"]["families"][fam]["nearest_centroid"]["unalignet_to_alignet_flips"]["silhouette"]
                wr = flips["wrong_to_right"]
                self.assertGreater(wr["n_objects"], 20)
                self.assertGreater(wr["delta_shape_rate"], 0.5)
                self.assertGreater(wr["flip_to_shape_given_un_nonshape"], 0.8)

                # Analysis C1: lambda=0.0 matches Base baseline identically.
                for readout in ("nearest_centroid", "linear_probe"):
                    base_m = rep["baselines"][fam]["base"][readout]
                    lam0_m = rep["analysis_c"]["distillation_tax_subtraction"][fam][readout]["0"]
                    self.assertAlmostEqual(
                        lam0_m["clean_cv"]["macro_acc"], base_m["clean_cv"]["macro_acc"], places=8
                    )
                    self.assertAlmostEqual(
                        lam0_m["cue-conflict"]["shape_bias"], base_m["cue-conflict"]["shape_bias"], places=8
                    )

                # Analysis C2: keys for all ABTT k and ZCA eps exist.
                c2_base = rep["analysis_c"]["abtt_and_zca"][fam]["base"]
                self.assertEqual(set(c2_base["all_but_the_top"].keys()), {str(k) for k in DEFAULT_ABTT_KS})
                self.assertEqual(set(c2_base["zca"].keys()), {f"{e:g}" for e in DEFAULT_ZCA_EPS})


if __name__ == "__main__":
    unittest.main()
