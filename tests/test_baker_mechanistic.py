"""Offline CPU unit tests for Baker mechanistic probing (Studies 1, 3, and 5)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from human_alignment.baker import CONDITIONS
from human_alignment.baker_mechanistic import (
    BAKER_ABTT_KS,
    BAKER_ZCA_EPS,
    FIT_SOURCES,
    REPRESENTATIONS,
    cmd_analyze,
    cmd_extract,
    cmd_plot,
)
from human_alignment.baker_prepare import CATEGORIES
from human_alignment.clean_recognition import digest
from human_alignment.geirhos_mechanistic import LAYERS
from human_alignment.geirhos_subspace import DEFAULT_LAMBDAS
from human_alignment.models import FAMILIES, VARIANTS, checkpoint_name


class TestBakerMechanistic(unittest.TestCase):
    def test_no_tensorflow_top_level_import(self) -> None:
        self.assertNotIn("tensorflow", sys.modules)

    def test_end_to_end_analyze_plot_and_extract_cache_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baker_data = root / "baker_data"
            clean_data = root / "clean_data"
            clean_emb_dir = root / "clean_embeddings"
            out_dir = root / "baker_mech_out"
            emb_dir = out_dir / "embeddings"
            baker_data.mkdir(parents=True)
            clean_data.mkdir(parents=True)
            clean_emb_dir.mkdir(parents=True)
            emb_dir.mkdir(parents=True)

            def _write_bytes(base: Path, rel: str, payload: bytes) -> tuple[str, str]:
                p = base / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload)
                return rel, digest(p)

            # 1) Synthetic Baker manifest: 9 categories x (6 reference + 8 test sources x 3 conditions) = 270 images.
            baker_rows: list[dict] = []
            for cat in CATEGORIES:
                for r_idx in range(6):
                    src = f"{cat}_ref_{r_idx}"
                    rel, h = _write_bytes(baker_data, f"images/{src}-reference.png", f"baker-{src}".encode())
                    baker_rows.append(
                        {
                            "image_id": f"{src}-reference",
                            "source_id": src,
                            "category": cat,
                            "split": "reference",
                            "condition": "reference",
                            "path": rel,
                            "sha256": h,
                            "provenance": "synthetic",
                        }
                    )
                for t_idx in range(8):
                    src = f"{cat}_test_{t_idx}"
                    for cond in CONDITIONS:
                        rel, h = _write_bytes(
                            baker_data, f"images/{src}-{cond}.png", f"baker-{src}-{cond}".encode()
                        )
                        baker_rows.append(
                            {
                                "image_id": f"{src}-{cond}",
                                "source_id": src,
                                "category": cat,
                                "split": "test",
                                "condition": cond,
                                "path": rel,
                                "sha256": h,
                                "provenance": "synthetic",
                            }
                        )

            baker_manifest_path = baker_data / "manifest_final_audited.json"
            baker_manifest = {
                "schema_version": 1,
                "dataset_provenance": "synthetic baker provenance",
                "source_audit": "synthetic disjoint sources",
                "manipulation_protocol": "synthetic intact/global/local",
                "images": baker_rows,
            }
            baker_manifest_path.write_text(json.dumps(baker_manifest), encoding="utf-8")
            baker_manifest_sha = digest(baker_manifest_path)
            baker_image_ids = [r["image_id"] for r in baker_rows]

            # 2) Synthetic Geirhos clean manifest (9 categories x 4 clean images = 36).
            clean_rows: list[dict] = []
            for cat in CATEGORIES:
                for k in range(4):
                    img_id = f"clean:{cat}_{k}"
                    rel, h = _write_bytes(clean_data, f"clean/{cat}/{k}.jpg", f"clean-{cat}-{k}".encode())
                    clean_rows.append(
                        {
                            "image_id": img_id,
                            "dataset": "clean",
                            "category": cat,
                            "rel_path": rel,
                            "sha256": h,
                        }
                    )
            clean_manifest_path = clean_data / "manifest.json"
            clean_manifest_path.write_text(
                json.dumps({"schema_version": 1, "images": clean_rows}), encoding="utf-8"
            )
            clean_manifest_sha = digest(clean_manifest_path)
            clean_image_ids = [r["image_id"] for r in clean_rows]

            # 3) Synthetic embeddings (D=32, orthogonal 9-class basis + condition shift vectors).
            rng = np.random.default_rng(2026)
            d_pre = 32
            d_tri = 24
            basis_pre = np.linalg.qr(rng.normal(size=(d_pre, len(CATEGORIES) + 2)))[0].T
            basis_tri = np.linalg.qr(rng.normal(size=(d_tri, len(CATEGORIES) + 2)))[0].T
            cat_to_idx = {c: i for i, c in enumerate(CATEGORIES)}

            def _make_baker_arr(
                basis: np.ndarray,
                dim: int,
                local_noise: float,
                global_shift_scale: float,
                local_shift_scale: float,
            ) -> np.ndarray:
                cat_basis = basis[: len(CATEGORIES)]
                global_dir = basis[len(CATEGORIES)]
                local_dir = basis[len(CATEGORIES) + 1]
                arr = np.zeros((len(baker_rows), dim), dtype=np.float32)
                for i, row in enumerate(baker_rows):
                    c_vec = cat_basis[cat_to_idx[row["category"]]]
                    cond = row["condition"]
                    if cond == "global_disrupted":
                        vec = (1.0 - 0.35 * global_shift_scale) * c_vec + global_shift_scale * global_dir
                    elif cond == "local_disrupted":
                        vec = (1.0 - 0.4 * local_shift_scale) * c_vec + local_shift_scale * local_dir
                        vec = vec + local_noise * rng.normal(size=dim)
                    else:
                        vec = c_vec
                    arr[i] = (vec + 0.08 * rng.normal(size=dim)).astype(np.float32)
                return arr

            def _make_clean_arr(basis: np.ndarray, dim: int, shift_bias: float) -> np.ndarray:
                cat_basis = basis[: len(CATEGORIES)]
                nuisance = basis[len(CATEGORIES) + 1]
                arr = np.zeros((len(clean_rows), dim), dtype=np.float32)
                for i, row in enumerate(clean_rows):
                    vec = cat_basis[cat_to_idx[row["category"]]] + shift_bias * nuisance
                    arr[i] = (vec + 0.08 * rng.normal(size=dim)).astype(np.float32)
                return arr

            for fam in FAMILIES:
                for var in VARIANTS:
                    cname = checkpoint_name(fam, var)
                    # AligNet has lower local contour cost than Base/UnAligNet in late layers.
                    is_al = var == "alignet"
                    late_local_noise = 0.04 if is_al else 0.14
                    late_local_shift = 0.25 if is_al else 1.40
                    late_global_shift = 0.80 if is_al else 1.20

                    payload: dict[str, np.ndarray] = {
                        "manifest_sha256": np.asarray(baker_manifest_sha),
                        "family": np.asarray(fam),
                        "variant": np.asarray(var),
                        "image_ids": np.asarray(baker_image_ids),
                        "pre_logits": _make_baker_arr(
                            basis_pre, d_pre, late_local_noise, late_global_shift, late_local_shift
                        ),
                        "triplet_logits": _make_baker_arr(
                            basis_tri, d_tri, late_local_noise * 0.8, late_global_shift, late_local_shift
                        ),
                    }
                    for l_idx, layer_name in enumerate(LAYERS):
                        frac = (l_idx + 1) / len(LAYERS)
                        l_noise = 0.5 * (1.0 - frac) + late_local_noise * frac
                        l_shift = 0.8 * (1.0 - frac) + late_local_shift * frac
                        payload[f"{layer_name}__mean_patch"] = _make_baker_arr(
                            basis_pre, d_pre, l_noise, late_global_shift, l_shift
                        )
                        if fam == "dino":
                            payload[f"{layer_name}__cls"] = _make_baker_arr(
                                basis_pre, d_pre, l_noise, late_global_shift, l_shift
                            )
                    np.savez(emb_dir / f"{cname}.npz", **payload)

                    clean_payload = {
                        "manifest_sha256": np.asarray(clean_manifest_sha),
                        "image_ids": np.asarray(clean_image_ids),
                        "pre_logits": _make_clean_arr(basis_pre, d_pre, 0.35),
                        "triplet_logits": _make_clean_arr(basis_tri, d_tri, 0.35),
                    }
                    np.savez(clean_emb_dir / f"{cname}.npz", **clean_payload)

            # Verify extract cache-reuse path runs without importing TensorFlow.
            cmd_extract(
                argparse.Namespace(
                    manifest=baker_manifest_path,
                    out=out_dir,
                    family="dino",
                    variant="alignet",
                    models="models",
                    batch_size=16,
                    overwrite=False,
                )
            )
            self.assertNotIn("tensorflow", sys.modules)

            # Run full CPU analysis (also generates baker_layer_progression.png).
            cmd_analyze(
                argparse.Namespace(
                    manifest=baker_manifest_path,
                    out=out_dir,
                    clean_manifest=clean_manifest_path,
                    clean_embeddings=clean_emb_dir,
                    subspace_alpha=1.0,
                    seed=2026,
                )
            )

            report_path = out_dir / "report.json"
            summary_path = out_dir / "summary.md"
            fig_path = out_dir / "figures" / "baker_layer_progression.png"
            self.assertTrue(report_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertTrue(fig_path.is_file())
            self.assertGreater(fig_path.stat().st_size, 10_000)
            with Image.open(fig_path) as rendered:
                self.assertEqual(rendered.format, "PNG")

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["n_images"], 270)
            self.assertEqual(report["n_reference"], 54)
            self.assertEqual(report["n_test_sources"], 72)
            self.assertEqual(report["layers"], [*LAYERS, *REPRESENTATIONS])

            # Check Study 1 structure, identities, and nearest-centroid vs linear-probe on pre_logits/triplet_logits.
            for fam in FAMILIES:
                pools = report["study_1"]["families"][fam]["pools"]
                self.assertEqual(pools, ["cls", "mean_patch"] if fam == "dino" else ["mean_patch"])
                for var in VARIANTS:
                    layers_dict = report["study_1"]["families"][fam]["models"][var]["layers"]
                    for ln in LAYERS:
                        for p in pools:
                            nc = layers_dict[ln][p]["nearest_centroid"]
                            self.assertAlmostEqual(
                                nc["global_cost"],
                                nc["intact"]["macro_acc"] - nc["global_disrupted"]["macro_acc"],
                                places=7,
                            )
                            self.assertAlmostEqual(
                                nc["local_cost"],
                                nc["intact"]["macro_acc"] - nc["local_disrupted"]["macro_acc"],
                                places=7,
                            )
                            self.assertGreaterEqual(nc["global_distance"], 0.0)
                            self.assertGreaterEqual(nc["local_distance"], 0.0)

                    for rep in REPRESENTATIONS:
                        entry = layers_dict[rep][rep]
                        self.assertIn("nearest_centroid", entry)
                        self.assertIn("linear_probe", entry)
                        lp = entry["linear_probe"]
                        self.assertAlmostEqual(
                            lp["local_cost"],
                            lp["intact"]["macro_acc"] - lp["local_disrupted"]["macro_acc"],
                            places=7,
                        )

                # AligNet local_disrupted accuracy should exceed Base/UnAligNet in pre_logits.
                al_pre = report["study_1"]["families"][fam]["models"]["alignet"]["layers"]["pre_logits"]["pre_logits"]["nearest_centroid"]
                un_pre = report["study_1"]["families"][fam]["models"]["unalignet"]["layers"]["pre_logits"]["pre_logits"]["nearest_centroid"]
                self.assertGreater(al_pre["local_disrupted"]["macro_acc"], un_pre["local_disrupted"]["macro_acc"])
                self.assertLess(al_pre["local_cost"], un_pre["local_cost"])

            # Check Study 3 (PR, principal angles, 4-fold source-disjoint decoding).
            for rep in REPRESENTATIONS:
                for fam in FAMILIES:
                    for var in VARIANTS:
                        s3 = report["study_3"][rep][fam][var]
                        pr = s3["participation_ratio"]
                        for split_key in ("reference", *CONDITIONS):
                            self.assertGreater(pr[split_key]["centered"], 1.0)
                            self.assertGreater(pr[split_key]["unit_centered"], 1.0)
                        ang = s3["category_vs_condition_angles"]
                        self.assertGreaterEqual(ang["min_principal_angle_deg"], 0.0)
                        self.assertLessEqual(ang["max_principal_angle_deg"], 90.0001)
                        self.assertGreaterEqual(ang["mean_cos2_overlap"], 0.0)
                        self.assertLessEqual(ang["mean_cos2_overlap"], 1.0001)
                        dec = s3["source_disjoint_decoding"]
                        for cond in CONDITIONS:
                            self.assertEqual(len(dec[cond]["fold_micro_accs"]), 4)
                            self.assertGreater(dec[cond]["macro_acc"], 0.2)

            # Check Study 5A & 5B.
            for rep in REPRESENTATIONS:
                for fam in FAMILIES:
                    s5a = report["study_5"][rep]["study_5a"][fam]
                    for readout in ("nearest_centroid", "linear_probe"):
                        self.assertEqual(
                            set(s5a[readout].keys()),
                            {f"{lam:g}" for lam in DEFAULT_LAMBDAS},
                        )
                        # lambda=0.0 uses only Base score vector and should match Base accuracy.
                        base_acc = report["study_1"]["families"][fam]["models"]["base"]["layers"][rep][rep][readout]["intact"]["macro_acc"]
                        self.assertAlmostEqual(s5a[readout]["0"]["intact"]["macro_acc"], base_acc, places=7)

                    for var in VARIANTS:
                        s5b = report["study_5"][rep]["study_5b"][fam][var]
                        self.assertEqual(set(s5b.keys()), set(FIT_SOURCES))
                        for fit_source in FIT_SOURCES:
                            self.assertEqual(
                                set(s5b[fit_source]["all_but_the_top"].keys()),
                                {str(k) for k in BAKER_ABTT_KS},
                            )
                            self.assertEqual(
                                set(s5b[fit_source]["zca"].keys()),
                                {f"{eps:g}" for eps in BAKER_ZCA_EPS},
                            )
                            for k_key, metrics in s5b[fit_source]["all_but_the_top"].items():
                                self.assertIn("local_cost", metrics, msg=f"{fit_source} abtt {k_key}")
                            for e_key, metrics in s5b[fit_source]["zca"].items():
                                self.assertIn("local_cost", metrics, msg=f"{fit_source} zca {e_key}")

            # Verify standalone plot subcommand works from report.json.
            alt_fig_dir = out_dir / "alt_figures"
            cmd_plot(argparse.Namespace(report=report_path, out=alt_fig_dir))
            self.assertTrue((alt_fig_dir / "baker_layer_progression.png").is_file())

    def test_extract_loop_with_mock_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baker_data = root / "baker_data"
            out_dir = root / "out"
            baker_data.mkdir(parents=True)

            rows: list[dict] = []
            for cat in ("bear", "cat"):
                for r_idx in range(2):
                    src = f"{cat}_r{r_idx}"
                    p = baker_data / f"images/{src}-reference.png"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(f"ref-{src}".encode())
                    rows.append(
                        {
                            "image_id": f"{src}-reference",
                            "source_id": src,
                            "category": cat,
                            "split": "reference",
                            "condition": "reference",
                            "path": f"images/{src}-reference.png",
                            "sha256": digest(p),
                            "provenance": "synthetic",
                        }
                    )
                src_t = f"{cat}_t0"
                for cond in CONDITIONS:
                    p = baker_data / f"images/{src_t}-{cond}.png"
                    p.write_bytes(f"test-{src_t}-{cond}".encode())
                    rows.append(
                        {
                            "image_id": f"{src_t}-{cond}",
                            "source_id": src_t,
                            "category": cat,
                            "split": "test",
                            "condition": cond,
                            "path": f"images/{src_t}-{cond}.png",
                            "sha256": digest(p),
                            "provenance": "synthetic",
                        }
                    )

            manifest_path = baker_data / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "dataset_provenance": "synthetic",
                        "source_audit": "synthetic",
                        "manipulation_protocol": "synthetic",
                        "images": rows,
                    }
                ),
                encoding="utf-8",
            )

            class _FakeSpec:
                def __init__(self, size: int) -> None:
                    self.shape = type("_Shape", (), {"as_list": lambda self: [None, size, size, 3]})()

            class _FakeModel:
                def __init__(self, family: str, variant: str, cache_dir="models", download=False) -> None:
                    self.family = family
                    self.input_spec = _FakeSpec(518 if family == "dino" else 224)

                def predict(self, batch: np.ndarray) -> dict[str, np.ndarray]:
                    bsz = len(batch)
                    n_tok = 37 * 37 + 1 if self.family == "dino" else 14 * 14
                    out: dict[str, np.ndarray] = {
                        "pre_logits": np.ones((bsz, 8), dtype=np.float32),
                        "triplet_logits": np.full((bsz, 6), 2.0, dtype=np.float32),
                    }
                    for l_idx, ln in enumerate(LAYERS):
                        toks = np.full((bsz, n_tok, 8), float(l_idx + 1), dtype=np.float32)
                        if self.family == "dino":
                            toks[:, 0, :] = float(l_idx + 100)
                        out[ln] = toks
                    return out

            def _fake_load_images(paths, size=(224, 224)):
                return np.zeros((len(paths), size[1], size[0], 3), dtype=np.float32)

            with (
                mock.patch("human_alignment.models.VisionModel", _FakeModel),
                mock.patch("human_alignment.models.load_images", _fake_load_images),
            ):
                for fam in FAMILIES:
                    cmd_extract(
                        argparse.Namespace(
                            manifest=manifest_path,
                            out=out_dir,
                            family=fam,
                            variant="base",
                            models="models",
                            batch_size=4,
                            overwrite=True,
                        )
                    )

            self.assertNotIn("tensorflow", sys.modules)
            with np.load(out_dir / "embeddings" / "DINOv2-B-base_model.npz", allow_pickle=False) as d:
                self.assertEqual(d["pre_logits"].shape, (10, 8))
                self.assertEqual(d["triplet_logits"].shape, (10, 6))
                np.testing.assert_allclose(d["layer_0__cls"], 100.0)
                np.testing.assert_allclose(d["layer_0__mean_patch"], 1.0)
            with np.load(out_dir / "embeddings" / "SigLIP-B-base_model.npz", allow_pickle=False) as s:
                self.assertEqual(s["pre_logits"].shape, (10, 8))
                self.assertEqual(s["triplet_logits"].shape, (10, 6))
                self.assertNotIn("layer_0__cls", s)
                np.testing.assert_allclose(s["layer_5__mean_patch"], 6.0)


if __name__ == "__main__":
    unittest.main()
