"""Offline CPU unit tests for Jacob & Arun mechanistic probing (Studies 1, 3, and 5)."""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np
from PIL import Image

from human_alignment.geirhos_prepare import sha256_file
from human_alignment.jacob_arun_mechanistic import (
    DEFAULT_ABTT_KS,
    DEFAULT_LAMBDAS,
    DEFAULT_ZCA_EPS,
    LAYERS,
    REPRESENTATIONS,
    build_pair_strata,
    evaluate_study5a_fusion,
    evaluate_study5b_clean_transforms,
    evaluate_subspace_geometry,
    parse_mat_v5_bytes,
    plot_jacob_arun_layer_progression,
    recover_labels,
    run_analysis,
)
from human_alignment.models import FAMILIES, VARIANTS, checkpoint_name


# ---------------------------------------------------------------------------
# Synthetic MATLAB v5 writer helpers (pure stdlib + numpy)
# ---------------------------------------------------------------------------

def _pack_tag(dtype_id: int, payload: bytes, endian: str = "<") -> bytes:
    if len(payload) <= 4 and dtype_id not in (14, 15):
        word0 = (len(payload) << 16) | dtype_id
        padded = payload.ljust(4, b"\x00")
        return struct.pack(f"{endian}I", word0) + padded
    pad_len = (-len(payload)) % 8
    return struct.pack(f"{endian}II", dtype_id, len(payload)) + payload + (b"\x00" * pad_len)


def _pack_matrix_numeric(name: str, arr: np.ndarray, mx_class: int, mi_type: int, endian: str = "<") -> bytes:
    flags = struct.pack(f"{endian}II", mx_class, 0)
    dims = np.asarray(arr.shape, dtype=np.dtype(f"{endian}i4")).tobytes()
    name_bytes = name.encode("ascii")
    target_dtype = np.dtype(f"{endian}" + {2: "u1", 5: "i4", 9: "f8"}[mi_type])
    data_bytes = np.asarray(arr, dtype=target_dtype).tobytes(order="F")
    inner = (
        _pack_tag(6, flags, endian)
        + _pack_tag(5, dims, endian)
        + _pack_tag(1, name_bytes, endian)
        + _pack_tag(mi_type, data_bytes, endian)
    )
    return _pack_tag(14, inner, endian)


def _pack_matrix_cell(name: str, items: list[bytes], dims: tuple[int, int], endian: str = "<") -> bytes:
    flags = struct.pack(f"{endian}II", 1, 0)  # mxCELL_CLASS = 1
    dims_b = np.asarray(dims, dtype=np.dtype(f"{endian}i4")).tobytes()
    inner = (
        _pack_tag(6, flags, endian)
        + _pack_tag(5, dims_b, endian)
        + _pack_tag(1, name.encode("ascii"), endian)
        + b"".join(items)
    )
    return _pack_tag(14, inner, endian)


def _pack_matrix_struct(name: str, fields: dict[str, bytes], endian: str = "<") -> bytes:
    flags = struct.pack(f"{endian}II", 2, 0)  # mxSTRUCT_CLASS = 2
    dims_b = np.asarray((1, 1), dtype=np.dtype(f"{endian}i4")).tobytes()
    fn_len = 32
    fn_len_b = struct.pack(f"{endian}i", fn_len)
    fnames_b = b"".join(k.encode("ascii").ljust(fn_len, b"\x00") for k in fields)
    inner = (
        _pack_tag(6, flags, endian)
        + _pack_tag(5, dims_b, endian)
        + _pack_tag(1, name.encode("ascii"), endian)
        + _pack_tag(5, fn_len_b, endian)
        + _pack_tag(1, fnames_b, endian)
        + b"".join(fields.values())
    )
    return _pack_tag(14, inner, endian)


def _wrap_mat_v5(top_element: bytes, compress: bool = True, endian: str = "<") -> bytes:
    header_text = b"MATLAB 5.0 MAT-file, Synthetic Test".ljust(116, b" ")
    subsys = b"\x00" * 8
    ver = struct.pack(f"{endian}H", 0x0100)
    ind = b"IM" if endian == "<" else b"MI"
    if compress:
        comp = zlib.compress(top_element)
        body = struct.pack(f"{endian}II", 15, len(comp)) + comp
    else:
        body = top_element
    return header_text + subsys + ver + ind + body


class TestMatV5AndLabels(unittest.TestCase):
    def test_no_tensorflow_top_level_import(self) -> None:
        self.assertNotIn("tensorflow", sys.modules)

    def test_parse_synthetic_mat_v5_little_and_big_endian(self) -> None:
        pairs_0 = np.asarray(list(combinations(range(49), 2)), dtype=np.int64)
        labels = np.asarray([(g, l) for l in range(1, 8) for g in range(1, 8)], dtype=np.int64)
        details = np.column_stack([labels[pairs_0[:, 0]], labels[pairs_0[:, 1]]])
        rng = np.random.default_rng(123)
        rt = rng.uniform(0.5, 2.0, size=(1176, 8, 2))
        imgs = [rng.integers(0, 255, size=(4, 4), dtype=np.uint8) for _ in range(49)]

        for endian, compress in (("<", True), (">", False)):
            rt_struct = _pack_matrix_struct(
                "",
                {"trial_wise": _pack_matrix_numeric("", rt, mx_class=6, mi_type=9, endian=endian)},
                endian=endian,
            )
            cell_items = [
                _pack_matrix_numeric("", im, mx_class=9, mi_type=2, endian=endian) for im in imgs
            ]
            l2_struct = _pack_matrix_struct(
                "L2_str",
                {
                    "img_pairs": _pack_matrix_numeric("", (pairs_0 + 1).astype(np.float64), 6, 9, endian=endian),
                    "RT": rt_struct,
                    "images": _pack_matrix_cell("", cell_items, (1, 49), endian=endian),
                    "Image_Pair_Details": _pack_matrix_numeric("", details.astype(np.float64), 6, 9, endian=endian),
                },
                endian=endian,
            )
            buf = _wrap_mat_v5(l2_struct, compress=compress, endian=endian)
            parsed = parse_mat_v5_bytes(buf)
            self.assertIn("L2_str", parsed)
            l2 = parsed["L2_str"]
            np.testing.assert_array_equal(np.asarray(l2["img_pairs"], dtype=np.int64) - 1, pairs_0)
            np.testing.assert_allclose(l2["RT"]["trial_wise"], rt)
            self.assertEqual(len(l2["images"]), 49)
            np.testing.assert_array_equal(l2["images"][0], imgs[0])
            np.testing.assert_array_equal(l2["images"][48], imgs[48])

            rec = recover_labels(pairs_0, np.asarray(l2["Image_Pair_Details"], dtype=np.int64))
            np.testing.assert_array_equal(rec, labels)

    def test_recover_labels_errors_and_strata_counts(self) -> None:
        pairs = np.asarray(list(combinations(range(49), 2)), dtype=np.int64)
        labels = np.asarray([(g, l) for l in range(1, 8) for g in range(1, 8)], dtype=np.int64)
        strata = build_pair_strata(pairs, labels)
        self.assertEqual(int(strata["all"].sum()), 1176)
        self.assertEqual(int(strata["global_only"].sum()), 147)
        self.assertEqual(int(strata["local_only"].sum()), 147)
        self.assertEqual(int(strata["both"].sum()), 882)
        self.assertFalse(np.any(strata["global_only"] & strata["local_only"]))

        bad_details = np.column_stack([labels[pairs[:, 0]], labels[pairs[:, 1]]])
        bad_details[0, 0] = (bad_details[0, 0] % 7) + 1
        with self.assertRaises(ValueError):
            recover_labels(pairs, bad_details)


class TestJacobArunStudiesAndPlot(unittest.TestCase):
    def _make_structured_embeddings(
        self,
        labels: np.ndarray,
        dim: int = 32,
        global_scale: float = 2.0,
        local_scale: float = 1.0,
        seed: int = 7,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        g_basis = rng.normal(size=(7, dim))
        l_basis = rng.normal(size=(7, dim))
        # Orthogonalize global and local bases in first 14 dims for clean testing.
        q, _ = np.linalg.qr(rng.normal(size=(dim, 14)))
        g_basis = q[:, :7].T * global_scale
        l_basis = q[:, 7:14].T * local_scale
        emb = np.zeros((49, dim), dtype=np.float32)
        for idx, (g, l) in enumerate(labels):
            emb[idx] = g_basis[g - 1] + l_basis[l - 1] + 0.02 * rng.normal(size=dim)
        return emb

    def test_subspace_study3_and_study5_properties(self) -> None:
        labels = np.asarray([(g, l) for l in range(1, 8) for g in range(1, 8)], dtype=np.int64)
        pairs = np.asarray(list(combinations(range(49), 2)), dtype=np.int64)
        strata = build_pair_strata(pairs, labels)

        emb_strong_global = self._make_structured_embeddings(labels, dim=32, global_scale=2.5, local_scale=1.0, seed=11)
        s3 = evaluate_subspace_geometry(emb_strong_global, labels, l2_alpha=1.0)
        self.assertGreaterEqual(s3["global_decoding"]["accuracy"], 0.9)
        self.assertGreaterEqual(s3["local_decoding"]["accuracy"], 0.9)
        self.assertLessEqual(s3["principal_angles"]["rank_global"], 6)
        self.assertLessEqual(s3["principal_angles"]["rank_local"], 6)
        self.assertGreater(s3["principal_angles"]["mean_angle_deg"], 60.0)
        self.assertGreater(s3["participation_ratio"]["unit_centered"], 1.0)

        # Synthetic human target: global_only > local_only, both largest.
        left, right = labels[pairs[:, 0]], labels[pairs[:, 1]]
        human_distance = (
            1.5 * (left[:, 0] != right[:, 0]).astype(float)
            + 1.0 * (left[:, 1] != right[:, 1]).astype(float)
            + 0.05
        )
        human_ratio = float(
            human_distance[strata["global_only"]].mean() / human_distance[strata["local_only"]].mean()
        )

        # Study 5A: AligNet has stronger global signal than UnAligNet -> positive lambda helps G/L ratio.
        embs_by_var = {
            "base": self._make_structured_embeddings(labels, dim=32, global_scale=1.0, local_scale=2.0, seed=21),
            "unalignet": self._make_structured_embeddings(labels, dim=32, global_scale=1.0, local_scale=2.2, seed=22),
            "alignet": self._make_structured_embeddings(labels, dim=32, global_scale=2.5, local_scale=1.0, seed=23),
        }
        s5a = evaluate_study5a_fusion(embs_by_var, pairs, human_distance, strata, human_ratio)
        self.assertEqual(set(s5a.keys()), {f"{lam:g}" for lam in DEFAULT_LAMBDAS})
        self.assertGreater(
            s5a["1"]["global_to_local_dist_ratio"],
            s5a["0"]["global_to_local_dist_ratio"],
        )

        # Study 5B: clean ABTT & ZCA transforms run cleanly with zero shape leakage.
        x_clean = np.random.default_rng(99).normal(size=(80, 32))
        s5b = evaluate_study5b_clean_transforms(
            emb_strong_global, x_clean, pairs, labels, human_distance, strata, human_ratio
        )
        self.assertEqual(set(s5b["abtt"].keys()), {str(k) for k in DEFAULT_ABTT_KS})
        self.assertEqual(set(s5b["zca"].keys()), {f"{e:g}" for e in DEFAULT_ZCA_EPS})
        self.assertTrue(np.isfinite(s5b["zca"]["0.1"]["spearman"]["all"]))

    def test_end_to_end_analyze_and_plot_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "out"
            emb_dir = out_dir / "embeddings"
            clean_dir = root / "geirhos_data"
            clean_emb_dir = root / "geirhos_embeddings"
            for d in (data_dir / "images", emb_dir, clean_dir, clean_emb_dir):
                d.mkdir(parents=True, exist_ok=True)

            pairs = np.asarray(list(combinations(range(49), 2)), dtype=np.int64)
            labels = np.asarray([(g, l) for l in range(1, 8) for g in range(1, 8)], dtype=np.int64)
            rng = np.random.default_rng(2026)

            image_rows = []
            for i in range(49):
                p = data_dir / "images" / f"{i:02d}.png"
                Image.fromarray(rng.integers(0, 255, size=(16, 16), dtype=np.uint8)).save(p)
                image_rows.append(
                    {
                        "image_id": i,
                        "rel_path": f"images/{i:02d}.png",
                        "sha256": sha256_file(p),
                        "global_label": int(labels[i, 0]),
                        "local_label": int(labels[i, 1]),
                    }
                )

            left, right = labels[pairs[:, 0]], labels[pairs[:, 1]]
            base_rt = 1.0 / (
                0.8 * (left[:, 0] != right[:, 0]).astype(float)
                + 0.5 * (left[:, 1] != right[:, 1]).astype(float)
                + 0.3
            )
            rt_trial = base_rt[:, None, None] + rng.uniform(0.01, 0.08, size=(1176, 8, 2))
            subject_rt = rt_trial.mean(axis=2)
            human_distance = 1.0 / subject_rt.mean(axis=1)

            human_path = data_dir / "human.npz"
            np.savez_compressed(
                human_path,
                pairs=pairs,
                subject_rt=subject_rt,
                human_distance=human_distance,
                labels=labels,
            )
            manifest = {
                "schema_version": 1,
                "source": "synthetic://L2_VSmain.mat",
                "source_sha256": "0" * 64,
                "n_images": 49,
                "n_pairs": 1176,
                "n_subjects": 8,
                "human_npz": "human.npz",
                "human_sha256": sha256_file(human_path),
                "images": image_rows,
            }
            manifest_path = data_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            manifest_sha = sha256_file(manifest_path)

            # Synthetic Geirhos clean manifest + embeddings (64 clean + 16 non-clean rows).
            clean_rows = [
                {"image_id": f"clean_{i}", "dataset": "clean", "category": "airplane"}
                for i in range(64)
            ] + [
                {"image_id": f"edge_{i}", "dataset": "edge", "category": "airplane"}
                for i in range(16)
            ]
            clean_manifest_path = clean_dir / "manifest.json"
            clean_manifest_path.write_text(
                json.dumps({"schema_version": 1, "images": clean_rows}), encoding="utf-8"
            )
            clean_manifest_sha = sha256_file(clean_manifest_path)
            clean_ids = [r["image_id"] for r in clean_rows]

            dim = 24
            for fam_idx, family in enumerate(FAMILIES):
                pools = ("cls", "mean_patch") if family == "dino" else ("mean_patch",)
                for var_idx, variant in enumerate(VARIANTS):
                    cname = checkpoint_name(family, variant)
                    payload = {
                        "manifest_sha256": np.asarray(manifest_sha),
                        "family": np.asarray(family),
                        "variant": np.asarray(variant),
                        "image_ids": np.arange(49, dtype=np.int64),
                        "pre_logits": self._make_structured_embeddings(
                            labels, dim=dim, global_scale=1.5 + 0.4 * var_idx, local_scale=1.0, seed=100 + fam_idx * 10 + var_idx
                        ),
                        "triplet_logits": self._make_structured_embeddings(
                            labels, dim=dim, global_scale=1.4 + 0.3 * var_idx, local_scale=1.1, seed=200 + fam_idx * 10 + var_idx
                        ),
                    }
                    for l_idx, layer_name in enumerate(LAYERS):
                        for p_idx, pool in enumerate(pools):
                            payload[f"{layer_name}__{pool}"] = self._make_structured_embeddings(
                                labels,
                                dim=dim,
                                global_scale=0.8 + 0.1 * l_idx + 0.2 * var_idx,
                                local_scale=1.0,
                                seed=300 + fam_idx * 100 + var_idx * 30 + l_idx * 2 + p_idx,
                            )
                    np.savez(emb_dir / f"{cname}.npz", **payload)

                    np.savez(
                        clean_emb_dir / f"{cname}.npz",
                        manifest_sha256=np.asarray(clean_manifest_sha),
                        image_ids=np.asarray(clean_ids),
                        pre_logits=rng.normal(size=(len(clean_ids), dim)).astype(np.float32),
                        triplet_logits=rng.normal(size=(len(clean_ids), dim)).astype(np.float32),
                    )

            report = run_analysis(
                manifest_path=manifest_path,
                out_dir=out_dir,
                clean_manifest_path=clean_manifest_path,
                clean_embeddings_dir=clean_emb_dir,
            )

            report_path = out_dir / "report.json"
            summary_path = out_dir / "summary.md"
            fig_path = out_dir / "figures" / "jacob_arun_layer_progression.png"
            self.assertTrue(report_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertTrue(fig_path.is_file())

            with Image.open(fig_path) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertEqual(im.size, (1880, 965))

            for fam in FAMILIES:
                self.assertIn(fam, report["families"])
                for rep in REPRESENTATIONS:
                    self.assertIn(rep, report["families"][fam]["study3"])
                    self.assertIn(rep, report["families"][fam]["study5a"])
                    self.assertIn(rep, report["families"][fam]["study5b"])
                for var in VARIANTS:
                    layers = report["families"][fam]["study1"][var]["layers"]
                    for ln in LAYERS:
                        self.assertIn(ln, layers)
                    self.assertIn("pre_logits", layers)
                    self.assertIn("triplet_logits", layers)

            # Test standalone plot subcommand path as well.
            fig2 = out_dir / "figures" / "replot.png"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "human_alignment.jacob_arun_mechanistic",
                    "plot",
                    "--report",
                    str(report_path),
                    "--out",
                    str(fig2),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(fig2.is_file())


if __name__ == "__main__":
    unittest.main()
