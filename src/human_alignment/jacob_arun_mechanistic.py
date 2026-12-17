"""Mechanistic probing (Studies 1, 3, and 5) on Jacob & Arun's 49 hierarchical shapes."""
from __future__ import annotations

import os

# Avoid OpenBLAS/OMP thread thrashing on small linear-probe GEMMs.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import struct
from urllib.request import urlopen
import zlib

import numpy as np
from PIL import Image, ImageDraw

from human_alignment.geirhos import (
    _json_safe,
    fit_multinomial_logreg,
    l2_normalize,
    predict_multinomial_logreg,
    spearman_corr,
)
from human_alignment.geirhos_mechanistic_vis import (
    AXIS_LINE,
    CANVAS_BG,
    FAMILY_TITLES,
    GRID_LINE,
    HEAD_SHADE,
    HUMAN_COLOR,
    PANEL_BG,
    SCALE,
    TEXT_DARK,
    TEXT_MUTED,
    VARIANT_COLORS,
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
from human_alignment.geirhos_prepare import sha256_file
from human_alignment.geirhos_subspace import (
    apply_abtt,
    apply_zca,
    compute_principal_angles,
    fit_abtt,
    fit_zca,
    orthonormal_centered_subspace,
    participation_ratio,
)
from human_alignment.models import FAMILIES, VARIANTS, checkpoint_name

REVISION = "eabd49541b10745fd2469e4137acefbc859a5a3d"
SOURCE_URL = (
    f"https://raw.githubusercontent.com/georginjacob/Multiscale/{REVISION}/FigureCodes/L2_VSmain.mat"
)
SOURCE_SHA256 = "2c4b72f6fe9f37c1848bb1023c67d2b27e0a275171784cd884cd91f7349f86c7"

LAYERS = tuple(f"layer_{i}" for i in range(12))
REPRESENTATIONS = ("pre_logits", "triplet_logits")
FAMILY_GRID_SIZES = {"dino": 37, "siglip": 14}
FAMILY_POOLS = {"dino": ("cls", "mean_patch"), "siglip": ("mean_patch",)}
STRATA_NAMES = ("all", "global_only", "local_only", "both")

DEFAULT_SUBSPACE_ALPHA = 1.0
DEFAULT_LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
DEFAULT_ABTT_KS = (0, 1, 2, 5, 10)
DEFAULT_ZCA_EPS = (0.01, 0.1, 1.0)

# MATLAB v5 data type IDs -> NumPy base dtype codes.
_MI_INT8 = 1
_MI_UINT8 = 2
_MI_INT16 = 3
_MI_UINT16 = 4
_MI_INT32 = 5
_MI_UINT32 = 6
_MI_SINGLE = 7
_MI_DOUBLE = 9
_MI_INT64 = 12
_MI_UINT64 = 13
_MI_MATRIX = 14
_MI_COMPRESSED = 15
_MI_UTF8 = 16
_MI_UTF16 = 17
_MI_UTF32 = 18

_MI_DTYPE_CODES = {
    _MI_INT8: "i1",
    _MI_UINT8: "u1",
    _MI_INT16: "i2",
    _MI_UINT16: "u2",
    _MI_INT32: "i4",
    _MI_UINT32: "u4",
    _MI_SINGLE: "f4",
    _MI_DOUBLE: "f8",
    _MI_INT64: "i8",
    _MI_UINT64: "u8",
    _MI_UTF8: "u1",
    _MI_UTF16: "u2",
    _MI_UTF32: "u4",
}

_MX_CELL_CLASS = 1
_MX_STRUCT_CLASS = 2
_MX_CHAR_CLASS = 4
_MX_NUMERIC_DTYPES = {
    6: np.float64,   # mxDOUBLE_CLASS
    7: np.float32,   # mxSINGLE_CLASS
    8: np.int8,      # mxINT8_CLASS
    9: np.uint8,     # mxUINT8_CLASS
    10: np.int16,    # mxINT16_CLASS
    11: np.uint16,   # mxUINT16_CLASS
    12: np.int32,    # mxINT32_CLASS
    13: np.uint32,   # mxUINT32_CLASS
    14: np.int64,    # mxINT64_CLASS
    15: np.uint64,   # mxUINT64_CLASS
}


def _read_tag(buf: bytes, offset: int, endian: str) -> tuple[int, int, bytes, int]:
    """Read one MATLAB v5 data element tag (standard or small data element format)."""
    if offset + 8 > len(buf):
        raise ValueError(f"Truncated MAT v5 tag at offset {offset}")
    word0, word1 = struct.unpack_from(f"{endian}II", buf, offset)
    small_nbytes = (word0 >> 16) & 0xFFFF
    if small_nbytes != 0:
        dtype_id = word0 & 0xFFFF
        if small_nbytes > 4:
            raise ValueError(f"Invalid small MAT v5 element length {small_nbytes} at {offset}")
        payload = buf[offset + 4 : offset + 4 + small_nbytes]
        return dtype_id, small_nbytes, payload, offset + 8

    dtype_id = word0
    nbytes = word1
    data_start = offset + 8
    data_end = data_start + nbytes
    if data_end > len(buf):
        raise ValueError(f"Truncated MAT v5 payload at offset {offset} (need {nbytes} bytes)")
    payload = buf[data_start:data_end]
    if dtype_id == _MI_COMPRESSED:
        next_offset = data_end
    else:
        padded = (nbytes + 7) & ~7
        next_offset = data_start + padded
        if next_offset > len(buf):
            next_offset = data_end
    return dtype_id, nbytes, payload, next_offset


def _decode_numeric_slice(dtype_id: int, raw: bytes, endian: str) -> np.ndarray:
    """Decode raw numeric bytes for a MATLAB v5 subelement."""
    if dtype_id not in _MI_DTYPE_CODES:
        raise ValueError(f"Unsupported MAT v5 numeric subelement type: {dtype_id}")
    dt = np.dtype(endian + _MI_DTYPE_CODES[dtype_id])
    return np.frombuffer(raw, dtype=dt)


def _decode_char_array(dtype_id: int, raw: bytes, dims: tuple[int, ...], endian: str) -> str | list[str]:
    """Decode mxCHAR_CLASS payload into Python string(s)."""
    if len(raw) == 0 or 0 in dims:
        return ""
    if dtype_id == _MI_UTF8 or dtype_id == _MI_UINT8 or dtype_id == _MI_INT8:
        arr = np.frombuffer(raw, dtype=np.uint8)
        text = bytes(arr.tolist()).decode("utf-8", errors="replace")
        return text.rstrip("\x00")
    code = _MI_DTYPE_CODES.get(dtype_id)
    if code is None:
        raise ValueError(f"Unsupported MAT v5 char dtype: {dtype_id}")
    arr = np.frombuffer(raw, dtype=np.dtype(endian + code))
    if len(dims) == 2 and dims[0] <= 1:
        return "".join(chr(int(c)) for c in arr if int(c) != 0)
    reshaped = arr.reshape(dims, order="F")
    rows = ["".join(chr(int(c)) for c in row if int(c) != 0) for row in reshaped]
    return rows[0] if len(rows) == 1 else rows


def _parse_matrix(payload: bytes, endian: str) -> tuple[str, object]:
    """Parse an miMATRIX payload into (variable_name, python/numpy value)."""
    pos = 0
    flags_type, _, flags_raw, pos = _read_tag(payload, pos, endian)
    if flags_type != _MI_UINT32 or len(flags_raw) < 8:
        raise ValueError(f"Expected Array Flags miUINT32 (8 bytes), got type={flags_type}, len={len(flags_raw)}")
    flags0, _ = struct.unpack_from(f"{endian}II", flags_raw, 0)
    mx_class = flags0 & 0xFF
    flags_bits = (flags0 >> 8) & 0xFF
    is_complex = bool(flags_bits & 0x08)
    is_logical = bool(flags_bits & 0x02)

    dims_type, _, dims_raw, pos = _read_tag(payload, pos, endian)
    if dims_type != _MI_INT32:
        raise ValueError(f"Expected Dimensions miINT32, got type={dims_type}")
    dims = tuple(int(d) for d in np.frombuffer(dims_raw, dtype=np.dtype(endian + "i4")))

    name_type, _, name_raw, pos = _read_tag(payload, pos, endian)
    if name_type not in (_MI_INT8, _MI_UINT8, _MI_UTF8):
        raise ValueError(f"Expected Array Name byte string, got type={name_type}")
    name = name_raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")

    n_elems = int(math.prod(dims)) if dims else 0

    if mx_class == _MX_CELL_CLASS:
        items: list[object] = []
        for _ in range(n_elems):
            sub_type, _, sub_raw, pos = _read_tag(payload, pos, endian)
            if sub_type != _MI_MATRIX:
                raise ValueError(f"Expected miMATRIX inside cell array, got type={sub_type}")
            _, val = _parse_matrix(sub_raw, endian)
            items.append(val)
        if len(dims) <= 2 and 1 in dims:
            return name, items
        arr = np.empty(n_elems, dtype=object)
        for idx, val in enumerate(items):
            arr[idx] = val
        return name, arr.reshape(dims, order="F")

    if mx_class == _MX_STRUCT_CLASS:
        flen_type, _, flen_raw, pos = _read_tag(payload, pos, endian)
        if flen_type != _MI_INT32 or len(flen_raw) < 4:
            raise ValueError(f"Expected Field Name Length miINT32, got type={flen_type}")
        field_name_len = int(struct.unpack_from(f"{endian}i", flen_raw, 0)[0])

        fnames_type, _, fnames_raw, pos = _read_tag(payload, pos, endian)
        if fnames_type not in (_MI_INT8, _MI_UINT8, _MI_UTF8):
            raise ValueError(f"Expected Field Names byte array, got type={fnames_type}")
        n_fields = len(fnames_raw) // field_name_len if field_name_len > 0 else 0
        field_names = [
            fnames_raw[i * field_name_len : (i + 1) * field_name_len]
            .split(b"\x00", 1)[0]
            .decode("utf-8", errors="replace")
            for i in range(n_fields)
        ]

        records: list[dict[str, object]] = []
        for _ in range(n_elems):
            rec: dict[str, object] = {}
            for fname in field_names:
                sub_type, _, sub_raw, pos = _read_tag(payload, pos, endian)
                if sub_type != _MI_MATRIX:
                    raise ValueError(f"Expected miMATRIX for struct field {fname!r}, got type={sub_type}")
                _, val = _parse_matrix(sub_raw, endian)
                rec[fname] = val
            records.append(rec)

        if n_elems == 1:
            return name, records[0]
        if len(dims) <= 2 and 1 in dims:
            return name, records
        arr = np.empty(n_elems, dtype=object)
        for idx, rec in enumerate(records):
            arr[idx] = rec
        return name, arr.reshape(dims, order="F")

    if mx_class == _MX_CHAR_CLASS:
        if pos >= len(payload):
            return name, ""
        char_type, _, char_raw, pos = _read_tag(payload, pos, endian)
        return name, _decode_char_array(char_type, char_raw, dims, endian)

    if mx_class in _MX_NUMERIC_DTYPES:
        target_dtype = np.bool_ if is_logical else _MX_NUMERIC_DTYPES[mx_class]
        if n_elems == 0 or pos >= len(payload):
            return name, np.empty(dims, dtype=target_dtype)
        real_type, _, real_raw, pos = _read_tag(payload, pos, endian)
        real_arr = _decode_numeric_slice(real_type, real_raw, endian)
        if len(real_arr) != n_elems:
            raise ValueError(f"Numeric array length mismatch for {name!r}: {len(real_arr)} != {n_elems}")
        real_arr = real_arr.astype(target_dtype, copy=False).reshape(dims, order="F")
        if is_complex:
            imag_type, _, imag_raw, pos = _read_tag(payload, pos, endian)
            imag_arr = _decode_numeric_slice(imag_type, imag_raw, endian)
            if len(imag_arr) != n_elems:
                raise ValueError(
                    f"Complex imag length mismatch for {name!r}: {len(imag_arr)} != {n_elems}"
                )
            imag_arr = imag_arr.astype(target_dtype, copy=False).reshape(dims, order="F")
            return name, real_arr + 1j * imag_arr
        return name, real_arr

    raise ValueError(f"Unsupported MATLAB mxClass {mx_class} for variable {name!r}")


def parse_mat_v5_bytes(buf: bytes) -> dict[str, object]:
    """Pure-Python MATLAB Level 5 .mat parser (supports miCOMPRESSED, miMATRIX, structs, cells)."""
    if len(buf) < 128:
        raise ValueError(f"Invalid MAT v5 buffer: length {len(buf)} < 128")
    endian_tag = buf[126:128]
    if endian_tag == b"IM":
        endian = "<"
    elif endian_tag == b"MI":
        endian = ">"
    else:
        raise ValueError(f"Unsupported MAT v5 endian indicator: {endian_tag!r}")

    version = struct.unpack_from(f"{endian}H", buf, 124)[0]
    if version != 0x0100:
        raise ValueError(f"Unsupported MAT file version: 0x{version:04x}")

    variables: dict[str, object] = {}
    pos = 128
    while pos < len(buf):
        # Skip trailing zero-padding if present after a compressed block.
        if pos + 8 <= len(buf) and buf[pos : pos + 8] == b"\x00" * 8:
            pos += 8
            continue
        dtype_id, _, payload, next_pos = _read_tag(buf, pos, endian)
        if dtype_id == _MI_COMPRESSED:
            inner = zlib.decompress(payload)
            sub_type, _, sub_raw, _ = _read_tag(inner, 0, endian)
            if sub_type != _MI_MATRIX:
                raise ValueError(f"Expected miMATRIX inside miCOMPRESSED, got type={sub_type}")
            name, value = _parse_matrix(sub_raw, endian)
            variables[name] = value
        elif dtype_id == _MI_MATRIX:
            name, value = _parse_matrix(payload, endian)
            variables[name] = value
        else:
            raise ValueError(f"Unexpected top-level MAT v5 element type {dtype_id} at offset {pos}")
        pos = next_pos
    return variables


def load_mat_v5(path: Path | str) -> dict[str, object]:
    """Load a MATLAB Level 5 .mat file without scipy."""
    return parse_mat_v5_bytes(Path(path).read_bytes())


def recover_labels(pairs: np.ndarray, details: np.ndarray) -> np.ndarray:
    """Recover unique (global, local) labels in {1..7} x {1..7} for all 49 shapes."""
    pairs_arr = np.asarray(pairs, dtype=np.int64)
    details_arr = np.asarray(details, dtype=np.int64)
    if pairs_arr.shape != (1176, 2):
        raise ValueError(f"Expected pairs shape (1176, 2), got {pairs_arr.shape}")
    if details_arr.shape == (1176, 4):
        reshaped = details_arr.reshape(1176, 2, 2)
    elif details_arr.shape == (1176, 2, 2):
        reshaped = details_arr
    else:
        raise ValueError(f"Unexpected Image_Pair_Details shape: {details_arr.shape}")

    assignments: list[set[tuple[int, int]]] = [set() for _ in range(49)]
    for ids, lbl_pair in zip(pairs_arr, reshaped, strict=True):
        for image_id, lbl in zip(ids, lbl_pair, strict=True):
            assignments[int(image_id)].add((int(lbl[0]), int(lbl[1])))

    if any(len(s) != 1 for s in assignments):
        bad = [(i, sorted(s)) for i, s in enumerate(assignments) if len(s) != 1]
        raise ValueError(f"Inconsistent (global, local) label assignments: {bad[:5]}")

    labels = np.asarray([next(iter(s)) for s in assignments], dtype=np.int64)
    expected = {(g, l) for g in range(1, 8) for l in range(1, 8)}
    if set(map(tuple, labels)) != expected:
        raise ValueError("Expected exact 1-to-1 coverage of {1..7} x {1..7} across the 49 shapes")
    return labels


def prepare_data(out_dir: Path | str) -> Path:
    """Download/verify L2_VSmain.mat, parse via pure-Python MAT v5 reader, and write artifacts."""
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    mat_path = root / "L2_VSmain.mat"

    if mat_path.is_file():
        actual = sha256_file(mat_path)
        if actual != SOURCE_SHA256:
            raise ValueError(f"Existing {mat_path} has SHA-256 {actual} != {SOURCE_SHA256}")
    else:
        print(f"[prepare] Downloading {SOURCE_URL} ...", flush=True)
        with urlopen(SOURCE_URL, timeout=120) as resp:
            content = resp.read()
        actual = hashlib.sha256(content).hexdigest()
        if actual != SOURCE_SHA256:
            raise ValueError(f"Downloaded L2_VSmain.mat SHA-256 mismatch: {actual} != {SOURCE_SHA256}")
        mat_path.write_bytes(content)

    mat = load_mat_v5(mat_path)
    if "L2_str" not in mat or not isinstance(mat["L2_str"], dict):
        raise ValueError(f"Missing struct 'L2_str' in {mat_path}; found keys {sorted(mat)}")
    l2_str = mat["L2_str"]

    pairs = np.asarray(l2_str["img_pairs"], dtype=np.int64) - 1
    if pairs.shape != (1176, 2):
        raise ValueError(f"Expected img_pairs shape (1176, 2), got {pairs.shape}")
    if {tuple(sorted((int(a), int(b)))) for a, b in pairs} != set(combinations(range(49), 2)):
        raise ValueError("img_pairs does not cover all 1,176 unique unordered pairs of 0..48")

    rt_struct = l2_str["RT"]
    if not isinstance(rt_struct, dict) or "trial_wise" not in rt_struct:
        raise ValueError("Missing RT.trial_wise in L2_str")
    rt = np.asarray(rt_struct["trial_wise"], dtype=np.float64)
    if rt.shape != (1176, 8, 2):
        raise ValueError(f"Expected RT.trial_wise shape (1176, 8, 2), got {rt.shape}")
    if not np.isfinite(rt).all() or np.any(rt <= 0.0):
        raise ValueError("Unexpected non-finite or non-positive RT values")

    subject_rt = rt.mean(axis=2)
    human_distance = 1.0 / subject_rt.mean(axis=1)

    pair_details = np.asarray(l2_str["Image_Pair_Details"], dtype=np.int64)
    labels = recover_labels(pairs, pair_details)

    raw_images = l2_str["images"]
    if len(raw_images) != 49:
        raise ValueError(f"Expected 49 images in L2_str['images'], got {len(raw_images)}")

    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    image_rows: list[dict] = []
    for i, img in enumerate(raw_images):
        pixels = np.asarray(img)
        if pixels.shape != (400, 400) or pixels.dtype != np.uint8:
            raise ValueError(f"Image {i} has unexpected shape/dtype: {pixels.shape}, {pixels.dtype}")
        img_path = image_dir / f"{i:02d}.png"
        Image.fromarray(pixels).save(img_path)
        image_rows.append(
            {
                "image_id": i,
                "rel_path": f"images/{i:02d}.png",
                "sha256": sha256_file(img_path),
                "global_label": int(labels[i, 0]),
                "local_label": int(labels[i, 1]),
            }
        )

    human_npz_path = root / "human.npz"
    np.savez_compressed(
        human_npz_path,
        pairs=pairs,
        subject_rt=subject_rt,
        human_distance=human_distance,
        labels=labels,
        pair_details=pair_details,
    )

    manifest_path = root / "manifest.json"
    manifest = {
        "schema_version": 1,
        "source": SOURCE_URL,
        "source_sha256": SOURCE_SHA256,
        "revision": REVISION,
        "n_images": 49,
        "n_pairs": 1176,
        "n_subjects": int(rt.shape[1]),
        "human_npz": "human.npz",
        "human_sha256": sha256_file(human_npz_path),
        "target_definition": "1 / rt.mean(axis=2).mean(axis=1)",
        "images": image_rows,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare] Verified L2_VSmain.mat and wrote 49 PNGs + human.npz + manifest.json in {root}", flush=True)
    return manifest_path


def load_prepared_data(
    manifest_path: Path | str,
) -> tuple[dict, list[dict], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate prepared Jacob-Arun manifest, images, and human.npz."""
    mpath = Path(manifest_path).resolve()
    data_dir = mpath.parent
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Expected schema_version 1, got {manifest.get('schema_version')}")

    human_path = (data_dir / manifest["human_npz"]).resolve()
    if not human_path.is_file():
        raise FileNotFoundError(f"Missing human.npz: {human_path}")
    if sha256_file(human_path) != manifest["human_sha256"]:
        raise ValueError(f"SHA-256 mismatch for {human_path}")

    rows: list[dict] = []
    for idx, row in enumerate(manifest["images"]):
        if int(row["image_id"]) != idx:
            raise ValueError(f"Expected image_id={idx}, got {row['image_id']}")
        img_path = (data_dir / row["rel_path"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing stimulus PNG: {img_path}")
        if sha256_file(img_path) != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {img_path}")
        row_copy = dict(row)
        row_copy["_abs_path"] = str(img_path)
        rows.append(row_copy)

    if len(rows) != 49:
        raise ValueError(f"Expected 49 images in manifest, got {len(rows)}")

    with np.load(human_path, allow_pickle=False) as hdata:
        pairs = np.asarray(hdata["pairs"], dtype=np.int64)
        subject_rt = np.asarray(hdata["subject_rt"], dtype=np.float64)
        human_distance = np.asarray(hdata["human_distance"], dtype=np.float64)
        labels = np.asarray(hdata["labels"], dtype=np.int64)

    if pairs.shape != (1176, 2) or labels.shape != (49, 2) or human_distance.shape != (1176,):
        raise ValueError("Unexpected shapes in human.npz")
    return manifest, rows, pairs, subject_rt, human_distance, labels


def _expected_extract_keys(family: str) -> list[str]:
    keys = ["pre_logits", "triplet_logits"]
    for layer_name in LAYERS:
        for pool in FAMILY_POOLS[family]:
            keys.append(f"{layer_name}__{pool}")
    return keys


def cmd_extract(args: argparse.Namespace) -> None:
    """Extract pre_logits, triplet_logits, and L0..L11 pooled tokens on the 49 shapes."""
    import tensorflow as tf
    from human_alignment.models import VisionModel, load_images

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    _, rows, _, _, _, _ = load_prepared_data(args.manifest)
    manifest_sha = sha256_file(args.manifest)
    image_ids = [int(r["image_id"]) for r in rows]

    out_dir = Path(args.out).resolve()
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    name = checkpoint_name(args.family, args.variant)
    npz_path = emb_dir / f"{name}.npz"
    meta_path = emb_dir / f"{name}.meta.json"
    expected_keys = _expected_extract_keys(args.family)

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

    paths = [r["_abs_path"] for r in rows]
    batch_size = int(args.batch_size)
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in expected_keys}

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
            chunks[rep].append(arr)

        for layer_name in LAYERS:
            if layer_name not in outputs:
                raise KeyError(f"Missing {layer_name} in {name} outputs: {sorted(outputs)}")
            tok = np.asarray(outputs[layer_name], dtype=np.float32)
            if tok.ndim != 3 or not np.isfinite(tok).all():
                raise ValueError(f"Invalid {layer_name} shape/values for {name} at batch {start}")

            if args.family == "dino":
                if tok.shape[1] != 1 + n_patches:
                    raise ValueError(f"Expected {1 + n_patches} tokens for dino {layer_name}, got {tok.shape}")
                cls_tok = tok[:, 0, :].copy()
                patches = tok[:, 1:, :]
                chunks[f"{layer_name}__cls"].append(cls_tok)
                chunks[f"{layer_name}__mean_patch"].append(patches.mean(axis=1).copy())
            else:
                if tok.shape[1] != n_patches:
                    raise ValueError(f"Expected {n_patches} tokens for siglip {layer_name}, got {tok.shape}")
                chunks[f"{layer_name}__mean_patch"].append(tok.mean(axis=1).copy())

        del outputs

    payload: dict[str, np.ndarray] = {
        "manifest_sha256": np.asarray(manifest_sha),
        "family": np.asarray(args.family),
        "variant": np.asarray(args.variant),
        "image_ids": np.asarray(image_ids, dtype=np.int64),
    }
    for key, parts in chunks.items():
        merged = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
        if not np.isfinite(merged).all():
            raise ValueError(f"Non-finite values in {key} for {name}")
        payload[key] = merged

    np.savez(npz_path, **payload)
    meta = {
        "checkpoint_name": name,
        "family": args.family,
        "variant": args.variant,
        "manifest_sha256": manifest_sha,
        "n_images": len(image_ids),
        "grid_size": grid_size,
        "input_size": [height, width],
        "arrays": {k: list(v.shape) for k, v in payload.items() if v.ndim >= 1},
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[extract] Saved {npz_path} ({len(image_ids)} images)", flush=True)


def build_pair_strata(pairs: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """Partition the 1,176 stimulus pairs into all, global_only, local_only, and both."""
    left = labels[pairs[:, 0]]
    right = labels[pairs[:, 1]]
    global_changed = left[:, 0] != right[:, 0]
    local_changed = left[:, 1] != right[:, 1]
    strata = {
        "all": np.ones(len(pairs), dtype=bool),
        "global_only": global_changed & ~local_changed,
        "local_only": ~global_changed & local_changed,
        "both": global_changed & local_changed,
    }
    expected_counts = {"all": 1176, "global_only": 147, "local_only": 147, "both": 882}
    for k, want in expected_counts.items():
        got = int(strata[k].sum())
        if got != want:
            raise ValueError(f"Stratum {k!r} has {got} pairs, expected {want}")
    return strata


def pairwise_unit_euclidean(embeddings: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-normalized pairwise Euclidean distances and cosine similarities."""
    unit = l2_normalize(embeddings)
    left = unit[pairs[:, 0]]
    right = unit[pairs[:, 1]]
    dist = np.linalg.norm(left - right, axis=1)
    cos_sim = np.sum(left * right, axis=1)
    return dist, cos_sim


def evaluate_distance_metrics(
    dist: np.ndarray,
    human_distance: np.ndarray,
    strata: dict[str, np.ndarray],
    human_ratio: float,
) -> dict:
    """Compute stratified Spearman rho vs human RT distance and global/local distance ratio."""
    spearman = {
        name: spearman_corr(dist[mask], human_distance[mask]) for name, mask in strata.items()
    }
    mean_g = float(np.mean(dist[strata["global_only"]]))
    mean_l = float(np.mean(dist[strata["local_only"]]))
    mean_b = float(np.mean(dist[strata["both"]]))
    ratio = float(mean_g / mean_l) if abs(mean_l) > 1e-12 else float("nan")
    return {
        "spearman": spearman,
        "mean_dist_global_only": mean_g,
        "mean_dist_local_only": mean_l,
        "mean_dist_both": mean_b,
        "global_to_local_dist_ratio": ratio,
        "ratio_minus_human": float(ratio - human_ratio) if np.isfinite(ratio) else float("nan"),
    }


def evaluate_cross_source_rsa(cos_sim: np.ndarray, strata: dict[str, np.ndarray]) -> dict:
    """Compute cross-source cosine RSA across same-global/diff-local vs diff-global/same-local."""
    same_g_diff_l = float(np.mean(cos_sim[strata["local_only"]]))
    diff_g_same_l = float(np.mean(cos_sim[strata["global_only"]]))
    diff_g_diff_l = float(np.mean(cos_sim[strata["both"]]))
    g_eff = float(same_g_diff_l - diff_g_diff_l)
    l_eff = float(diff_g_same_l - diff_g_diff_l)
    return {
        "same_global_diff_local": same_g_diff_l,
        "diff_global_same_local": diff_g_same_l,
        "diff_global_diff_local": diff_g_diff_l,
        "global_effect": g_eff,
        "local_effect": l_eff,
        "global_minus_local": float(g_eff - l_eff),
    }


def evaluate_layer_embedding(
    emb: np.ndarray,
    pairs: np.ndarray,
    human_distance: np.ndarray,
    strata: dict[str, np.ndarray],
    human_ratio: float,
) -> dict:
    """Run Study 1 metrics + Participation Ratio on one embedding matrix (49, D)."""
    dist, cos_sim = pairwise_unit_euclidean(emb, pairs)
    dist_metrics = evaluate_distance_metrics(dist, human_distance, strata, human_ratio)
    rsa = evaluate_cross_source_rsa(cos_sim, strata)
    return {
        **dist_metrics,
        "rsa": rsa,
        "participation_ratio": {
            "centered": participation_ratio(emb, normalize_rows=False),
            "unit_centered": participation_ratio(emb, normalize_rows=True),
        },
    }


def evaluate_leave_one_context_decoding(
    emb: np.ndarray,
    labels: np.ndarray,
    l2_alpha: float = DEFAULT_SUBSPACE_ALPHA,
) -> dict:
    """7-fold leave-one-context-out linear decoding for 7-way global and 7-way local labels."""
    x_unit = l2_normalize(emb)
    y_global = labels[:, 0] - 1
    y_local = labels[:, 1] - 1

    def _run_axis(y_target: np.ndarray, y_nuisance: np.ndarray) -> dict:
        oof_preds = np.empty(len(y_target), dtype=np.int64)
        fold_accs: list[float] = []
        for held_out in range(7):
            test_mask = y_nuisance == held_out
            train_mask = ~test_mask
            w, b = fit_multinomial_logreg(
                x_unit[train_mask], y_target[train_mask], n_classes=7, l2_alpha=l2_alpha
            )
            preds = predict_multinomial_logreg(x_unit[test_mask], w, b)
            oof_preds[test_mask] = preds
            fold_accs.append(float(np.mean(preds == y_target[test_mask])))
        return {
            "accuracy": float(np.mean(oof_preds == y_target)),
            "fold_accs": fold_accs,
            "fold_std": float(np.std(fold_accs)),
        }

    return {
        "l2_alpha": float(l2_alpha),
        "global_decoding": _run_axis(y_global, y_local),
        "local_decoding": _run_axis(y_local, y_global),
    }


def evaluate_subspace_geometry(
    emb: np.ndarray,
    labels: np.ndarray,
    l2_alpha: float = DEFAULT_SUBSPACE_ALPHA,
) -> dict:
    """Run Study 3: 7-fold context-disjoint decoding, principal angles, and PR."""
    x_unit = l2_normalize(emb)
    y_global = labels[:, 0] - 1
    y_local = labels[:, 1] - 1

    decoding = evaluate_leave_one_context_decoding(x_unit, labels, l2_alpha=l2_alpha)
    w_global, _ = fit_multinomial_logreg(x_unit, y_global, n_classes=7, l2_alpha=l2_alpha)
    w_local, _ = fit_multinomial_logreg(x_unit, y_local, n_classes=7, l2_alpha=l2_alpha)
    q_global = orthonormal_centered_subspace(w_global)
    q_local = orthonormal_centered_subspace(w_local)
    raw_angles = compute_principal_angles(q_global, q_local)
    angles = {
        "rank_global": int(raw_angles["rank_shape"]),
        "rank_local": int(raw_angles["rank_texture"]),
        "principal_angles_deg": raw_angles["principal_angles_deg"],
        "mean_angle_deg": float(raw_angles["mean_principal_angle_deg"]),
        "min_angle_deg": float(raw_angles["min_principal_angle_deg"]),
        "max_angle_deg": float(raw_angles["max_principal_angle_deg"]),
        "mean_cos2_overlap": float(raw_angles["mean_cos2_overlap"]),
        "sum_cos2_overlap": float(raw_angles["sum_cos2_overlap"]),
    }
    return {
        **decoding,
        "principal_angles": angles,
        "participation_ratio": {
            "centered": participation_ratio(emb, normalize_rows=False),
            "unit_centered": participation_ratio(emb, normalize_rows=True),
        },
    }


def evaluate_study5a_fusion(
    embs_by_var: dict[str, np.ndarray],
    pairs: np.ndarray,
    human_distance: np.ndarray,
    strata: dict[str, np.ndarray],
    human_ratio: float,
    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS,
) -> dict[str, dict]:
    """Run Study 5A: Base + lambda * (AligNet - UnAligNet) on mean-normalized distances."""
    norm_dists: dict[str, np.ndarray] = {}
    for var in VARIANTS:
        dist, _ = pairwise_unit_euclidean(embs_by_var[var], pairs)
        mean_d = float(np.mean(dist))
        if mean_d <= 0.0:
            raise ValueError(f"Degenerate mean distance for variant {var!r}")
        norm_dists[var] = dist / mean_d

    delta = norm_dists["alignet"] - norm_dists["unalignet"]
    results: dict[str, dict] = {}
    for lam in lambdas:
        lam_key = f"{lam:g}"
        d_raw = norm_dists["base"] + float(lam) * delta
        n_nonpos = int(np.sum(d_raw <= 0.0))
        raw_metrics = evaluate_distance_metrics(d_raw, human_distance, strata, human_ratio)
        if n_nonpos > 0:
            d_clamped = np.maximum(d_raw, 1e-12)
            clamped_metrics = evaluate_distance_metrics(d_clamped, human_distance, strata, human_ratio)
        else:
            clamped_metrics = raw_metrics
        results[lam_key] = {
            "lambda": float(lam),
            "n_nonpositive": n_nonpos,
            "min_distance": float(np.min(d_raw)),
            "raw": raw_metrics,
            "clamped": clamped_metrics,
            # Convenience top-level aliases matching raw (or clamped if negative ratios appear).
            "spearman": raw_metrics["spearman"],
            "global_to_local_dist_ratio": raw_metrics["global_to_local_dist_ratio"],
        }
    return results


def evaluate_study5b_clean_transforms(
    emb_49: np.ndarray,
    x_clean: np.ndarray,
    pairs: np.ndarray,
    labels: np.ndarray,
    human_distance: np.ndarray,
    strata: dict[str, np.ndarray],
    human_ratio: float,
    abtt_ks: tuple[int, ...] = DEFAULT_ABTT_KS,
    zca_eps: tuple[float, ...] = DEFAULT_ZCA_EPS,
    l2_alpha: float = DEFAULT_SUBSPACE_ALPHA,
) -> dict:
    """Run Study 5B: zero-shot clean-ImageNetV2 ABTT and ZCA applied to the 49 shapes."""
    if emb_49.shape[1] != x_clean.shape[1]:
        raise ValueError(f"Dimension mismatch: 49-shape {emb_49.shape[1]} vs clean {x_clean.shape[1]}")

    def _eval_transformed(x_trans: np.ndarray) -> dict:
        layer_metrics = evaluate_layer_embedding(x_trans, pairs, human_distance, strata, human_ratio)
        decoding = evaluate_leave_one_context_decoding(x_trans, labels, l2_alpha=l2_alpha)
        return {**layer_metrics, **decoding}

    abtt_out: dict[str, dict] = {}
    for k in abtt_ks:
        mu, v_top = fit_abtt(x_clean, k=int(k))
        x_abtt = apply_abtt(emb_49, mu, v_top)
        abtt_out[str(int(k))] = _eval_transformed(x_abtt)

    zca_out: dict[str, dict] = {}
    for eps in zca_eps:
        mu, vt, inv_sqrt = fit_zca(x_clean, eps=float(eps))
        x_zca = apply_zca(emb_49, mu, vt, inv_sqrt)
        zca_out[f"{eps:g}"] = _eval_transformed(x_zca)

    return {"abtt": abtt_out, "zca": zca_out}


def _load_clean_geirhos_embeddings(
    clean_manifest_path: Path | str,
    clean_embeddings_dir: Path | str,
) -> dict[str, dict[str, np.ndarray]]:
    """Read strictly clean-ImageNetV2 embeddings from outputs/geirhos/embeddings."""
    mpath = Path(clean_manifest_path).resolve()
    emb_dir = Path(clean_embeddings_dir).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(mpath)
    rows = manifest.get("images", [])
    image_ids = [r["image_id"] for r in rows]
    clean_idx = [i for i, r in enumerate(rows) if r["dataset"] == "clean"]
    if not clean_idx:
        raise ValueError(f"No clean images found in {mpath}")

    clean_by_ckpt: dict[str, dict[str, np.ndarray]] = {}
    for family in FAMILIES:
        for variant in VARIANTS:
            cname = checkpoint_name(family, variant)
            npz_path = emb_dir / f"{cname}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing clean Geirhos embedding cache: {npz_path}")
            with np.load(npz_path, allow_pickle=False) as saved:
                if saved["manifest_sha256"].item() != manifest_sha:
                    raise ValueError(f"Clean manifest SHA mismatch in {npz_path}")
                if saved["image_ids"].tolist() != image_ids:
                    raise ValueError(f"Clean image_ids order mismatch in {npz_path}")
                clean_by_ckpt[cname] = {
                    rep: np.asarray(saved[rep][clean_idx], dtype=np.float64)
                    for rep in REPRESENTATIONS
                }
    return clean_by_ckpt


def _human_baselines(
    subject_rt: np.ndarray,
    human_distance: np.ndarray,
    strata: dict[str, np.ndarray],
) -> dict:
    mean_g = float(np.mean(human_distance[strata["global_only"]]))
    mean_l = float(np.mean(human_distance[strata["local_only"]]))
    mean_b = float(np.mean(human_distance[strata["both"]]))
    mean_all = float(np.mean(human_distance))
    ratio = float(mean_g / mean_l)

    loo_rhos: list[float] = []
    n_subj = subject_rt.shape[1]
    for s in range(n_subj):
        subj_dist = 1.0 / subject_rt[:, s]
        rest_dist = 1.0 / np.delete(subject_rt, s, axis=1).mean(axis=1)
        loo_rhos.append(spearman_corr(subj_dist, rest_dist))

    return {
        "n_subjects": int(n_subj),
        "n_pairs": {k: int(v.sum()) for k, v in strata.items()},
        "mean_distance": {
            "all": mean_all,
            "global_only": mean_g,
            "local_only": mean_l,
            "both": mean_b,
        },
        "global_to_local_dist_ratio": ratio,
        "leave_one_subject_out_spearman": {
            "mean": float(np.mean(loo_rhos)),
            "std": float(np.std(loo_rhos)),
            "per_subject": loo_rhos,
        },
    }


def _fmt(val: float | None, spec: str = ".3f") -> str:
    if val is None or not np.isfinite(val):
        return "nan"
    return format(val, spec)


def _format_summary_md(report: dict) -> str:
    h = report["human_baselines"]
    h_ratio = h["global_to_local_dist_ratio"]
    lines = [
        "# Jacob & Arun (49 Hierarchical Shapes) Mechanistic Probing Summary",
        "",
        f"- Stimuli: `{report['n_images']}` shapes (`7 global x 7 local`), `{report['n_pairs']}` unordered pairs",
        f"- Pair strata: `all={h['n_pairs']['all']}`, `global_only={h['n_pairs']['global_only']}`, "
        f"`local_only={h['n_pairs']['local_only']}`, `both={h['n_pairs']['both']}`",
        f"- Human baseline Global/Local distance ratio: `{_fmt(h_ratio, '.3f')}` "
        f"(mean LOO subject-rest Spearman rho=`{_fmt(h['leave_one_subject_out_spearman']['mean'], '.3f')}`)",
        "",
        "## Study 1: Layer Depth Progression (`L0..L11` -> `pre_logits` + `triplet_logits`)",
        "",
    ]

    for family in FAMILIES:
        fam = report["families"][family]
        for pool in fam["pools"]:
            lines.extend([
                f"### `{family}` / `{pool}` (plus `pre_logits`, `triplet_logits`)",
                "",
                "| Layer | Variant | rho(All) | rho(Global) | rho(Local) | rho(Both) | G/L Ratio | RSA G-Eff | RSA L-Eff | RSA G-L | PR (unit) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for layer_name in (*LAYERS, *REPRESENTATIONS):
                pkey = layer_name if layer_name in REPRESENTATIONS else pool
                for variant in VARIANTS:
                    entry = fam["study1"][variant]["layers"][layer_name][pkey]
                    sp = entry["spearman"]
                    rsa = entry["rsa"]
                    pr = entry["participation_ratio"]["unit_centered"]
                    lines.append(
                        f"| {layer_name} | {variant} | {_fmt(sp['all'])} | {_fmt(sp['global_only'])} | "
                        f"{_fmt(sp['local_only'])} | {_fmt(sp['both'])} | {_fmt(entry['global_to_local_dist_ratio'])} | "
                        f"{_fmt(rsa['global_effect'], '.4f')} | {_fmt(rsa['local_effect'], '.4f')} | "
                        f"{_fmt(rsa['global_minus_local'], '.4f')} | {_fmt(pr, '.2f')} |"
                    )
            lines.append("")

    lines.extend([
        "## Study 3: Context-Disjoint Linear Decoding, Principal Angles & Participation Ratio",
        "",
        "| Family | Rep | Variant | Global Acc | Local Acc | Mean Angle (deg) | Mean cos^2 | PR (centered) | PR (unit) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for family in FAMILIES:
        for rep in REPRESENTATIONS:
            for variant in VARIANTS:
                s3 = report["families"][family]["study3"][rep][variant]
                pa = s3["principal_angles"]
                pr = s3["participation_ratio"]
                lines.append(
                    f"| {family} | {rep} | {variant} | "
                    f"{_fmt(s3['global_decoding']['accuracy'])} | {_fmt(s3['local_decoding']['accuracy'])} | "
                    f"{_fmt(pa['mean_angle_deg'], '.2f')} | {_fmt(pa['mean_cos2_overlap'], '.4f')} | "
                    f"{_fmt(pr['centered'], '.2f')} | {_fmt(pr['unit_centered'], '.2f')} |"
                )

    lines.extend([
        "",
        "## Study 5A: Zero-Training Distance Fusion (`Base + lambda * (AligNet - UnAligNet)`)",
        "",
        "| Family | Rep | lambda | rho(All) | rho(Global) | rho(Local) | rho(Both) | G/L Ratio | NonPos |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for family in FAMILIES:
        for rep in REPRESENTATIONS:
            for lam_key, row in report["families"][family]["study5a"][rep].items():
                sp = row["spearman"]
                lines.append(
                    f"| {family} | {rep} | {lam_key} | {_fmt(sp['all'])} | {_fmt(sp['global_only'])} | "
                    f"{_fmt(sp['local_only'])} | {_fmt(sp['both'])} | "
                    f"{_fmt(row['global_to_local_dist_ratio'])} | {row['n_nonpositive']} |"
                )

    lines.extend([
        "",
        "## Study 5B: Zero-Shot Clean-ImageNetV2 ABTT & ZCA Whitening",
        "",
        "| Family | Rep | Variant | Transform | Param | rho(All) | rho(Global) | rho(Local) | G/L Ratio | Global Acc | Local Acc |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for family in FAMILIES:
        for rep in REPRESENTATIONS:
            for variant in VARIANTS:
                s5b = report["families"][family]["study5b"][rep][variant]
                for tname in ("abtt", "zca"):
                    for pkey, row in s5b[tname].items():
                        sp = row["spearman"]
                        lines.append(
                            f"| {family} | {rep} | {variant} | {tname} | {pkey} | "
                            f"{_fmt(sp['all'])} | {_fmt(sp['global_only'])} | {_fmt(sp['local_only'])} | "
                            f"{_fmt(row['global_to_local_dist_ratio'])} | "
                            f"{_fmt(row['global_decoding']['accuracy'])} | {_fmt(row['local_decoding']['accuracy'])} |"
                        )

    lines.append("")
    return "\n".join(lines)


def _extract_ja_layer_series(report: dict, family: str, variant: str, metric_key: str) -> list[float]:
    pool = "cls" if family == "dino" else "mean_patch"
    layers_dict = report["families"][family]["study1"][variant]["layers"]
    vals: list[float] = []
    for layer_key in (*LAYERS, "pre_logits"):
        pkey = "pre_logits" if layer_key == "pre_logits" else pool
        entry = layers_dict[layer_key][pkey]
        if metric_key == "rho_all":
            vals.append(float(entry["spearman"]["all"]))
        elif metric_key == "rho_global":
            vals.append(float(entry["spearman"]["global_only"]))
        elif metric_key == "rho_local":
            vals.append(float(entry["spearman"]["local_only"]))
        elif metric_key == "gl_ratio":
            vals.append(float(entry["global_to_local_dist_ratio"]))
        else:
            raise ValueError(f"Unknown metric key: {metric_key}")
    return vals


def _nice_bounds_and_ticks(
    values: list[float],
    ref_values: list[float],
    step: float,
    min_span: float,
) -> tuple[float, float, list[float]]:
    finite = [v for v in (*values, *ref_values) if np.isfinite(v)]
    if not finite:
        return -0.2, 0.8, [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
    lo = min(finite)
    hi = max(finite)
    pad = max(0.05, 0.08 * (hi - lo))
    ymin = math.floor((lo - pad) / step) * step
    ymax = math.ceil((hi + pad) / step) * step
    if ymax - ymin < min_span:
        center = 0.5 * (ymin + ymax)
        ymin = math.floor((center - 0.5 * min_span) / step) * step
        ymax = math.ceil((center + 0.5 * min_span) / step) * step
    n_steps = max(2, int(round((ymax - ymin) / step)))
    if n_steps > 7:
        step = step * 2.0
        ymin = math.floor((lo - pad) / step) * step
        ymax = math.ceil((hi + pad) / step) * step
        n_steps = max(2, int(round((ymax - ymin) / step)))
    ticks = [round(ymin + i * step, 4) for i in range(n_steps + 1)]
    return float(ymin), float(ticks[-1]), ticks


def plot_jacob_arun_layer_progression(report: dict, out_path: Path | str) -> Path:
    """Plot 2x4 layer-by-layer Jacob-Arun progression across L0..L11 and pre_logits."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    w_1x, h_1x = 1880, 965
    img = Image.new("RGB", (w_1x * SCALE, h_1x * SCALE), CANVAS_BG)
    draw = ImageDraw.Draw(img)

    _draw_text(
        draw,
        (w_1x / 2, 24),
        "Jacob & Arun (49 Shapes): Layer-by-Layer Mechanistic Progression",
        _font(25, bold=True),
        anchor="ma",
    )
    _draw_text(
        draw,
        (w_1x / 2, 60),
        "Unit-normalized Euclidean human-RT Spearman correlation & Global/Local distance ratio across L0–L11 and pre_logits",
        _font(14),
        fill=TEXT_MUTED,
        anchor="ma",
    )

    human_ratio = float(report["human_baselines"]["global_to_local_dist_ratio"])

    legend_items = [
        ("Base", VARIANT_COLORS["base"], "circle", False),
        ("UnAligNet", VARIANT_COLORS["unalignet"], "square", False),
        ("AligNet", VARIANT_COLORS["alignet"], "diamond", False),
        ("Human G/L ratio", HUMAN_COLOR, None, True),
        ("Head transition (L11 -> Pre)", AXIS_LINE, None, True),
    ]
    lx = 310.0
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
        lx += 36 + tw / SCALE + 34

    cols = [
        {"key": "rho_all", "title": "Human RT rho (All)", "human": None, "ref": 0.0, "step": 0.2, "min_span": 0.6},
        {"key": "rho_global", "title": "Human RT rho (Global-Only)", "human": None, "ref": 0.0, "step": 0.2, "min_span": 0.6},
        {"key": "rho_local", "title": "Human RT rho (Local-Only)", "human": None, "ref": 0.0, "step": 0.2, "min_span": 0.6},
        {"key": "gl_ratio", "title": "Global / Local Dist Ratio", "human": human_ratio, "ref": 1.0, "step": 0.2, "min_span": 0.6},
    ]

    # Compute shared column bounds across both rows so DINO and SigLIP share identical Y scales.
    for col in cols:
        all_vals: list[float] = []
        for fam in ("dino", "siglip"):
            for var in VARIANT_ORDER:
                all_vals.extend(_extract_ja_layer_series(report, fam, var, col["key"]))
        refs = [col["ref"]]
        if col["human"] is not None:
            refs.append(col["human"])
        ymin, ymax, yticks = _nice_bounds_and_ticks(all_vals, refs, step=col["step"], min_span=col["min_span"])
        col["ymin"] = ymin
        col["ymax"] = ymax
        col["yticks"] = yticks

    left_margin = 104.0
    col_w = 386.0
    col_gap = 52.0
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
                _draw_text(draw, ((left + right) / 2, col_header_y), col["title"], _font(14, bold=True), anchor="md")

            ymin, ymax = float(col["ymin"]), float(col["ymax"])
            for yt in col["yticks"]:
                yy = _map_y(float(yt), ymin, ymax, top + 12, bottom - 12)
                draw.line([(left * SCALE, yy * SCALE), (right * SCALE, yy * SCALE)], fill=GRID_LINE, width=SCALE)
                _draw_text(draw, (left - 8, yy), f"{yt:.2f}", _font(12), fill=TEXT_MUTED, anchor="rm")

            # Reference line (0.0 for rho, 1.0 for ratio)
            y_ref = _map_y(float(col["ref"]), ymin, ymax, top + 12, bottom - 12)
            _draw_dashed_segment(draw, left, y_ref, right, y_ref, AXIS_LINE, width=1.3, dash=5, gap=4)

            # Vertical head transition line
            _draw_dashed_segment(draw, head_x, top + 2, head_x, bottom - 2, AXIS_LINE, width=1.4, dash=5, gap=4)

            # Human ratio line on column 4
            if col["human"] is not None:
                yh = _map_y(float(col["human"]), ymin, ymax, top + 12, bottom - 12)
                _draw_dashed_segment(draw, left, yh, right, yh, HUMAN_COLOR, width=2.0, dash=7, gap=5)
                near_top = (yh - (top + 12)) < 26.0
                _draw_text(
                    draw,
                    (left + 8, yh + 5 if near_top else yh - 4),
                    f"Human {col['human']:.2f}",
                    _font(12, bold=True),
                    fill=HUMAN_COLOR,
                    anchor=("la" if near_top else "ld"),
                )

            for var in VARIANT_ORDER:
                vals = _extract_ja_layer_series(report, family, var, col["key"])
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
                draw.line([(tx * SCALE, bottom * SCALE), (tx * SCALE, (bottom + 5) * SCALE)], fill=AXIS_LINE, width=SCALE)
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


def run_analysis(
    manifest_path: Path | str,
    out_dir: Path | str,
    clean_manifest_path: Path | str,
    clean_embeddings_dir: Path | str,
    l2_alpha: float = DEFAULT_SUBSPACE_ALPHA,
) -> dict:
    """Execute Studies 1, 3, and 5 across all 6 checkpoints and write report, summary, and plot."""
    manifest, rows, pairs, subject_rt, human_distance, labels = load_prepared_data(manifest_path)
    manifest_sha = sha256_file(manifest_path)
    image_ids = [int(r["image_id"]) for r in rows]
    strata = build_pair_strata(pairs, labels)
    human_baselines = _human_baselines(subject_rt, human_distance, strata)
    human_ratio = float(human_baselines["global_to_local_dist_ratio"])

    out_root = Path(out_dir).resolve()
    emb_dir = out_root / "embeddings"
    out_root.mkdir(parents=True, exist_ok=True)

    clean_by_ckpt = _load_clean_geirhos_embeddings(clean_manifest_path, clean_embeddings_dir)

    caches: dict[str, dict[str, np.ndarray]] = {}
    emb_hashes: dict[str, str] = {}
    for family in FAMILIES:
        expected_keys = _expected_extract_keys(family)
        for variant in VARIANTS:
            cname = checkpoint_name(family, variant)
            npz_path = emb_dir / f"{cname}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing Jacob-Arun embedding cache: {npz_path}")
            emb_hashes[cname] = sha256_file(npz_path)
            with np.load(npz_path, allow_pickle=False) as saved:
                if saved["manifest_sha256"].item() != manifest_sha:
                    raise ValueError(f"Manifest SHA mismatch in {npz_path}")
                if saved["image_ids"].tolist() != image_ids:
                    raise ValueError(f"Image ID order mismatch in {npz_path}")
                caches[cname] = {
                    k: np.asarray(saved[k], dtype=np.float64) for k in expected_keys
                }

    families_out: dict[str, dict] = {}
    for family in FAMILIES:
        pools = FAMILY_POOLS[family]
        study1_out: dict[str, dict] = {}
        for variant in VARIANTS:
            cname = checkpoint_name(family, variant)
            ckpt_embs = caches[cname]
            layers_out: dict[str, dict] = {}
            for layer_name in LAYERS:
                layers_out[layer_name] = {
                    pool: evaluate_layer_embedding(
                        ckpt_embs[f"{layer_name}__{pool}"],
                        pairs=pairs,
                        human_distance=human_distance,
                        strata=strata,
                        human_ratio=human_ratio,
                    )
                    for pool in pools
                }
            for rep in REPRESENTATIONS:
                layers_out[rep] = {
                    rep: evaluate_layer_embedding(
                        ckpt_embs[rep],
                        pairs=pairs,
                        human_distance=human_distance,
                        strata=strata,
                        human_ratio=human_ratio,
                    )
                }
            study1_out[variant] = {"layers": layers_out}

        study3_out: dict[str, dict] = {}
        study5a_out: dict[str, dict] = {}
        study5b_out: dict[str, dict] = {}
        for rep in REPRESENTATIONS:
            embs_by_var = {v: caches[checkpoint_name(family, v)][rep] for v in VARIANTS}
            study3_out[rep] = {
                v: evaluate_subspace_geometry(embs_by_var[v], labels, l2_alpha=l2_alpha)
                for v in VARIANTS
            }
            study5a_out[rep] = evaluate_study5a_fusion(
                embs_by_var=embs_by_var,
                pairs=pairs,
                human_distance=human_distance,
                strata=strata,
                human_ratio=human_ratio,
            )
            study5b_out[rep] = {
                v: evaluate_study5b_clean_transforms(
                    emb_49=embs_by_var[v],
                    x_clean=clean_by_ckpt[checkpoint_name(family, v)][rep],
                    pairs=pairs,
                    labels=labels,
                    human_distance=human_distance,
                    strata=strata,
                    human_ratio=human_ratio,
                    l2_alpha=l2_alpha,
                )
                for v in VARIANTS
            }

        families_out[family] = {
            "pools": list(pools),
            "study1": study1_out,
            "study3": study3_out,
            "study5a": study5a_out,
            "study5b": study5b_out,
        }

    report = _json_safe(
        {
            "schema_version": 1,
            "source": manifest["source"],
            "source_sha256": manifest["source_sha256"],
            "manifest_sha256": manifest_sha,
            "clean_manifest_sha256": sha256_file(clean_manifest_path),
            "embedding_sha256": emb_hashes,
            "n_images": 49,
            "n_pairs": 1176,
            "human_baselines": human_baselines,
            "families": families_out,
        }
    )

    report_path = out_root / "report.json"
    summary_path = out_root / "summary.md"
    fig_path = out_root / "figures" / "jacob_arun_layer_progression.png"

    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary_path.write_text(_format_summary_md(report), encoding="utf-8")
    plot_jacob_arun_layer_progression(report, fig_path)
    print(f"[analyze] Wrote {report_path}, {summary_path}, and {fig_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_prep = subparsers.add_parser("prepare", help="Download/parse L2_VSmain.mat into 49 PNGs & human.npz")
    p_prep.add_argument("--out", type=Path, default=Path("outputs/jacob_arun_mechanistic/data"))

    p_ext = subparsers.add_parser("extract", help="Extract layer and head embeddings for one checkpoint")
    p_ext.add_argument("--manifest", type=Path, default=Path("outputs/jacob_arun_mechanistic/data/manifest.json"))
    p_ext.add_argument("--out", type=Path, default=Path("outputs/jacob_arun_mechanistic"))
    p_ext.add_argument("--family", choices=tuple(FAMILIES), required=True)
    p_ext.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    p_ext.add_argument("--models", type=Path, default=Path("models"))
    p_ext.add_argument("--batch-size", type=int, default=16)
    p_ext.add_argument("--overwrite", action="store_true")

    p_ana = subparsers.add_parser("analyze", help="Run Studies 1, 3, and 5 and write report/summary/figure")
    p_ana.add_argument("--manifest", type=Path, default=Path("outputs/jacob_arun_mechanistic/data/manifest.json"))
    p_ana.add_argument("--out", type=Path, default=Path("outputs/jacob_arun_mechanistic"))
    p_ana.add_argument("--clean-manifest", type=Path, default=Path("outputs/geirhos/data/manifest.json"))
    p_ana.add_argument("--clean-embeddings", type=Path, default=Path("outputs/geirhos/embeddings"))
    p_ana.add_argument("--l2-alpha", type=float, default=DEFAULT_SUBSPACE_ALPHA)

    p_plot = subparsers.add_parser("plot", help="Render jacob_arun_layer_progression.png from report.json")
    p_plot.add_argument("--report", type=Path, default=Path("outputs/jacob_arun_mechanistic/report.json"))
    p_plot.add_argument("--out", type=Path, default=Path("outputs/jacob_arun_mechanistic/figures"))

    args = parser.parse_args()
    if args.command == "prepare":
        prepare_data(args.out)
    elif args.command == "extract":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        cmd_extract(args)
    elif args.command == "analyze":
        run_analysis(
            manifest_path=args.manifest,
            out_dir=args.out,
            clean_manifest_path=args.clean_manifest,
            clean_embeddings_dir=args.clean_embeddings,
            l2_alpha=args.l2_alpha,
        )
    else:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        out_path = Path(args.out)
        if out_path.suffix.lower() != ".png":
            out_path = out_path / "jacob_arun_layer_progression.png"
        plot_jacob_arun_layer_progression(report, out_path)
        print(f"[plot] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
