"""Download and audit the core Geirhos model-vs-human datasets and ImageNetV2 clean set."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import tarfile
from urllib.request import urlopen

MVH_REVISION = "79ed7cd1d9ac3a114e71b6638f0a98bdd627316c"
MVH_RELEASE_BASE = "https://github.com/bethgelab/model-vs-human/releases/download/v0.1"
MVH_RAW_BASE = f"https://raw.githubusercontent.com/bethgelab/model-vs-human/{MVH_REVISION}/raw-data"
CORE_DATASETS = ("cue-conflict", "silhouette", "edge", "sketch")
HUMAN_SUBJECT_COUNTS = {
    "cue-conflict": 10,
    "silhouette": 10,
    "edge": 10,
    "sketch": 7,
}
IMAGENET_V2_URLS = {
    "matched-frequency": "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz",
    "top-images": "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-top-images.tar.gz",
}

CATEGORIES = (
    "airplane",
    "bear",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "car",
    "cat",
    "chair",
    "clock",
    "dog",
    "elephant",
    "keyboard",
    "knife",
    "oven",
    "truck",
)

# Exact 16-category ImageNet 0..999 index mapping from
# bethgelab/model-vs-human@79ed7cd1d9ac3a114e71b6638f0a98bdd627316c (human_categories.py).
IMAGENET_INDICES: dict[str, list[int]] = {
    "airplane": [404],
    "bear": [294, 295, 296, 297],
    "bicycle": [444, 671],
    "bird": [
        8, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 23, 24, 80, 81, 82, 83,
        87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 98, 99, 100, 127, 128, 129,
        130, 131, 132, 133, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145,
    ],
    "boat": [472, 554, 625, 814, 914],
    "bottle": [440, 720, 737, 898, 899, 901, 907],
    "car": [436, 511, 817],
    "cat": [281, 282, 283, 284, 285, 286],
    "chair": [423, 559, 765, 857],
    "clock": [409, 530, 892],
    "dog": [
        152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165,
        166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179,
        180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 193, 194,
        195, 196, 197, 198, 199, 200, 201, 202, 203, 205, 206, 207, 208, 209,
        210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
        224, 225, 226, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238,
        239, 240, 241, 243, 244, 245, 246, 247, 248, 249, 250, 252, 253, 254,
        255, 256, 257, 259, 261, 262, 263, 265, 266, 267, 268,
    ],
    "elephant": [385, 386],
    "keyboard": [508, 878],
    "knife": [499],
    "oven": [766],
    "truck": [555, 569, 656, 675, 717, 734, 864, 867],
}

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_CUE_CONFLICT_RE = re.compile(r"^([a-z]+)(\d+)-([a-z]+)(\d+)$")
_CATEGORY_SET = set(CATEGORIES)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_cue_conflict_filename(filename: str) -> dict:
    """Parse `<shape_cat><id>-<tex_cat><id>.png` into category and source metadata."""
    stem = Path(filename).stem
    match = _CUE_CONFLICT_RE.match(stem)
    if not match:
        raise ValueError(f"Invalid cue-conflict filename: {filename!r}")
    shape_cat, shape_num, tex_cat, tex_num = match.groups()
    if shape_cat not in _CATEGORY_SET or tex_cat not in _CATEGORY_SET:
        raise ValueError(f"Unknown category in cue-conflict filename: {filename!r}")
    return {
        "shape_category": shape_cat,
        "texture_category": tex_cat,
        "shape_source_id": f"{shape_cat}{shape_num}",
        "texture_source_id": f"{tex_cat}{tex_num}",
        "is_congruent": shape_cat == tex_cat,
    }


def extract_stimulus_filename(human_imagename: str) -> str:
    """Extract the underlying stimulus filename from a model-vs-human CSV `imagename`."""
    parts = human_imagename.split("_", 6)
    if len(parts) == 7:
        return parts[-1]
    return Path(human_imagename).name


def infer_category_from_path(path: Path) -> str:
    """Infer one of the 16 categories from parent directories or canonical stimulus stem."""
    for parent in path.parts[:-1]:
        if parent in _CATEGORY_SET:
            return parent
    canon_stem = Path(extract_stimulus_filename(path.name)).stem.lower()
    prefix_match = re.match(r"^([a-z]+)", canon_stem)
    if prefix_match and prefix_match.group(1) in _CATEGORY_SET:
        return prefix_match.group(1)
    raise ValueError(f"Cannot infer 16-way category from path: {path}")


def select_balanced_clean_images(
    records_by_cat: dict[str, list[dict]],
    max_per_class: int,
    seed: int,
) -> list[dict]:
    """Deduplicate by SHA-256 and round-robin sample across ImageNet class indices."""
    if max_per_class <= 0:
        raise ValueError("max_per_class must be positive")
    rng = random.Random(seed)
    seen_hashes: set[str] = set()
    selected: list[dict] = []

    for category in CATEGORIES:
        candidates = records_by_cat.get(category, [])
        by_idx: dict[int, list[dict]] = {}
        for rec in sorted(candidates, key=lambda r: (int(r["imagenet_class_idx"]), r["rel_path"])):
            digest = rec["sha256"]
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            by_idx.setdefault(int(rec["imagenet_class_idx"]), []).append(rec)

        if not by_idx:
            raise ValueError(f"No clean ImageNetV2 images found for category {category!r}")

        queues: list[list[dict]] = []
        for idx in sorted(by_idx):
            bucket = list(by_idx[idx])
            rng.shuffle(bucket)
            queues.append(bucket)

        chosen: list[dict] = []
        pos = 0
        while len(chosen) < max_per_class:
            progressed = False
            for q in queues:
                if pos < len(q):
                    chosen.append(q[pos])
                    progressed = True
                    if len(chosen) == max_per_class:
                        break
            if not progressed:
                break
            pos += 1

        selected.extend(chosen)
    return selected


def download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    """Download a URL atomically via a `.partial` temp file with 3 retries."""
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=timeout) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            if partial.stat().st_size == 0:
                raise RuntimeError(f"Empty download from {url}")
            partial.replace(dest)
            return dest
        except Exception:
            if partial.exists():
                partial.unlink()
            if attempt == 2:
                raise
    return dest


def _is_valid_image_member(name: str) -> bool:
    p = Path(name)
    if "__MACOSX" in p.parts or p.name.startswith("._"):
        return False
    return p.suffix.lower() in _IMAGE_EXTS


def extract_mvh_archive(archive: Path, dest_dir: Path) -> list[Path]:
    """Extract image files from a model-vs-human dataset tarball into `dest_dir`."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in dest_dir.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
    if existing:
        return existing

    extracted: list[Path] = []
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive, "r:*") as bundle:
        for member in bundle.getmembers():
            if not member.isfile() or not _is_valid_image_member(member.name):
                continue
            parts = [p for p in Path(member.name).parts if p not in (".", "")]
            # Strip top-level archive folder if present (e.g. `cue-conflict/cat/...`).
            rel_parts = parts[1:] if len(parts) > 1 else parts
            target = (dest_resolved / Path(*rel_parts)).resolve()
            if not target.is_relative_to(dest_resolved):
                raise RuntimeError(f"Unsafe tar member path: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = bundle.extractfile(member)
            if src is None:
                continue
            with src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(target)
    return sorted(extracted)


def extract_imagenet_v2_subset(
    archive: Path,
    split_name: str,
    dest_dir: Path,
    idx_to_cat: dict[int, str],
) -> list[dict]:
    """Stream ImageNetV2 tarball and extract only the 16 target categories."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    with tarfile.open(archive, "r:*") as bundle:
        for member in bundle:
            if not member.isfile() or not _is_valid_image_member(member.name):
                continue
            parent_name = Path(member.name).parent.name
            if not parent_name.isdigit():
                continue
            class_idx = int(parent_name)
            category = idx_to_cat.get(class_idx)
            if category is None:
                continue
            filename = f"{split_name}_{class_idx}_{Path(member.name).name}"
            target = dest_dir / category / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or target.stat().st_size == 0:
                src = bundle.extractfile(member)
                if src is None:
                    continue
                with src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
            records.append(
                {
                    "category": category,
                    "imagenet_class_idx": class_idx,
                    "v2_split": split_name,
                    "path": target,
                    "sha256": sha256_file(target),
                }
            )
    return records


def verify_human_csvs(csv_paths: list[Path], valid_filenames: set[str]) -> dict:
    """Verify every human trial maps cleanly to an extracted stimulus filename."""
    total_rows = 0
    na_rows = 0
    subjects: set[str] = set()
    for csv_path in sorted(csv_paths):
        with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"subj", "imagename", "category", "object_response"}
            if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
                raise ValueError(f"Unexpected CSV columns in {csv_path}: {reader.fieldnames}")
            for row in reader:
                total_rows += 1
                subjects.add(row["subj"])
                if row["object_response"].strip().lower() == "na":
                    na_rows += 1
                stim_name = extract_stimulus_filename(row["imagename"])
                if stim_name not in valid_filenames:
                    raise ValueError(
                        f"Human CSV {csv_path} references missing stimulus {stim_name!r} "
                        f"(from {row['imagename']!r})"
                    )
    return {
        "n_subjects": len(subjects),
        "n_rows": total_rows,
        "n_na_responses": na_rows,
    }


def _build_idx_to_cat() -> dict[int, str]:
    idx_to_cat: dict[int, str] = {}
    for cat, indices in IMAGENET_INDICES.items():
        for idx in indices:
            if idx in idx_to_cat:
                raise RuntimeError(f"Duplicate ImageNet index {idx} in {cat} and {idx_to_cat[idx]}")
            idx_to_cat[idx] = cat
    return idx_to_cat


def prepare_geirhos_data(
    out_dir: Path,
    v2_splits: list[str],
    max_clean_per_class: int,
    seed: int,
) -> dict:
    """Download, extract, audit, and write manifest.json for the Geirhos core suite."""
    out_dir = Path(out_dir).resolve()
    downloads_dir = out_dir / "downloads"
    mvh_dir = out_dir / "mvh"
    human_dir = out_dir / "human"
    clean_dir = out_dir / "clean_imagenetv2"
    out_dir.mkdir(parents=True, exist_ok=True)

    image_entries: list[dict] = []
    mvh_hashes: set[str] = set()
    human_csv_relpaths: dict[str, list[str]] = {}
    human_summary: dict[str, dict] = {}
    dataset_counts: dict[str, int] = {}

    for ds in CORE_DATASETS:
        print(f"[prepare] Downloading & extracting MVH dataset: {ds}", flush=True)
        archive = download_file(f"{MVH_RELEASE_BASE}/{ds}.tar.gz", downloads_dir / f"{ds}.tar.gz")
        files = extract_mvh_archive(archive, mvh_dir / ds)
        if not files:
            raise RuntimeError(f"No images extracted for {ds} from {archive}")

        ds_filenames: set[str] = set()
        for path in files:
            digest = sha256_file(path)
            mvh_hashes.add(digest)
            fname = extract_stimulus_filename(path.name)
            canon_stem = Path(fname).stem
            if fname in ds_filenames:
                raise RuntimeError(f"Duplicate filename {fname!r} inside dataset {ds}")
            ds_filenames.add(fname)
            rel_path = path.relative_to(out_dir).as_posix()

            if ds == "cue-conflict":
                meta = parse_cue_conflict_filename(fname)
                entry = {
                    "image_id": f"{ds}:{canon_stem}",
                    "dataset": ds,
                    "filename": fname,
                    "rel_path": rel_path,
                    "sha256": digest,
                    "category": meta["shape_category"],
                    "shape_category": meta["shape_category"],
                    "texture_category": meta["texture_category"],
                    "shape_source_id": meta["shape_source_id"],
                    "texture_source_id": meta["texture_source_id"],
                    "source_id": meta["shape_source_id"],
                    "is_congruent": meta["is_congruent"],
                }
            else:
                cat = infer_category_from_path(path)
                entry = {
                    "image_id": f"{ds}:{canon_stem}",
                    "dataset": ds,
                    "filename": fname,
                    "rel_path": rel_path,
                    "sha256": digest,
                    "category": cat,
                    "source_id": canon_stem,
                }
            image_entries.append(entry)
        dataset_counts[ds] = len(files)

        n_subj = HUMAN_SUBJECT_COUNTS[ds]
        ds_human_dir = human_dir / ds
        csv_paths: list[Path] = []
        for idx in range(1, n_subj + 1):
            csv_name = f"{ds}_subject-{idx:02d}_session_1.csv"
            csv_url = f"{MVH_RAW_BASE}/{ds}/{csv_name}"
            csv_paths.append(download_file(csv_url, ds_human_dir / csv_name))
        human_csv_relpaths[ds] = [p.relative_to(out_dir).as_posix() for p in sorted(csv_paths)]
        human_summary[ds] = verify_human_csvs(csv_paths, ds_filenames)

    idx_to_cat = _build_idx_to_cat()
    records_by_cat: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for split_name in v2_splits:
        print(f"[prepare] Downloading & filtering ImageNetV2 split: {split_name}", flush=True)
        v2_archive = download_file(
            IMAGENET_V2_URLS[split_name],
            downloads_dir / f"imagenetv2-{split_name}.tar.gz",
            timeout=300,
        )
        recs = extract_imagenet_v2_subset(v2_archive, split_name, clean_dir, idx_to_cat)
        for rec in recs:
            rec["rel_path"] = rec["path"].relative_to(out_dir).as_posix()
            records_by_cat[rec["category"]].append(rec)

    selected_clean = select_balanced_clean_images(records_by_cat, max_clean_per_class, seed)
    clean_per_cat = {c: 0 for c in CATEGORIES}
    for rec in selected_clean:
        if rec["sha256"] in mvh_hashes:
            raise RuntimeError(f"Clean ImageNetV2 image matches MVH test bytes: {rec['rel_path']}")
        cat = rec["category"]
        clean_per_cat[cat] += 1
        stem = Path(rec["rel_path"]).stem
        image_entries.append(
            {
                "image_id": f"clean:{stem}",
                "dataset": "clean",
                "filename": Path(rec["rel_path"]).name,
                "rel_path": rec["rel_path"],
                "sha256": rec["sha256"],
                "category": cat,
                "imagenet_class_idx": rec["imagenet_class_idx"],
                "v2_split": rec["v2_split"],
                "source_id": f"v2_{stem}",
            }
        )
    dataset_counts["clean"] = len(selected_clean)

    manifest = {
        "schema_version": 1,
        "provenance": {
            "model_vs_human_revision": MVH_REVISION,
            "model_vs_human_release": "v0.1",
            "imagenet_v2_splits": list(v2_splits),
            "max_clean_per_class": max_clean_per_class,
            "seed": seed,
        },
        "categories": list(CATEGORIES),
        "summary": {
            "dataset_counts": dataset_counts,
            "clean_per_category": clean_per_cat,
            "available_clean_per_category": {c: len(records_by_cat[c]) for c in CATEGORIES},
            "human": human_summary,
        },
        "human_csvs": human_csv_relpaths,
        "images": image_entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\nPrepared Geirhos manifest:", manifest_path)
    print("Dataset counts:", json.dumps(dataset_counts))
    print("Clean per category:", json.dumps(clean_per_cat))
    print("Human trials verified:", json.dumps(human_summary))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/geirhos/data"))
    parser.add_argument(
        "--v2-splits",
        nargs="+",
        choices=list(IMAGENET_V2_URLS),
        default=["matched-frequency", "top-images"],
    )
    parser.add_argument("--max-clean-per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    prepare_geirhos_data(
        out_dir=args.out,
        v2_splits=args.v2_splits,
        max_clean_per_class=args.max_clean_per_class,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
