"""Prepare a pinned Baker-inspired silhouette extension; no model inference."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import cv2
import numpy as np
from PIL import Image, ImageDraw
from human_alignment.clean_recognition import digest

REVISION = '2dfe5d753d61ae51f7569043d74459a848558248'
ROOT = f'https://raw.githubusercontent.com/mindset-vision/mindset-vision/{REVISION}/'
CATEGORIES = ('bear', 'bunny', 'cat', 'elephant', 'frog', 'lizard', 'tiger', 'turtle', 'wolf')
SIZE = 896


def fetch(item):
    url, path = item
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urlopen(url, timeout=60) as response:
                    value = response.read()
                temporary = path.with_suffix('.partial')
                temporary.write_bytes(value)
                temporary.replace(path)
                break
            except Exception:
                if attempt == 2:
                    raise
    return path


def cropped(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot decode {path}')
    mask = (image < 128).astype(np.uint8)
    y, x = np.where(mask)
    if not len(y):
        raise ValueError(f'Empty mask {path}')
    return mask[y.min():y.max()+1, x.min():x.max()+1]


def canvas(mask, scale):
    h, w = mask.shape
    resized = cv2.resize(mask, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_NEAREST)
    h, w = resized.shape
    result = np.zeros((SIZE, SIZE), np.uint8)
    result[(SIZE-h)//2:(SIZE-h)//2+h, (SIZE-w)//2:(SIZE-w)//2+w] = resized
    return result


def serrate(mask, amplitude=10., wavelength=32.):
    # Units are at 896 pixels: amplitude=2.5 and wavelength=8 at 224 pixels.
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    result = np.zeros_like(mask)
    for contour, info in zip(contours, hierarchy[0]):
        if info[3] != -1:
            continue
        points = contour[:, 0, :].astype(float)
        closed = np.vstack([points, points[0]])
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
        if arc[-1] < 2*wavelength:
            cv2.drawContours(result, [contour], -1, 1, -1)
            continue
        distance = np.arange(0, arc[-1], 2.)
        p = np.column_stack([np.interp(distance, arc, closed[:, k]) for k in range(2)])
        tangent = np.roll(p, -3, axis=0) - np.roll(p, 3, axis=0)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        cycles = max(1, round(arc[-1]/wavelength))
        phase = (distance / arc[-1] * cycles) % 1
        triangle = 4*np.abs(phase-.5)-1
        changed = np.rint(p + amplitude*triangle[:, None]*normal).astype(np.int32)
        cv2.fillPoly(result, [changed], 1)
    # Keep original holes; the intervention targets external bounding contours.
    for contour, info in zip(contours, hierarchy[0]):
        if info[3] != -1:
            cv2.drawContours(result, [contour], -1, 0, -1)
    return result


def save(mask, path):
    image = Image.fromarray((255*(1-mask)).astype(np.uint8)).convert('RGB')
    image.resize((448, 448), Image.Resampling.LANCZOS).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/baker/data'))
    args = parser.parse_args()
    out = args.out
    if (out/'manifest_final.json').exists():
        raise FileExistsError('Prepared data already exists; preserve this frozen split')
    out.mkdir(parents=True, exist_ok=True)
    inputs = []
    for category in CATEGORIES:
        for number in range(1, 41):
            for condition in ('original', 'frankenstein'):
                relative = f'mindset/assets/global_change/{condition}/{category}/{category}{number}.jpg'
                inputs.append((ROOT+relative, out/'raw'/condition/category/f'{category}{number}.jpg'))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, inputs))
    images = out/'images'
    images.mkdir(exist_ok=True)
    sets = {'pilot': [], 'final': []}
    qc = []
    # Deduplicate before splitting, so a repeated silhouette cannot leak across sets.
    groups = {}
    for category in CATEGORIES:
        for number in range(1, 41):
            original = cropped(out/'raw/original'/category/f'{category}{number}.jpg')
            key = hashlib.sha256(str(original.shape).encode()+original.tobytes()).hexdigest()
            groups.setdefault(key, []).append((category, number))
    eligible = {category: [] for category in CATEGORIES}
    duplicates = []
    for group in groups.values():
        if len({category for category, _ in group}) != 1:
            duplicates.append(dict(reason='conflicting category', excluded=group))
            continue
        category, number = group[0]
        eligible[category].append(number)
        if len(group) > 1:
            duplicates.append(dict(reason='identical cropped mask', kept=group[0], excluded=group[1:]))
    print('Duplicate audit:', duplicates, flush=True)
    source_records = []
    rng = np.random.default_rng(2026)
    for category in CATEGORIES:
        if len(eligible[category]) < 20:
            raise ValueError(f'Too few independent sources in {category}')
        order = rng.permutation(sorted(eligible[category])).tolist()
        references, pilot = set(order[:10]), set(order[10:15])
        for number in sorted(eligible[category]):
            source = f'{category}{number}'
            original_path = out/'raw/original'/category/f'{source}.jpg'
            global_path = out/'raw/frankenstein'/category/f'{source}.jpg'
            original, global_mask = cropped(original_path), cropped(global_path)
            scale = 720/max(*original.shape, *global_mask.shape)
            intact = canvas(original, scale)
            subset = 'reference' if number in references else ('pilot' if number in pilot else 'final')
            masks = {'reference': intact} if subset == 'reference' else {
                'intact': intact, 'global_disrupted': canvas(global_mask, scale),
                'local_disrupted': serrate(intact)}
            source_records.append(dict(source_id=source, subset=subset,
                original_sha256=digest(original_path), global_sha256=digest(global_path), scale=scale))
            for condition, mask in masks.items():
                path = images/f'{source}-{condition}.png'
                save(mask, path)
                row = dict(image_id=path.stem, source_id=source, category=category,
                    split='reference' if subset == 'reference' else 'test', condition=condition,
                    path=str(path.relative_to(out)), sha256=digest(path),
                    provenance=f'MindSet {REVISION}; source {source}; subset {subset}; see preparation.json')
                for destination in (('pilot','final') if subset == 'reference' else (subset,)):
                    sets[destination].append(row)
                qc.append(dict(source_id=source, subset=subset, condition=condition,
                    foreground_pixels=int(mask.sum()), touches_border=bool(
                        mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())))
    protocol = dict(schema_version=1,
        dataset_provenance=f'MindSet public Baker-Elder 2022 assets at {REVISION}; filenames pair conditions; this is a 2018-inspired extension with newly generated local contours',
        source_audit='Disjoint source filenames across 10 reference, 5 pilot, remaining final objects per category; exact cropped-mask duplicates excluded before splitting; near-duplicate identity and semantic preservation require visual review',
        manipulation_protocol='Frankenstein global condition supplied by source. Same per-pair pixel scale and centered 896 canvas, max pair extent 720. External contours perturbed by periodic triangular normal offsets amplitude 10, wavelength ~32, arc step 2; holes retained. Render 448 LANCZOS. Seed 2026. No human validation; see preparation.json and QC sheets.')
    for subset, rows in sets.items():
        (out/f'manifest_{subset}.json').write_text(json.dumps(dict(**protocol, images=rows), indent=2)+'\n')
    (out/'preparation.json').write_text(json.dumps(dict(revision=REVISION,
        generator_sha256=digest(__file__), duplicates=duplicates, sources=source_records, qc=qc,
        numpy=np.__version__, opencv=cv2.__version__, seed=2026), indent=2)+'\n')
    # All test sources shown after 224px cubic resize, the common export size.
    # Actual signature dimensions still must be checked at inference.
    for category in CATEGORIES:
        tests = [r for r in source_records if r['source_id'].startswith(category) and r['subset'] != 'reference']
        sheet = Image.new('RGB', (3*224, len(tests)*246), 'white')
        draw = ImageDraw.Draw(sheet)
        for y, record in enumerate(tests):
            draw.text((4,y*246), record['source_id']+' '+record['subset'], fill='black')
            for x, condition in enumerate(('intact','global_disrupted','local_disrupted')):
                array = cv2.imread(str(images/f"{record['source_id']}-{condition}.png"))
                rendered = cv2.resize(array, (224,224), interpolation=cv2.INTER_CUBIC)
                sheet.paste(Image.fromarray(rendered[:,:,::-1]), (x*224,y*246+22))
        sheet.save(out/f'qc-{category}.jpg')
    print({name: len(rows) for name, rows in sets.items()}, flush=True)


if __name__ == '__main__':
    main()
