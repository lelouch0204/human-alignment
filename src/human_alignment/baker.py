"""Baker-inspired matched global/local disruption evaluation on frozen encoders."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from human_alignment.clean_recognition import digest, unit, embed, FAMILIES, VARIANTS

CONDITIONS = ('intact', 'global_disrupted', 'local_disrupted')
METRICS = ('intact_accuracy', 'global_accuracy', 'local_accuracy',
           'global_cost', 'local_cost', 'global_minus_local_cost',
           'global_distance', 'local_distance', 'global_minus_local_distance')


def validate_manifest(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if data.get('schema_version') != 1:
        raise ValueError('Expected schema_version 1')
    for key in ('dataset_provenance', 'source_audit', 'manipulation_protocol'):
        if not data.get(key):
            raise ValueError(f'Document {key}')
    rows = data['images']
    ids, hashes, sources, tests = set(), set(), {}, {}
    categories = {'reference': set(), 'test': set()}
    for original in rows:
        row = original
        if not row['image_id'] or row['image_id'] in ids:
            raise ValueError('Empty or duplicate image_id')
        ids.add(row['image_id'])
        split, category, source = row['split'], row['category'], row['source_id']
        if split not in categories or not category or not source or not row.get('provenance'):
            raise ValueError('Invalid split, category, source_id, or provenance')
        categories[split].add(category)
        previous = sources.setdefault(source, (split, category))
        if previous != (split, category):
            raise ValueError('Source reused across splits or categories')
        condition = row['condition']
        if split == 'reference':
            if condition != 'reference':
                raise ValueError('Reference rows require reference condition')
        else:
            if condition not in CONDITIONS:
                raise ValueError('Unknown test condition')
            seen = tests.setdefault(source, set())
            if condition in seen:
                raise ValueError('Duplicate condition for source; use separate manifests for severities')
            seen.add(condition)
        image = (path.parent / row['path']).resolve()
        actual = digest(image)
        if actual != row['sha256']:
            raise ValueError(f'Image hash mismatch: {image}')
        if actual in hashes:
            raise ValueError('Duplicate image bytes; check no-op manipulations and split leakage')
        hashes.add(actual)
        row['_path'] = str(image)
    if len(categories['test']) < 2 or categories['test'] != categories['reference']:
        raise ValueError('At least two categories, present in both splits, are required')
    if any(conditions != set(CONDITIONS) for conditions in tests.values()):
        raise ValueError('Every test source needs all three conditions')
    return rows


def evaluate(x, rows):
    x = np.asarray(x)
    if x.ndim != 2 or len(x) != len(rows):
        raise ValueError('Embedding dimensions do not match manifest')
    normalized = unit(x)
    categories = sorted({r['category'] for r in rows})
    prototypes = unit(np.stack([x[[i for i, r in enumerate(rows)
        if r['split'] == 'reference' and r['category'] == c]].mean(axis=0)
        for c in categories]))
    scores = normalized @ prototypes.T
    # Exact ties count as incorrect, avoiding alphabetical tie-breaking benefits.
    unique = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) == 1
    predicted = np.asarray(categories)[scores.argmax(axis=1)]
    groups, predictions = {}, []
    for i, row in enumerate(rows):
        if row['split'] != 'test':
            continue
        groups.setdefault(row['source_id'], {})[row['condition']] = i
        predictions.append(dict(image_id=row['image_id'], source_id=row['source_id'],
            category=row['category'], condition=row['condition'],
            prediction=str(predicted[i]) if unique[i] else '__tie__',
            correct=int(unique[i] and predicted[i] == row['category'])))
    source_ids, labels, measurements = [], [], []
    for source, conditions in sorted(groups.items()):
        indices = [conditions[c] for c in CONDITIONS]
        label = rows[indices[0]]['category']
        a, g, l = [float(unique[i] and predicted[i] == label) for i in indices]
        dg = float(1 - normalized[indices[0]] @ normalized[indices[1]])
        dl = float(1 - normalized[indices[0]] @ normalized[indices[2]])
        measurements.append([a, g, l, a-g, a-l, l-g, dg, dl, dg-dl])
        source_ids.append(source)
        labels.append(label)
    return source_ids, labels, np.asarray(measurements), predictions


def summarize(values, labels, draws=5000, seed=2026):
    """values[source, variant, metric]; paired resampling within category."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    groups = [np.flatnonzero(labels == c) for c in sorted(set(labels))]
    estimate = np.mean([values[g].mean(axis=0) for g in groups], axis=0)
    boot = np.zeros((draws,) + values.shape[1:])
    for g in groups:
        # Loop limits memory independently of stimulus count and bootstrap size.
        for draw in range(draws):
            boot[draw] += values[rng.choice(g, len(g), replace=True)].mean(axis=0) / len(groups)
    results = {}
    for m, metric in enumerate(METRICS):
        delta = boot[:, 2, m] - boot[:, 1, m]
        results[metric] = {
            'by_variant': dict(zip(VARIANTS, estimate[:, m].tolist())),
            'alignet_minus_unalignet': float(estimate[2, m] - estimate[1, m]),
            'ci95': np.quantile(delta, [.025, .975]).tolist(),
        }
    return results


def analyze(args, rows):
    report, predictions, source_rows, checksums = {}, [], [], {}
    for family in FAMILIES:
        measurements = []
        for variant in VARIANTS:
            path = args.out / f'{family}_{variant}.npz'
            checksums[path.name] = digest(path)
            with np.load(path, allow_pickle=False) as saved:
                if saved['manifest_sha256'].item() != digest(args.manifest):
                    raise ValueError('Manifest/cache mismatch')
                if saved['image_ids'].tolist() != [r['image_id'] for r in rows]:
                    raise ValueError('Embedding image IDs/order mismatch')
                source_ids, labels, values, predicted = evaluate(saved[args.representation], rows)
            measurements.append(values)
            predictions.extend(dict(family=family, variant=variant, **p) for p in predicted)
            for source, label, metrics in zip(source_ids, labels, values):
                source_rows.append(dict(family=family, variant=variant, source_id=source,
                    category=label, **dict(zip(METRICS, metrics.tolist()))))
        report[family] = summarize(np.stack(measurements, axis=1), labels, args.bootstrap)
    result_dir = args.out / ('analysis_' + args.representation)
    if result_dir.exists():
        raise FileExistsError(f'Preserve existing results: {result_dir}')
    result_dir.mkdir()
    for name, records in [('predictions', predictions), ('source_metrics', source_rows)]:
        with (result_dir / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (result_dir / 'report.json').write_text(json.dumps(dict(
        representation=args.representation, manifest_sha256=digest(args.manifest),
        analysis_sha256=digest(__file__), embedding_sha256=checksums,
        numpy_version=np.__version__, bootstrap_draws=args.bootstrap, seed=2026,
        uncertainty='Category-stratified paired source bootstrap; equal category weights; fixed references/categories/checkpoints; exploratory intervals without multiplicity correction',
        results=report), indent=2) + '\n')
    print(f'Wrote {result_dir}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('validate', 'embed', 'analyze'))
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=Path('outputs/baker'))
    parser.add_argument('--family', choices=FAMILIES)
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--models', default='models')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--bootstrap', type=int, default=5000)
    parser.add_argument('--representation', choices=('pre_logits', 'triplet_logits'), default='pre_logits')
    args = parser.parse_args()
    if min(args.batch_size, args.bootstrap) < 1:
        parser.error('Batch size and bootstrap draws must be positive')
    if args.command == 'embed' and (not args.family or not args.variant):
        parser.error('embed requires --family and --variant')
    rows = validate_manifest(args.manifest)
    if args.command == 'validate':
        print(f'Validated {len(rows)} images; visual/provenance audit is still required.')
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == 'embed':
        target = args.out / f'{args.family}_{args.variant}.npz'
        if target.exists():
            raise FileExistsError(f'Preserve existing cache: {target}')
        embed(args, rows)
    else:
        analyze(args, rows)


if __name__ == '__main__':
    main()
