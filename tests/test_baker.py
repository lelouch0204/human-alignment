import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from human_alignment import baker


class BakerTests(unittest.TestCase):
    def fixture(self, root):
        rows, vectors = [], []
        for category, vector in [('a', [1., 0.]), ('b', [0., 1.])]:
            for condition in ('reference',) + baker.CONDITIONS:
                i = len(rows)
                path = root / f'{i}.bin'
                path.write_bytes(f'fixture-{i}'.encode())
                rows.append(dict(image_id=str(i), category=category,
                    split='reference' if condition == 'reference' else 'test',
                    source_id=category + ('-ref' if condition == 'reference' else '-test'),
                    condition=condition, path=path.name, sha256=baker.digest(path),
                    provenance='synthetic validation fixture'))
                vectors.append(vector[::-1] if condition == 'global_disrupted' else vector)
        manifest = root / 'manifest.json'
        manifest.write_text(json.dumps(dict(schema_version=1, images=rows,
            dataset_provenance='synthetic', source_audit='synthetic disjoint sources',
            manipulation_protocol='known synthetic vectors')))
        return manifest, np.asarray(vectors)

    def test_cost_and_distance_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, x = self.fixture(Path(tmp))
            _, _, values, predictions = baker.evaluate(x, baker.validate_manifest(manifest))
            np.testing.assert_allclose(values, np.tile([1, 0, 1, 1, 0, 1, 1, 0, 1], (2, 1)))
            self.assertEqual(sum(p['correct'] for p in predictions), 4)

    def test_missing_condition_and_source_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, _ = self.fixture(Path(tmp))
            data = json.loads(manifest.read_text())
            original = manifest.read_text()
            data['images'].pop()
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'all three'):
                baker.validate_manifest(manifest)
            data = json.loads(original)
            data['images'][0]['source_id'] = data['images'][1]['source_id']
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'Source reused'):
                baker.validate_manifest(manifest)

    def test_paired_bootstrap_and_category_weighting(self):
        values = np.zeros((3, 3, len(baker.METRICS)))
        values[:2, 2, :] = 1
        report = baker.summarize(values, ['a', 'a', 'b'], draws=20)
        self.assertEqual(report['intact_accuracy']['alignet_minus_unalignet'], .5)
        self.assertEqual(report['intact_accuracy']['ci95'], [.5, .5])

    def test_cache_analysis_and_order_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, x = self.fixture(root)
            rows = baker.validate_manifest(manifest)
            for family in baker.FAMILIES:
                for variant in baker.VARIANTS:
                    np.savez(root / f'{family}_{variant}.npz', pre_logits=x,
                        image_ids=[r['image_id'] for r in rows],
                        manifest_sha256=baker.digest(manifest))
            args = argparse.Namespace(out=root, manifest=manifest,
                representation='pre_logits', bootstrap=20)
            baker.analyze(args, rows)
            report = json.loads((root / 'analysis_pre_logits/report.json').read_text())
            self.assertEqual(report['results']['dino']['global_cost']['ci95'], [0., 0.])
            np.savez(root / 'dino_base.npz', pre_logits=x,
                image_ids=[r['image_id'] for r in rows][::-1],
                manifest_sha256=baker.digest(manifest))
            with self.assertRaisesRegex(ValueError, 'IDs/order'):
                baker.analyze(args, rows)


if __name__ == '__main__':
    unittest.main()
