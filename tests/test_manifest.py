"""Synthetic public runs. No dataset, model, network or device access."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import evaluate_public as evaluator
import run_manifest


class ManifestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / 'model.onnx'
        self.model.write_bytes(b'synthetic')
        self.labels = self.root / 'selected.json'
        self.labels.write_text(json.dumps([
            {'id': name, 'split': 'eval', 'group': 'ordinary', 'boxes': []}
            for name in ('a', 'b')
        ]))
        self.jpg = cv2.imencode('.jpg', np.zeros((6, 8, 3), np.uint8))[1].tobytes()
        for name in ('a', 'b'):
            (self.root / f'{name}.jpg').write_bytes(self.jpg)
        self.output = self.root / 'test.jsonl'
        self.metadata = self.root / 'test.meta.json'
        self.checkpoint = self.root / 'test.checkpoint.json'
        self.args = ['oi', '--model', str(self.model), '--backend', 'opencv',
                     '--selected', str(self.labels), '--images', str(self.root),
                     '--runs', str(self.root), '--name', 'test', '--workers', '1']
        self.detector = patch.object(evaluator, 'make_detector').start()
        self.addCleanup(patch.stopall)
        self.detector.return_value.detect.return_value = []
        patch('builtins.print').start()

    def evaluate(self):
        evaluator.main(self.args)

    def test_manifest_and_resume(self):
        self.evaluate()
        config = json.loads(self.metadata.read_bytes())
        self.assertNotIn(str(self.root), self.metadata.read_text())
        self.assertEqual(config['model_sha256'], run_manifest.digest(self.model))
        self.assertEqual(config['data']['labels_sha256'], run_manifest.digest(self.labels))
        self.assertEqual(config['expected'], 2)
        self.assertEqual(config['environment']['opencv'], cv2.__version__)
        self.assertIn('python/inference.py', config['source']['sha256'])
        self.assertIn('git', config['source'])
        self.assertEqual(json.loads(self.checkpoint.read_bytes())['count'], 2)
        self.evaluate()
        self.assertEqual(self.detector.return_value.detect.call_count, 2)
        self.assertEqual(json.loads((self.root / 'test.summary.json').read_bytes())['processed'], 2)

    def test_changed_inputs_and_environment_rejected(self):
        self.evaluate()
        original = self.output.read_bytes()
        for path in (self.model, self.root / 'a.jpg', self.labels):
            with self.subTest(path=path):
                content = path.read_bytes()
                path.write_bytes(content + b' ')
                with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                    self.evaluate()
                path.write_bytes(content)
        with patch.object(run_manifest, 'environment', return_value={'python': 'other'}):
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                self.evaluate()
        with patch.object(run_manifest, 'git_version', return_value={'revision': 'different'}):
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                self.evaluate()
        self.args[-1] = '2'
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            self.evaluate()
        self.assertEqual(self.output.read_bytes(), original)

    def test_interrupted_write_replays_only_uncommitted_record(self):
        real_write = run_manifest.atomic_json

        def interrupt(path, data):
            if path == self.checkpoint and data['count'] == 2:
                raise OSError('interrupted')
            real_write(path, data)

        with patch.object(run_manifest, 'atomic_json', side_effect=interrupt):
            with self.assertRaisesRegex(OSError, 'interrupted'):
                self.evaluate()
        first, second = self.output.read_bytes().splitlines(keepends=True)
        self.assertEqual(json.loads(self.checkpoint.read_bytes())['count'], 1)
        self.output.write_bytes(first + second[:6])
        self.evaluate()
        self.assertEqual(self.detector.return_value.detect.call_count, 3)
        self.assertEqual(len(self.output.read_bytes().splitlines()), 2)
        self.assertTrue(self.output.read_bytes().startswith(first))

    def test_corruption_is_rejected_without_rewriting_predictions(self):
        self.evaluate()
        data = self.output.read_bytes()
        first, second = data.splitlines(keepends=True)
        changed = json.loads(first)
        changed['width'] += 1
        for bad in (first, data[:-1], first + first, data + second, b'bad\n' + second,
                    run_manifest.encode(changed) + b'\n' + second):
            with self.subTest(bad=bad):
                self.output.write_bytes(bad)
                with self.assertRaises(ValueError):
                    self.evaluate()
                self.assertEqual(self.output.read_bytes(), bad)

    def test_legacy_and_incomplete_runs_rejected(self):
        self.output.write_bytes(b'')
        self.metadata.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'legacy'):
            self.evaluate()
        self.assertFalse(self.checkpoint.exists())
        self.assertEqual(self.metadata.read_bytes(), b'{}')

    def test_wider_archive_and_annotations_are_bound(self):
        archive = self.root / 'data.zip'
        annotations = self.root / 'eval_tools.zip'
        annotations.write_bytes(b'synthetic annotations')
        with zipfile.ZipFile(archive, 'w') as stream:
            stream.writestr('event/face.jpg', self.jpg)
        self.args[0] = 'wider'
        self.args.extend(['--zip', str(archive), '--annotations', str(annotations)])
        self.evaluate()
        data = json.loads(self.metadata.read_bytes())['data']
        self.assertEqual(data['archive_sha256'], run_manifest.digest(archive))
        self.assertEqual(data['annotations_sha256'], run_manifest.digest(annotations))
        annotations.write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            self.evaluate()
        annotations.write_bytes(b'synthetic annotations')
        with zipfile.ZipFile(archive, 'a') as stream:
            stream.writestr('extra', b'changed')
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            self.evaluate()

    def test_reject_path_like_image_ids(self):
        self.labels.write_text(json.dumps([{'id': '../a', 'split': 'eval'}]))
        with self.assertRaisesRegex(ValueError, 'Invalid Open Images ID'):
            self.evaluate()
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
