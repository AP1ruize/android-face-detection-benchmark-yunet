import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('evaluate_public', Path(__file__).resolve().parents[1] / 'tools' / 'evaluate_public.py')
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)

class EvaluationTests(unittest.TestCase):
    def test_matching_is_one_to_one_and_confidence_ordered(self):
        truth = [[0, 0, 10, 10]]
        predictions = [[0, 0, 10, 10, .9], [0, 0, 10, 10, .8], [20, 20, 2, 2, .7]]
        self.assertEqual(e.counts(predictions, truth), (1, 2, 0))
        self.assertEqual(e.counts([], truth), (0, 0, 1))

    def test_group_summary_scales_normalized_boxes(self):
        selected = [{'id': 'a', 'group': 'face', 'split': 'eval', 'boxes': [[.1, .2, .2, .3]]}]
        rows = [{'id': 'a', 'width': 100, 'height': 200, 'boxes': [[10, 40, 20, 60, .95]], 'inference_seconds': .01}]
        group = e.summarize(rows, selected)['face']
        self.assertEqual((group['tp'], group['fp'], group['fn']), (1, 0, 0))
        self.assertEqual(group['mean_inference_ms'], 10)

    def test_resume_discards_partial_final_record(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'r.jsonl'
            path.write_bytes(b'{"id":"a"}\n{"id":')
            self.assertEqual(e.completed(path), [{'id': 'a'}])
            self.assertEqual(path.read_bytes(), b'{"id":"a"}\n')

if __name__ == '__main__':
    unittest.main()
