import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('evaluate_public', Path(__file__).resolve().parents[1] / 'tools' / 'evaluate_public.py')
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)

class EvaluationTests(unittest.TestCase):
    def test_ort_worker_uses_constructor_and_single_thread_options(self):
        args = SimpleNamespace(backend='ort', model=Path('synthetic.onnx'), size=320, score=0.9)
        with patch('onnxruntime.InferenceSession') as session:
            model_input = SimpleNamespace(shape=[1, 3, 320, 320], type='tensor(float16)')
            session.return_value.get_inputs.return_value = [model_input]
            detector = e.make_detector(args)
            self.assertIsInstance(detector, e.ORTDetector)
            self.assertEqual(detector.dtype, e.np.float16)
            options = session.call_args.kwargs['sess_options']
            self.assertEqual((options.intra_op_num_threads, options.inter_op_num_threads), (1, 1))
            self.assertEqual(session.call_args.kwargs['providers'], ['CPUExecutionProvider'])
            model_input.shape = [1, 3, 640, 640]
            with self.assertRaisesRegex(ValueError, 'does not match'):
                e.make_detector(args)

    def test_matching_is_one_to_one_and_confidence_ordered(self):
        from metrics import match

        self.assertIs(e.counts, match)
        predictions = [[3, 0, 10, 10, .2], [0, 0, 10, 10, .9]]
        truth = [[0, 0, 10, 10], [6, 0, 10, 10]]
        self.assertEqual(e.counts(predictions, truth), (2, 0, 0))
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
