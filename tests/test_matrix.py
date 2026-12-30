import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('run_matrix', Path(__file__).resolve().parents[1] / 'tools/run_matrix.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class MatrixTests(unittest.TestCase):
    def test_grid_and_summary(self):
        actions = list(m.commands(Path('runs'), 4))
        self.assertEqual(sum(kind == 'evaluate' for kind, _ in actions), 32)
        self.assertEqual(sum(kind == 'ap' for kind, _ in actions), 16)
        self.assertEqual(actions[-1][0], 'summary')
        self.assertIn('--require-complete', actions[-1][1])
        names = [cmd[cmd.index('--name') + 1] for kind, cmd in actions if kind == 'evaluate']
        self.assertEqual(len(set(names)), 32)
        self.assertIn('wider-cv-320', names)
        self.assertIn('oi-int8-640', names)
        for kind, cmd in actions:
            if kind == 'evaluate' and cmd[2] == 'wider':
                self.assertEqual(Path(cmd[cmd.index('--annotations') + 1]), m.ROOT / 'data/wider/eval_tools.zip')

    def test_dry_run_does_not_execute_or_check_data(self):
        with patch.object(m, 'check_wider') as check, patch.object(m.subprocess, 'run') as run, patch('builtins.print'):
            m.execute(Path('runs'), 4, True)
        check.assert_not_called()
        run.assert_not_called()

    def test_atomic_ap_and_failure_preserves_previous(self):
        with tempfile.TemporaryDirectory() as d:
            runs = Path(d)
            target = runs / 'wider-cv-320.ap.json'
            command = ['python', 'wider.py', str(runs / 'wider-cv-320.jsonl')]
            with patch.object(m, 'check_wider'), patch.object(m, 'commands', return_value=[('ap', command)]), patch.object(m.subprocess, 'run', return_value=subprocess.CompletedProcess(command, 0, '{"ap": {}}')), patch('builtins.print'):
                m.execute(runs, 1)
            self.assertEqual(json.loads(target.read_text()), {'ap': {}})
            with patch.object(m, 'check_wider'), patch.object(m, 'commands', return_value=[('ap', command)]), patch.object(m.subprocess, 'run', return_value=subprocess.CompletedProcess(command, 0, 'invalid')), patch('builtins.print'):
                with self.assertRaises(ValueError):
                    m.execute(runs, 1)
            self.assertEqual(json.loads(target.read_text()), {'ap': {}})
            self.assertEqual(list(runs.glob('*.tmp')), [])

    def test_wrong_digest_rejects_before_commands(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / 'archive.zip'
            archive.write_bytes(b'not upstream')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                m.check_wider(archive)
            with patch.object(m, 'check_wider', side_effect=ValueError('mismatch')), patch.object(m.subprocess, 'run') as run:
                with self.assertRaises(ValueError):
                    m.execute(Path(d), 1)
                run.assert_not_called()

if __name__ == '__main__':
    unittest.main()
