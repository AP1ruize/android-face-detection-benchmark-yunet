import importlib.util
import unittest
from pathlib import Path
from unittest import mock

spec = importlib.util.spec_from_file_location('publication', Path(__file__).resolve().parents[1] / 'tools' / 'check_publication.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


class PublicationTests(unittest.TestCase):
    def test_blocks_private_paths_and_types(self):
        for path in ('data/sample.txt', 'datasets/sample.zip', 'datasets/annotations.xml', 'datasets/source/image.txt', 'photos/person.jpg', '.env.local', 'results/run.json', 'out/file.csv', 'id_ed25519', 'key.properties', 'file.arw', 'file.ort', 'file.onnx.data', 'config.json'):
            with self.subTest(path=path):
                self.assertTrue(p.check_blob(path, b'example'))

    def test_blocks_secrets_paths_and_binary(self):
        samples = [b'-----BEGIN ' + b'PRIVATE KEY-----', b'api_key = "' + b'a' * 20 + b'"', b'C:' + b'\\Users\\sample\\file', b'/home/' + b'sample/file', b'Z:' + b'\\other\\file', b'ghp_' + b'A' * 36, b'abc\x00def']
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertTrue(p.check_blob('notes.txt', sample))

    def test_wrapper_is_pinned_and_mode_checked(self):
        with mock.patch.object(p, 'WRAPPER_SHA256', 'expected'), mock.patch.object(p.hashlib, 'sha256') as digest:
            digest.return_value.hexdigest.return_value = 'expected'
            self.assertEqual(p.check_blob(p.WRAPPER, b'fake'), [])
            digest.return_value.hexdigest.return_value = 'different'
            self.assertTrue(p.check_blob(p.WRAPPER, b'fake'))
        self.assertTrue(p.check_blob('file.txt', b'link', '120000'))
        self.assertEqual(p.check_blob('datasets/openimages.py', b'print(1)\n'), [])

    def test_default_uses_staged_blob_not_worktree(self):
        entries = b'100644 deadbeef 0\tfile.txt\0'
        def fake_git(*args):
            if args[0] == 'ls-files': return entries
            if args[0] == 'diff': return b'file.txt\0'
            if args[0] == 'cat-file': return b'\x00'
            raise AssertionError(args)
        with mock.patch.object(p, 'git', side_effect=fake_git), mock.patch('sys.argv', ['check']):
            self.assertEqual(p.main(), 1)

    def test_all_scans_index_and_unmerged_fails_closed(self):
        def fake_git(*args):
            if args[0] == 'ls-files': return b'100644 deadbeef 0\tfile.txt\0'
            if args[0] == 'cat-file': return b'ordinary text'
            raise AssertionError(args)
        with mock.patch.object(p, 'git', side_effect=fake_git), mock.patch('sys.argv', ['check', '--all']):
            self.assertEqual(p.main(), 0)
        with mock.patch.object(p, 'git', return_value=b'100644 deadbeef 2\tfile.txt\0'), mock.patch('sys.argv', ['check']):
            self.assertEqual(p.main(), 1)


if __name__ == '__main__':
    unittest.main()
