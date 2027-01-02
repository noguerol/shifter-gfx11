"""Standalone tests: python3 -m unittest test_mtp_script.py (from this directory)."""
import importlib.util
import pathlib
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch


def load_script():
    here = pathlib.Path(__file__).resolve().parent
    candidates = (here / 'build_mtp_script.py', here.parent / 'tools' / 'build_mtp_script.py')
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError('build_mtp_script.py not found beside tests or in tools/')
    spec = importlib.util.spec_from_file_location('build_mtp_script', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT = load_script()


class FakeTokenizer:
    def __init__(self):
        self.vocab = {'regular': 4, 'char': 9000, 'priority': 71093,
                      'later': 12, 'replacement': 33, 'special': 248044,
                      'added': 200000}
        self.decoded = {4: 'x', 12: 'z', 33: '\ufffdа', 9000: 'а token',
                        71093: 'q', 248044: 'а', 200000: 'а'}

    def get_vocab(self, with_added_tokens=True):
        self.added_arg = with_added_tokens
        return {k: v for k, v in self.vocab.items() if v != 200000} if not with_added_tokens else dict(self.vocab)

    def decode(self, ids, skip_special_tokens=False):
        return self.decoded[ids[0]]


class BuildIdsTests(unittest.TestCase):
    def test_priority_filtering_and_noncontiguous_ids(self):
        tokenizer = FakeTokenizer()
        self.assertEqual(SCRIPT.build_ids(tokenizer, 'а', 13), [71093, 4, 12, 9000])
        self.assertFalse(tokenizer.added_arg)

    def test_added_char_tokens_and_replacement_are_excluded(self):
        self.assertNotIn(200000, SCRIPT.build_ids(FakeTokenizer(), 'а', 0))
        self.assertNotIn(33, SCRIPT.build_ids(FakeTokenizer(), 'а', 0))

    def test_cli_writes_one_id_per_line_and_imports_tokenizers_lazily(self):
        fake_module = types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_file=lambda _: FakeTokenizer()))
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / 'ids.txt'
            with patch.dict(sys.modules, {'tokenizers': fake_module}):
                SCRIPT.main(['--tokenizer', 'unused', '--out', str(out), '--characters', 'а', '--prefix', '13'])
            self.assertEqual(out.read_text(encoding='utf-8'), '71093\n4\n12\n9000\n')

    def test_empty_characters_and_negative_prefix_rejected(self):
        for args in (['--characters', '', '--prefix', '1'], ['--characters', 'а', '--prefix', '-1']):
            with self.subTest(args=args):
                with self.assertRaises(SystemExit) as caught, redirect_stderr(StringIO()):
                    SCRIPT.main(['--tokenizer', 'unused', '--out', 'unused', *args])
                self.assertEqual(caught.exception.code, 2)

    def test_default_prefix_with_no_character_matches_is_rejected(self):
        fake_module = types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_file=lambda _: FakeTokenizer()))
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / 'ids.txt'
            with patch.dict(sys.modules, {'tokenizers': fake_module}):
                with self.assertRaises(SystemExit) as caught, redirect_stderr(StringIO()):
                    SCRIPT.main(['--tokenizer', 'unused', '--out', str(out), '--characters', 'Ж'])
        self.assertEqual(caught.exception.code, 2)

    def test_no_matches_rejected(self):
        class NoMatchTokenizer:
            def get_vocab(self, with_added_tokens=False):
                return {'ordinary': 3}

            def decode(self, ids, skip_special_tokens=False):
                return 'x'

        fake_module = types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_file=lambda _: NoMatchTokenizer()))
        with patch.dict(sys.modules, {'tokenizers': fake_module}):
            with self.assertRaises(SystemExit) as caught, redirect_stderr(StringIO()):
                SCRIPT.main(['--tokenizer', 'unused', '--out', 'unused', '--characters', 'Ж', '--prefix', '0'])
        self.assertEqual(caught.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
