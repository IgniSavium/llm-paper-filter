import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from openreview.local_reading import book


class LocalBookTests(unittest.TestCase):
    def test_runner_to_offline_zip_preserves_original_and_filters_private_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            corpus = book.TOP_RATED
            root = runs / 'local_reading' / corpus
            pdf = root / 'papers/abc/abc.pdf'
            pdf.parent.mkdir(parents=True)
            pdf.write_bytes(b'%PDF-1.7\n%%EOF')
            (pdf.parent / 'prompt.txt').write_text('local path')
            selection = [dict(id='abc', number=5, scores='4443', decision='chair',
                              reviews=[[s, 3, str(i)] for i, s in enumerate([4, 4, 4, 3])],
                              url='https://openreview.net/forum?id=abc', title='</script> & |')]
            (root / 'selection.json').write_text(json.dumps(selection))
            note = root / 'explanation/fast/abc.md'
            note.parent.mkdir(parents=True)
            note.write_bytes(b'\\( x \\)\n')
            marker = dict(pdf=book.file_digest(pdf), answer=book.file_digest(note))
            note.with_suffix('.json').write_text(json.dumps(marker))
            vsix = runs / 'offline-readers' / book.VSIX
            vsix.parent.mkdir()
            vsix.write_bytes(b'extension')
            args = SimpleNamespace(corpus=corpus, tier='fast', authors_tier=None, archive=False,
                                   pdf_dir=None, titles=None)
            output = runs / 'dist'

            def render(cmd, check):
                (Path(cmd[-1]) / 'papers/abc/explanation.html').write_text('preview')

            with patch.object(book.subprocess, 'run', side_effect=render):
                path = book.export(runs, args, output)
                with ZipFile(path) as z:
                    self.assertEqual(z.read(corpus + '/original/abc/explanation.md'), note.read_bytes())
                    self.assertEqual(z.read(corpus + '/papers/abc/explanation.md'), b'$x$\n')
                    self.assertEqual(z.read(corpus + '/papers/abc/abc.pdf'), pdf.read_bytes())
                    self.assertIn(b'\\u003c/script>', z.read(corpus + '/index.html'))
                    self.assertFalse(any(name.endswith(('prompt.txt', 'abc.json')) for name in z.namelist()))
                digest = book.file_digest(path)
                note.write_text('modified')
                with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                    book.export(runs, args, output)
                self.assertEqual(book.file_digest(path), digest)

    def test_invalid_corpus_cannot_escape_output(self):
        with self.assertRaises(ValueError):
            book.export(Path('.'), SimpleNamespace(corpus='../test'), Path('.'))
