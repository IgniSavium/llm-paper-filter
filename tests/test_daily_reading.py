"""Exercise the private daily queue without network requests or model calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from daily_arxiv import local_reading as reading
from openreview.local_reading import pdfs, runner

DAY = '2026-12-25'
A, B = '2201.12091v9', '2201.12191v7'


class DailyReadingTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory) / 'local_reading'
        self.enterContext(patch.object(reading, 'ROOT', self.root))
        rows = [dict(url=f'https://arxiv.org/abs/{key}', title='Test paper', authors=['A'],
                     abstract='Test abstract', zh_title=f'标题 {key}') for key in (A, B)]
        self.enterContext(patch.object(reading, 'load_completed_report',
                                       return_value={'hits_zh': {'hits_zh': rows}}))

    def test_selection_requires_exact_report_revisions_and_preserves_order(self):
        self.assertEqual(list(reading.select_papers(DAY, [B, A, B])), [B, A])
        for invalid in ('2201.12091v8', '2201.12091', '../foo', A + ';whoami'):
            with self.assertRaises(ValueError):
                reading.select_papers(DAY, [A, invalid])
        self.assertEqual(reading.main(['submit', '--date', DAY, '--ids', A, '--list']), 0)
        self.assertFalse(self.root.exists())

    def test_serial_downloader_respects_server_backoff_and_keeps_version(self):
        client = reading.ArxivClient()
        with patch.object(reading.requests, 'get') as get:
            response = get.return_value.__enter__.return_value
            response.headers = {'Retry-After': '60'}
            response.status_code, response.ok = 429, False
            for key in [A, B]:
                with self.assertRaises(pdfs.DownloadDeferred):
                    client.fetch(key, self.root)
            get.assert_called_once_with(f'https://arxiv.org/pdf/{A}', stream=True, timeout=(15, 90))

    def test_queue_reuses_verified_downloads_and_notes_and_indexes_reordered_picks(self):
        def fetch(key, path):
            path.write_bytes(b'%PDF-1.7\n%%EOF')

        def respond(cmd, input, stdout, **kwargs):
            answer = '作者介绍' if 'web_search="live"' in cmd else '内容讲解'
            Path(cmd[-2]).write_text(answer)
            items = [dict(type='command_execution', command='pdftotext a.pdf -', exit_code=0),
                     dict(type='web_search'), dict(type='agent_message', text=answer)]
            for item in items:
                stdout.write((json.dumps(dict(type='item.completed', item=item)) + '\n').encode())
            stdout.write(b'{"type":"turn.completed"}\n')

        def submit(*ids):
            with patch.object(reading.subprocess, 'Popen') as launch:
                self.assertEqual(reading.main(['submit', '--date', DAY, '--ids', *ids]), 0)
                self.assertTrue(launch.call_args.kwargs['start_new_session'])

        with (patch.object(reading.shutil, 'which', return_value='codex'),
              patch.object(reading.ArxivClient, 'fetch', side_effect=fetch) as download,
              patch.object(pdfs.subprocess, 'check_output', return_value=b'Test Paper'),
              patch.object(runner.subprocess, 'run', side_effect=respond) as generate):
            submit(A)
            submit(B, A)
            self.assertEqual(reading.main(['resume']), 0)
            self.assertEqual(download.call_count, 2)
            self.assertEqual(generate.call_count, 4)
            self.assertFalse(list((self.root / 'queue').glob('*.json')))
            index = (self.root / 'index.md').read_text()
            self.assertLess(index.index(B), index.index(A))
            self.assertEqual(index.count('[内容讲解]'), 2)
            self.assertIn(f'[作者介绍](authors/standard/{B}.md)', index)
            source = self.root / f'papers/{A}/{A}.source.json'
            self.assertEqual(json.loads(source.read_text())['source'], f'https://arxiv.org/pdf/{A}')
            (self.root / f'authors/standard/{A}.md').unlink()
            submit(A)
            self.assertEqual(reading.main(['resume']), 0)
            self.assertEqual(generate.call_count, 5)
            self.assertIn(f'https://arxiv.org/abs/{A}', generate.call_args.kwargs['input'].decode())
            self.assertEqual(download.call_count, 2)

    def test_bounded_retry_of_failed_task_only(self):
        paper = reading.select_papers(DAY, [A])
        now = [1000]
        tasks = []

        def sleep(delay):
            now[0] += delay

        def note(root, key, row, pdf, task, *args):
            tasks.append(task)
            if task == 'authors':
                raise ValueError('No search event')
            return 'saved'

        with (patch.object(runner, 'prepare_pdf', return_value=self.root / 'a.pdf'),
              patch.object(runner, 'run_note', side_effect=note),
              patch.object(runner.time, 'time', side_effect=lambda: now[0]),
              patch.object(runner.time, 'sleep', side_effect=sleep)):
            result = runner.process_batch(self.root, paper, 'all', reading.ArxivClient(),
                                          pdf_dir=self.root, retries=1)
        self.assertEqual(result, 1)
        self.assertEqual(tasks.count('authors'), 2)
        self.assertEqual(tasks.count('explanation'), 1)
