import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from openreview.local_reading import pdfs, runner, selection


def paper(key):
    return dict(openreview_id=key, url=f'https://openreview.net/forum?id={key}',
                title='Test paper', abstract='An abstract.', authors=['A. Author'],
                eval=dict(scores=dict(MechInterp=5, CompGen=2)))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.runs = Path(temp.name)

    def test_workshop_union_and_frozen_queue(self):
        batch = self.runs / 'neurips2026-workshops'
        group = 'Example'
        venue = f'NeurIPS.cc/2026/Workshop/{group}'
        (batch / 'gpt-6-luna_runs' / group).mkdir(parents=True)
        rows = [dict(paper(key), workshop=group, venueid=venue) for key in ['a', 'b', 'c']]
        rows[1]['eval']['scores'] = dict(MechInterp=2, CompGen=5)
        rows[2]['eval']['scores'] = dict(MechInterp=4, CompGen=4)
        meta = dict(conference='NeurIPS', conference_year=2026, paper_status='accepted',
                    track='workshop', venueid=venue)
        payload = dict(hits_zh=dict(metadata=meta, hits_zh=rows))
        queue = batch / 'pdf-queue.json'
        with patch.object(selection, 'load_completed_report', return_value=payload):
            queue.write_text('["b", "a"]')
            self.assertEqual(set(selection.reading_list(self.runs, batch.name)), {'a', 'b'})
            queue.write_text('["a"]')
            with self.assertRaisesRegex(ValueError, 'PDF queue'):
                selection.reading_list(self.runs, batch.name)
            meta['paper_status'] = 'submitted'
            with self.assertRaisesRegex(ValueError, 'metadata'):
                selection.reading_list(self.runs, batch.name)

    def test_common_pipeline_downloads_only_missing_and_reuses_notes(self):
        def fetch(key, dest):
            dest.write_bytes(b'%PDF-1.7\n%%EOF')

        def respond(cmd, input, stdout, **kwargs):
            answer = '中文讲解或作者简介'
            Path(cmd[-2]).write_text(answer)
            items = [dict(type='command_execution', command='pdftotext a.pdf -', exit_code=0),
                     dict(type='web_search'), dict(type='agent_message', text=answer)]
            for item in items:
                stdout.write((json.dumps(dict(type='item.completed', item=item)) + '\n').encode())
            stdout.write(b'{"type":"turn.completed"}\n')

        with (patch.object(pdfs.PDFClient, 'fetch', side_effect=fetch) as download,
              patch.object(pdfs.subprocess, 'check_output', return_value=b'Test Paper'),
              patch.object(runner.subprocess, 'run', side_effect=respond) as generate):
            for corpus in ('neurips2026-workshops', 'NeurIPS_2026', 'ICLR_2027', selection.TOP_RATED):
                for _ in range(2):
                    self.assertEqual(runner.run_batch(self.runs, corpus, {'a': paper('a')},
                                                      'all', codex='python'), 0)
            self.assertEqual(download.call_count, 4)
            self.assertEqual(generate.call_count, 8)
            commands = [c.args[0] for c in generate.call_args_list]
            self.assertEqual(sum('model_reasoning_effort="high"' in c for c in commands), 4)
            self.assertEqual(sum('model_reasoning_effort="medium"' in c for c in commands), 4)

    def test_limit_applies_to_next_download_but_not_to_ready_papers(self):
        with (patch.object(pdfs.PDFClient, '_request', return_value={
                'status': 429, 'headers': {'Retry-After': '45'}}) as request,
              patch.object(pdfs, 'check_pdf'),
              patch.object(runner, 'generate', return_value='saved') as generate):
            folder = self.runs / 'local_reading/ICLR_2027/papers'
            folder.mkdir(parents=True)
            (folder / 'b.pdf').write_bytes(b'local paper')
            rows = {k: paper(k) for k in 'abc'}
            self.assertEqual(runner.run_batch(self.runs, 'ICLR_2027', rows, 'all', codex='python'), 1)
            self.assertEqual(request.call_count, 1)
            self.assertEqual([c.args[0] for c in generate.call_args_list], ['b', 'b'])
            with self.assertRaises(pdfs.DownloadDeferred):
                pdfs.PDFClient(folder.parent.parent).fetch('a', folder / 'a.pdf')
            self.assertEqual(request.call_count, 1)
            self.assertFalse((folder / 'a/a.pdf').exists())

    def test_watch_pauses_dispatch_until_marker_is_removed(self):
        root = self.runs / "local_reading/ICLR_2027"
        root.mkdir(parents=True)
        pause = root / "PAUSE"
        pause.touch()

        def resume(seconds):
            prepare.assert_not_called()
            pause.unlink()

        with (patch.object(runner, "prepare_pdf", return_value=root / "a.pdf") as prepare,
              patch.object(runner.time, "sleep", side_effect=resume)):
            self.assertEqual(runner.run_batch(self.runs, root.name, {"a": paper("a")},
                                              "download", watch=True), 0)
            prepare.assert_called_once()

    def test_quota_headers(self):
        now = 1900000000
        self.assertEqual(pdfs.retry_at({'Retry-After': '22'}, 429, now), now + 25)
        self.assertEqual(pdfs.retry_at({'x-ratelimit-remaining': '0',
                                        'X-RateLimit-Reset': '1900000120000'}, 200, now), now + 123)
        self.assertEqual(pdfs.retry_at({'ratelimit-remaining': '1'}, 200, now), 0)
        self.assertEqual(pdfs.retry_at({}, 429, now), now + 3603)

    def test_watch_resumes_after_login_limit_and_skips_anonymous_bios(self):
        now = [1900000000]
        def sleep(seconds):
            now[0] += seconds

        def request(key, path):
            if now[0] == 1900000000:
                return dict(phase='login', status=429, headers={'retry-after': '6'})
            self.assertGreaterEqual(now[0], 1900000009)
            path.write_bytes(b'%PDF-1.7\n%%EOF')
            return dict(phase='pdf', status=200, ok=True)

        with (patch.object(pdfs.PDFClient, '_request', side_effect=request) as fetch,
              patch.object(pdfs, 'check_pdf'),
              patch.object(runner, 'generate', return_value='saved') as generate,
              patch.object(runner.time, 'time', side_effect=lambda: now[0]),
              patch.object(runner.time, 'sleep', side_effect=sleep)):
            row = dict(paper('a'), authors=[])
            self.assertEqual(runner.run_batch(self.runs, 'ICLR_2027', {'a': row}, 'all', watch=True), 0)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(generate.call_count, 1)
            self.assertEqual(generate.call_args.args[5], 'explanation')
            state = json.loads((self.runs / 'local_reading/pdf-retry.json').read_text())
            self.assertIn('login HTTP 429', state['reason'])

    def test_archived_pdf_and_notes_must_match_catalog_checksums(self):
        root = self.runs / 'local_reading/NeurIPS_2026'
        folder = root / 'papers/a'
        folder.mkdir(parents=True)
        row = paper('a')
        pdf, note, bio = [folder / f for f in ('a.pdf', 'explanation.md', 'authors.md')]
        for f in (pdf, note, bio):
            f.write_text(f.name)
        (root.parent / 'catalog.csv').write_text(
            'conference,id,title,forum,pdf,pdf_sha256,explanation_sha256,authors,authors_sha256\n'
            f'NeurIPS_2026,a,Test paper,{row["url"]},a.pdf,{runner.file_digest(pdf)},'
            f'{runner.file_digest(note)},authors.md,{runner.file_digest(bio)}\n')
        with (patch.object(pdfs.PDFClient, 'fetch') as fetch,
              patch.object(runner, 'generate') as generate):
            def run():
                return runner.run_batch(self.runs, root.name, {'a': row}, 'all')
            self.assertEqual(run(), 0)
            note.write_text('changed')
            self.assertEqual(run(), 1)
            pdf.write_text('changed')
            self.assertEqual(run(), 1)
            fetch.assert_not_called()
            generate.assert_not_called()
