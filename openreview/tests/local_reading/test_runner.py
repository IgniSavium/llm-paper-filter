import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from openreview.local_reading import runner as reading


class ReadingTests(unittest.TestCase):
    def test_default_union_deduplicates_and_excludes_legacy_scores(self):
        papers = [dict(openreview_id=str(i), url='forum', eval={'scores': dict(
            MechInterp=m, CompGen=c, Systems=5)}) for i, (m, c) in enumerate(
            [(5, 5), (4, 5), (5, 1), (4, 4)])]
        papers[0]['official_url'] = 'official'
        report = dict(metadata=dict(conference='NeurIPS', conference_year=2026,
                                    paper_status='accepted'), hits_zh=papers)
        with patch('openreview.local_reading.selection.load_completed_report', return_value={'hits_zh': report}):
            self.assertEqual(reading.selected_papers(Path('.'), 'NeurIPS_2026'),
                             {'0': 'official', '1': 'forum', '2': 'forum'})

    def test_raw_answer_cache_and_missing_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / 'id.pdf'
            pdf.write_bytes(b'%PDF-1.7\n%%EOF')
            answer = '### Researcher\n\n原文。  \n'
            template = (reading.PROMPTS / 'authors.md').read_text()
            args = ('id', 'site', pdf, root, template, 'authors', False, 'codex')

            def respond(cmd, input, stdout, **kwargs):
                self.assertIn('model_reasoning_effort="medium"', cmd)
                self.assertIn('fast_mode', cmd)
                self.assertIn('web_search="live"', cmd)
                self.assertTrue(input.startswith(f'{pdf}\nsite\n'.encode()))
                Path(cmd[-2]).write_text(answer)
                items = [dict(type='command_execution', command='pdftotext id.pdf -', exit_code=0),
                         dict(type='web_search'), dict(type='agent_message', text=answer)]
                for item in items:
                    stdout.write((json.dumps(dict(type='item.completed', item=item)) + '\n').encode())
                stdout.write(b'{"type":"turn.completed"}\n')

            with patch.object(reading.subprocess, 'run', side_effect=respond) as invoke:
                self.assertEqual(reading.generate(*args), 'saved')
                self.assertEqual(reading.generate(*args), 'cached')
                self.assertEqual(invoke.call_count, 1)
                self.assertEqual((root / 'id.md').read_bytes(), answer.encode())
                pdf.write_bytes(b'%PDF-1.6\n%%EOF')
                self.assertEqual(reading.generate(*args), 'saved')
            with self.assertRaises(ValueError):
                reading.check_run(['{"type":"turn.completed"}'], root / 'id.md', 'authors')

    def test_explanation_settings_and_path(self):
        cmd = reading.command('codex', 'explanation', True, Path('a.pdf'), Path('out'))
        self.assertIn('model_reasoning_effort="high"', cmd)
        self.assertIn('service_tier="priority"', cmd)
        self.assertIn('web_search="disabled"', cmd)
        template = (reading.PROMPTS / 'explanation.md').read_text()
        self.assertEqual(reading.make_prompt(template, 'paper.pdf', 'url').splitlines()[0], 'paper.pdf')
