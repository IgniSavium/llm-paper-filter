import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from daily_arxiv.filtering.pipeline import save_reports
from daily_arxiv.reporting.artifacts import load_completed_report
from openreview.iclr_decisions import build_accepted, VENUE, DAY
from openreview.site import export_openreview


class AcceptedReaderTests(unittest.TestCase):
    def test_current_text_in_reader_index_and_cards_and_cached_translation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / 'runs/gpt-6-luna_runs'
            source = runs / 'ICLR_2027_submitted'
            submitted, hits, accepted = [], [], {}
            for key, score in [('title', 5), ('abstract', 4), ('unchanged', 5), ('legacy', 2)]:
                note = dict(openreview_id=key, title='Source ' + key, abstract='Old ' + key,
                            url='https://openreview.net/forum?id=' + key, authors=[])
                paper = dict(note, eval=dict(reason='Reason', scores=dict(
                    MechInterp=score, CompGen=1, Reasoning=5, Systems=1)))
                submitted.append(paper)
                hits.append(dict(paper, zh_title='原中文标题', zh_abstract='原中文摘要',
                                 eval=dict(paper['eval'], zh_reason='原推荐理由')))
                accepted[key] = ('decision-' + key, note)
            accepted['title'][1]['title'] = 'Latest title'
            accepted['abstract'][1]['abstract'] = 'Latest abstract'
            accepted['legacy'][1]['title'] = 'Latest legacy'
            save_reports(submitted, hits, DAY, 4, source, source_metadata=dict(
                source='openreview', conference='ICLR', conference_year=2027, track='main',
                venueid=VENUE, paper_status='submitted', api_url='api', date_basis='conference_year',
                fetched_at='2026-10-01'))
            client = Mock(model='test', effort='low')
            client.request.side_effect = lambda _, records, translation: {
                r['id']: dict(zh_title='新中文标题', zh_abstract='新中文摘要', zh_reason='新推荐理由')
                for r in records}
            for _ in range(2):
                build_accepted(runs, accepted, client=client)
            self.assertEqual(client.request.call_count, 1)
            self.assertEqual(len(client.request.call_args.args[1]), 2)
            result = load_completed_report(runs / 'ICLR_2027', DAY)
            rows = result['all_papers']['all_papers_evaluated']
            self.assertEqual(len(rows), 4)
            self.assertTrue(all('revision' not in p for p in rows))
            self.assertIn('Latest legacy', [p['title'] for p in rows])
            shown = {p['openreview_id']: p for p in result['hits_zh']['hits_zh']}
            self.assertEqual(set(shown), {'title', 'abstract', 'unchanged'})
            self.assertEqual(shown['title']['zh_title'], '新中文标题')
            self.assertEqual(shown['title']['zh_abstract'], '原中文摘要')
            self.assertEqual(shown['abstract']['zh_title'], '原中文标题')
            self.assertEqual(shown['abstract']['zh_abstract'], '新中文摘要')
            self.assertEqual(shown['abstract']['eval']['zh_reason'], '原推荐理由')
            self.assertEqual(shown['unchanged']['zh_title'], '原中文标题')
            export_openreview(root, root / 'site')
            folder = root / 'site/openreview/ICLR_2027/html_reports'
            index = (folder / f'report_{DAY}.html').read_text()
            cards = ''.join(json.loads(next(folder.glob('data_*/*.json')).read_text()))
            self.assertIn('Latest title', index)
            self.assertIn('Latest title', cards)
            self.assertIn('Latest abstract', cards)
            for text in ('Source title', 'Old abstract', '修订版', '已修订', 'revision-text'):
                self.assertNotIn(text, index + cards)
