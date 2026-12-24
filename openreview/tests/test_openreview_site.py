import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from daily_arxiv.reporting.site import export_site
from openreview.site import export_openreview
from daily_arxiv.fetching.snapshots import paper_info_digest
from daily_arxiv.filtering.pipeline import save_reports, translation_contract_sha256


class ConferenceSiteTests(unittest.TestCase):
    def test_local_reading_artifacts_are_excluded_from_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.corpus(root, 'ICLR_2027', [(5, 1, 1, 1)])
            for name in ('local_reading/ICLR_2027_top_rated/papers/id/explanation.md',
                         'offline-readers/dist/ICLR_2027-Offline.zip', 'offline-readers/Paper-Library.vsix'):
                private = root / 'runs' / name
                private.parent.mkdir(parents=True, exist_ok=True)
                private.write_text('private reading material')
            output = root / 'site'
            section = export_openreview(root, output)
            self.assertIn('ICLR 2027', section)
            self.assertNotIn('top_rated', section)
            for path in output.rglob('*'):
                if path.is_file():
                    self.assertNotIn(path.suffix, ('.md', '.zip', '.vsix', '.pdf'))
                    self.assertNotIn(b'private reading material', path.read_bytes())

    def test_acceptances_replace_submission_archive_and_keep_old_links(self):
        from openreview.analyze_direction_counts import collect
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = self.corpus(root)
            output = root / 'site'
            export_openreview(root, output)
            self.corpus(root, 'ICLR_2027', [(5, 5, 1, 1)])
            section = export_openreview(root, output)
            self.assertNotIn('在审投稿', section)
            self.assertIn('ICLR 2027 · 已录用', section)
            self.assertTrue(old.is_dir())
            fallback = output / 'openreview/ICLR_2027_submitted/html_reports/report_2027-01-01.html'
            self.assertIn('url=../../ICLR_2027/html_reports/report_2027-01-01.html', fallback.read_text())
            self.assertFalse(list(fallback.parent.glob('data_*')))
            rows, _ = collect(root / 'runs/gpt-6-luna_runs')
            self.assertEqual([(r['status'], r['total']) for r in rows], [('accepted', 1)])

    def corpus(self, root, name='ICLR_2027_submitted', scores=None):
        year = int(name.split('_')[1])
        status = 'submitted' if name.endswith('_submitted') else 'accepted'
        folder = root / 'runs/gpt-6-luna_runs' / name
        papers = [dict(title=f'Paper {i}', abstract='An abstract.', url=f'https://openreview.net/forum?id={i}',
                       eval=dict(scores=dict(zip(('MechInterp', 'CompGen', 'Reasoning', 'Systems'), values)), reason='Reason.'))
                  for i, values in enumerate(scores or [(4, 1, 5, 1), (1, 5, 1, 1), (1, 1, 5, 5)])]
        day = f'{year}-01-01'
        translated = [dict(p, zh_title='标题', zh_abstract='摘要。',
                           eval=dict(p['eval'], zh_reason='理由。')) for p in papers]
        save_reports(papers, translated, day, 4, folder,
                     source_metadata=dict(source='openreview', conference='ICLR', conference_year=year,
                                          paper_status=status))
        return folder

    def test_archive_only_shows_fives_and_counts_double_fives_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.corpus(root, 'ICLR_2027', [(5, 5, 1, 1), (5, 4, 1, 1), (4, 4, 5, 1)])
            self.corpus(root, 'ICLR_2026', [(4, 4, 5, 5)])
            section = export_openreview(root, root / 'site')
            self.assertNotIn('· 4 分', section)
            self.assertNotIn('篇候选论文', section)
            self.assertIn('2 篇 5 分论文', section)
            self.assertIn('0 篇 5 分论文', section)
            self.assertIn('MechInterp</span><b>2</b>', section)
            self.assertIn('CompGen</span><b>1</b>', section)
            self.assertEqual(section.count('class="conf-count '), 4)
            self.assertIn('<b>2</b> 篇 5 分论文', section)

    def test_proceedings_reader_deadlines_and_mismatched_translation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.corpus(root, 'ICLR_2026', [(5, 1, 1, 1)])
            folder = root / 'runs/vision-relevance'
            folder.mkdir()
            paper = dict(title='Paper', abstract='Abstract.', url='https://openaccess.thecvf.com/paper',
                         eval=dict(scores=dict(MechInterp=5, CompGen=4), reason='Reason.'))
            translated = dict(paper, zh_title='标题', zh_abstract='摘要。',
                              eval=dict(paper['eval'], zh_reason='理由。'))
            meta = dict(conference='CVPR', conference_year=2026, target_date='2026-01-01',
                        paper_status='accepted', track='main', total_papers=1, source='cvf',
                        paper_info_sha256=paper_info_digest([paper]))
            (folder / 'CVPR.json').write_text(json.dumps(dict(
                metadata=dict(meta, stage='evaluation_only'), papers=[paper])))
            report = dict(metadata=dict(meta, stage='interest_hits_zh', total_hits=1,
                                        translation_contract_sha256=translation_contract_sha256()),
                          papers=[translated])
            zh = folder / 'CVPR.zh.json'
            zh.write_text(json.dumps(report))
            site = root / 'site'
            section = export_openreview(root, site)
            rows = json.loads((site / 'openreview/archive.json').read_text())
            self.assertEqual([r['conference'] for r in rows], ['CVPR', 'ICLR'])
            self.assertIn('<time datetime="2025-11-13">Nov. 13</time>', section)
            self.assertIn('class="conf-link conf-muted" data-venue="CVPR"', section)
            self.assertTrue((site / 'openreview/brand/cvpr.jpg').is_file())
            report_path = site / rows[0]['url']
            self.assertIn('CVPR Papers', report_path.read_text())
            self.assertIn('在 CVF Open Access 阅读', next(report_path.parent.glob('data_*/*.json')).read_text())
            translated['title'] = 'Other'
            zh.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'Mismatched CVPR translation'):
                export_openreview(root, site)

    def test_two_direction_pool_scores_navigation_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self.corpus(root)
            original = folder / 'html_reports/report_2027-01-01.html'
            before = original.read_bytes()
            output = root / 'site'
            section = export_openreview(root, output)
            rows = json.loads((output / 'openreview/archive.json').read_text())
            self.assertEqual(rows[0]['papers'], 2)
            self.assertEqual(rows[0]['counts'], {'MechInterp': {'4': 1, '5': 0}, 'CompGen': {'4': 0, '5': 1}})
            html = (output / rows[0]['url']).read_text()
            self.assertEqual(html.count('<article '), 0)
            chunks = list((output / rows[0]['url']).parent.glob('data_*/*.json'))
            cards = ''.join(card for chunk in chunks for card in json.loads(chunk.read_text()))
            self.assertEqual(cards.count('<article '), 2)
            self.assertIn('data-score="4"', cards)
            self.assertNotIn('Reasoning', html)
            self.assertNotIn('Systems', html)
            self.assertIn('../../../index.html#conference-reports', html)
            self.assertIn('在审投稿 · 尚未录用', section)
            self.assertEqual(original.read_bytes(), before)
            self.corpus(root, 'ICLR_2026', [(1, 1, 5, 5)])
            export_openreview(root, output)
            empty = output / 'openreview/ICLR_2026/html_reports/report_2026-01-01.html'
            self.assertNotIn('<article ', empty.read_text())
            self.assertNotIn('Reasoning', empty.read_text())
            import shutil
            shutil.rmtree(folder)
            export_openreview(root, output)
            self.assertFalse((output / 'openreview/ICLR_2027_submitted').exists())

    def test_homepage_appends_statistics_without_changing_daily_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            source, output = project / 'openreview', project / 'site'
            self.corpus(source)
            statistics = source / 'runs/direction_statistics'
            statistics.mkdir()
            (statistics / 'index.html').write_text('<html><body>Charts</body></html>')
            (statistics / 'statistics.csv').write_text('counts')
            with patch('daily_arxiv.reporting.site.PROJECT_DIR', project):
                export_site(project / 'model', output, allow_pending=True, update_openreview=True)
                combined = (output / 'index.html').read_text()
                with patch('openreview.site.export_openreview', return_value=''):
                    export_site(project / 'model', project / 'daily-only', allow_pending=True)
            daily = (project / 'daily-only/index.html').read_text()
            self.assertIn('<summary>Reasoning<small>', daily)
            self.assertIn('<summary>Systems<small>', daily)
            self.assertIn('class="top-action conf-shortcut"', combined)
            self.assertNotIn('class="top-action conf-shortcut"', daily)
            self.assertEqual(combined.split('<h1>')[1].split('<section id="openreview"')[0],
                             daily.split('<h1>')[1].split('</main>')[0])
            export_site(project / 'model', output, allow_pending=True)
            self.assertEqual(combined, (output / 'index.html').read_text())
            self.assertIn('src="openreview/direction_statistics/embedded.html"', combined)
            self.assertEqual((output / 'openreview/direction_statistics/statistics.csv').read_text(), 'counts')

    def test_daily_export_preserves_conference_section_and_assets_without_rebuilding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'site'
            output.mkdir()
            section = '<section id="openreview" aria-label="会议"><h2>已发布的会议</h2></section>'
            (output / 'index.html').write_text('<main>' + section + '</main>')
            asset = output / 'openreview/report.html'
            asset.parent.mkdir()
            asset.write_text('existing report')
            with patch('openreview.site.export_openreview', side_effect=AssertionError('Must not rebuild')):
                export_site(root / 'model', output, allow_pending=True)
            self.assertIn(section, (output / 'index.html').read_text())
            self.assertEqual(asset.read_text(), 'existing report')


if __name__ == '__main__':
    unittest.main()
