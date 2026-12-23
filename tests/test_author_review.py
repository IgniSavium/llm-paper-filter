"""Author research contracts, independent caches, and the two-interest daily pipeline."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from daily_arxiv.filtering.authors import (
    enrich_authors, validate_author_analysis, author_schema, AUTHOR_TEXT_LIMITS, derive_priority, normalize_author_response, AUTHOR_PROMPT,
)
from daily_arxiv.filtering import codex, local
from daily_arxiv.filtering.pipeline import run_filter, result_schema, needs_inference
from daily_arxiv.filtering.prompts import CATEGORIES, SYSTEM_PROMPT, CONFERENCE_SYSTEM_PROMPT
from daily_arxiv.fetching.snapshots import paper_info_digest, save_snapshot
from daily_arxiv.reporting.artifacts import content_key, load_completed_report
from daily_arxiv.reporting.html import author_markup


def five_analysis(priority='②'):
    count,other,institution={'①':(3,'是','是'),'②':(1,'否','否'),'③':(0,'是','否'),'④':(0,'否','是'),'⑤':(0,'否','否')}[priority]
    return dict(assessed_first_author='Author',first_author_level='积累深厚' if count==3 else '已达标' if count else '未达标',
                other_authors_influential=other,institution_influential=institution,
                first_author_reason=f'已核实{count}篇主要作者顶会正式论文。' if count else '未查到达标的历史发表。',
                other_authors_reason='合作者有较大影响力。' if other=='是' else '未查到高影响力合作者。',
                institution_reason='知名研究机构。' if institution=='是' else '机构影响力有限。',
                qualifying_papers=[dict(title=f'Historical Study {i}',url=f'https://example.org/paper/{i}',
                                        venue='NeurIPS',year=2025,major_author_evidence='Author is the first author.') for i in range(count)],
                priority=priority,search_status='completed',sources=[dict(title='论文页面',url='https://arxiv.org/abs/2610.00001v1')])


def structured_analysis(priority='②'):
    old = five_analysis(priority)
    sources = old['sources']
    return dict(research_status='completed',
                first_author=dict(authors=['Author'], assessed_author='Author',
                                  summary=old['first_author_reason'], sources=sources,
                                  papers=[dict(title=p['title'], venue=p['venue'], year=p['year'],
                                               basis=p['major_author_evidence'],
                                               sources=[dict(title=p['title'], url=p['url'])])
                                          for p in old['qualifying_papers']]),
                other_authors=dict(influential='yes' if old['other_authors_influential']=='是' else 'no',
                                   summary=old['other_authors_reason'], sources=sources),
                institution=dict(influential='yes' if old['institution_influential']=='是' else 'no',
                                 summary=old['institution_reason'], sources=sources))


class FakeClient:
    model = 'test-model'
    effort = 'medium'

    def __init__(self):
        self.lookups = []
        self.calls = []

    def check_login(self):
        pass

    def request(self, instruction, records, translation=False):
        self.calls.append((instruction, records, translation))
        if translation:
            return {r['id']: dict(zh_title='论文', zh_abstract='研究模型特征。', zh_reason='特征研究。') for r in records}
        return {r['id']: dict(scores=dict(MechInterp=5, CompGen=1), reason='Feature research.') for r in records}

    def request_author_analysis(self, record):
        self.lookups.append(record)
        return five_analysis()


class AuthorReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paper = dict(title='Features', abstract='A study of features.',
                          url='https://arxiv.org/abs/2610.00001v1', authors=['Author'])

    def test_two_direction_daily_and_conference_rubric(self):
        self.assertEqual(CATEGORIES, ('MechInterp', 'CompGen'))
        self.assertNotIn('3. Reasoning', SYSTEM_PROMPT)
        self.assertNotIn('4. Systems', SYSTEM_PROMPT)
        self.assertEqual(SYSTEM_PROMPT, CONFERENCE_SYSTEM_PROMPT)
        self.assertEqual(set(result_schema()['properties']['results']['items']['properties']['scores']['required']), set(CATEGORIES))

    def test_new_conference_runs_use_daily_prompt_without_daily_author_review(self):
        day = '2026-01-01'
        source = save_snapshot([self.paper], day, self.root / 'inputs', source='openreview',
                               metadata_extra=dict(conference='NeurIPS', conference_year=2026,
                                                   paper_status='accepted', track='workshop'))
        for module, factory in [(codex, 'CodexClient'), (local, 'create_client')]:
            with self.subTest(factory=factory):
                client = FakeClient()
                target = self.root / factory
                with patch.object(module, factory, return_value=client):
                    module.main(['--input_json', str(source), '--save_dir', str(target)])
                self.assertEqual(client.calls[0][0], SYSTEM_PROMPT)
                self.assertEqual(getattr(client, 'scoring_categories', CATEGORIES), CATEGORIES)
                self.assertEqual(client.lookups, [])
                report = load_completed_report(target, day)['hits_zh']
                self.assertEqual(report['metadata']['filter_categories'], list(CATEGORIES))
                self.assertEqual(report['metadata']['threshold_used'], 4)
                self.assertEqual(len(report['hits_zh']), 1)

    def test_both_workflows_project_legacy_scores_before_selecting_hits(self):
        row = dict(self.paper, eval=dict(scores=dict(MechInterp=1, CompGen=1, Reasoning=5, Systems=5), reason='Other interests.'))
        for daily, threshold in [(True, 5), (False, 4)]:
            with self.subTest(daily=daily):
                self.assertFalse(needs_inference([self.paper], {content_key(row): row}, threshold))
                evaluated, hits = run_filter([self.paper], None, self.root, threshold=threshold,
                                             prior={content_key(row): row}, daily=daily)
                self.assertEqual(hits, [])
                self.assertEqual(evaluated[0]['eval']['scores'], dict(MechInterp=1, CompGen=1))
                self.assertEqual(evaluated[0]['eval']['relevance_score'], 1)
                self.assertIn('Systems', row['eval']['scores'])

    def test_author_cache_sources_and_raw_digest_are_independent(self):
        client = FakeClient()
        paper = dict(self.paper, eval=dict(scores=dict(MechInterp=5, CompGen=1), reason='Features.'))
        digest = paper_info_digest([paper])
        evaluated, hits = enrich_authors([paper], [paper], client, self.root)
        self.assertEqual(client.lookups, [{k: paper[k] for k in ('title', 'url')}])
        self.assertEqual(paper_info_digest(evaluated), digest)
        self.assertEqual(hits[0]['eval']['author_analysis'], evaluated[0]['eval']['author_analysis'])
        enrich_authors([paper], [paper], client, self.root)
        self.assertEqual(len(client.lookups), 1)
        cache = next((self.root / 'authors').glob('*.json'))
        cache.write_text('{}')
        enrich_authors([paper], [paper], client, self.root)
        self.assertEqual(len(client.lookups), 2)

    def test_unavailable_search_is_retried_and_never_cached_as_low_priority(self):
        client = FakeClient()
        client.request_author_analysis = lambda _: dict(five_analysis('⑤'), search_status='unavailable')
        row = dict(self.paper, eval={})
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            enrich_authors([row], [row], client, self.root)
        self.assertEqual(list(self.root.rglob('*.json')), [])

    def test_source_urls_and_model_prose_are_safely_rendered(self):
        invalid = five_analysis()
        invalid['sources'][0]['url'] = 'javascript:alert(1)'
        with self.assertRaises(ValueError):
            validate_author_analysis(invalid)
        value = five_analysis()
        value['first_author_reason'] = '<script>alert(1)</script>'
        self.assertIn('&lt;script&gt;', author_markup(value))
        self.assertNotIn('<script>', author_markup(value))

    def test_cli_end_to_end_completes_and_reuses_report(self):
        source = save_snapshot([self.paper], '2026-10-08', self.root / 'inputs')
        client = FakeClient()
        output = self.root / 'test_runs'
        with patch.object(codex, 'CodexClient', return_value=client) as factory:
            argv = ['--input_json', str(source), '--save_dir', str(output)]
            codex.main(argv)
            codex.main(argv)
            factory.assert_called_once()
        reports = load_completed_report(output, '2026-10-08')
        row = reports['hits_zh']['hits_zh'][0]
        self.assertEqual(row['eval']['scores'], dict(MechInterp=5, CompGen=1))
        self.assertEqual(row['eval']['author_analysis']['priority'], '②')
        self.assertEqual(reports['all_papers']['metadata']['filter_categories'], list(CATEGORIES))
        self.assertEqual(len(client.lookups), 1)

    def test_publication_preserves_legacy_reasoning_and_systems_only_papers(self):
        from daily_arxiv.reporting.site import export_site
        from daily_arxiv.filtering.pipeline import save_reports
        row = dict(self.paper, eval=dict(scores=dict(MechInterp=1, CompGen=1, Reasoning=5, Systems=5),
                                         reason='Other interests.'))
        translated = dict(row, zh_title='其他方向论文', zh_abstract='研究模型特征。',
                          eval=dict(row['eval'], zh_reason='其他方向。'))
        save_reports([row], [translated], '2026-10-08', 5, self.root / 'model')
        entries = export_site(self.root / 'model', self.root / 'site',
                              first_date='2026-10-08', through_date='2026-10-08')
        self.assertEqual(entries[0]['papers'], 1)
        self.assertEqual(entries[0]['score_5_counts'], dict(MechInterp=0, CompGen=0, Reasoning=1, Systems=1))
        html = (self.root / 'site/reports/report_2026-10-08.html').read_text()
        self.assertIn('Systems 5/5', html)
        self.assertIn('Reasoning 5/5', html)
        self.assertIn('data-direction-mode="Systems"', html)
        index = (self.root / 'site/index.html').read_text()
        self.assertIn('<details class="paused-interests">', index)
        self.assertIn('Reasoning · Systems', index)

    def test_author_schema_uses_evidence_and_soft_prose_limits(self):
        value = structured_analysis('①')
        value['first_author']['summary'] = '字' * 101
        result = normalize_author_response(value, self.paper)
        self.assertEqual(result['priority'], '①')
        self.assertEqual(len(result['first_author_reason']), 101)
        self.assertNotIn('priority', author_schema()['properties'])
        self.assertNotIn('first_author_level', author_schema()['properties'])
        self.assertIn('QS 世界大学排名及年份', AUTHOR_PROMPT)
        self.assertNotIn('核查截止', AUTHOR_PROMPT)
        self.assertIn('一作历史成果证据', author_markup(result))
        self.assertIn('Author is the first author.', author_markup(result))

    def test_identity_unknown_evidence_and_search_failures(self):
        value = structured_analysis('⑤')
        value['other_authors']['influential'] = 'unknown'
        result = normalize_author_response(value, self.paper)
        self.assertEqual(result['priority'], '⑤')
        self.assertEqual(result['other_authors_influential'], '未知')
        self.assertIn('未能确认', author_markup(result))
        value['first_author']['assessed_author'] = 'Someone else'
        with self.assertRaisesRegex(ValueError, 'confirmed first author'):
            normalize_author_response(value, self.paper)
        for status in ('partial', 'unavailable'):
            with self.assertRaisesRegex(ValueError, 'incomplete or unavailable'):
                normalize_author_response(dict(value, research_status=status), self.paper)
        value = structured_analysis()
        value['first_author']['papers'][0]['year'] = 2199
        with self.assertRaisesRegex(ValueError, 'future'):
            normalize_author_response(value, self.paper)
        value = structured_analysis()
        value['institution']['sources'] = []
        with self.assertRaisesRegex(ValueError, 'supporting sources'):
            normalize_author_response(value, self.paper)


    def test_five_tier_matrix_and_verified_publication_counts(self):
        with self.assertRaisesRegex(ValueError, 'three-component'):
            validate_author_analysis({})
        with self.assertRaisesRegex(ValueError, 'does not match'):
            validate_author_analysis(dict(five_analysis('①'), priority='⑤'))
        for level in ('积累深厚','已达标','未达标'):
            for other in ('是','否'):
                for institution in ('是','否'):
                    tier='①' if level=='积累深厚' else '②' if level=='已达标' else '③' if other=='是' else '④' if institution=='是' else '⑤'
                    self.assertEqual(derive_priority(level,other,institution),tier)
                    value=five_analysis(tier)
                    value.update(other_authors_influential=other,institution_influential=institution)
                    validate_author_analysis(value)
        value=five_analysis('①')
        value['qualifying_papers']=value['qualifying_papers'][:1]
        with self.assertRaisesRegex(ValueError,'paper count'):
            validate_author_analysis(value)
        value=five_analysis('①')
        value['qualifying_papers'][1]=dict(value['qualifying_papers'][0])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            validate_author_analysis(value)
        value=five_analysis('②')
        value['qualifying_papers'][0].update(title=self.paper['title'])
        with self.assertRaisesRegex(ValueError,'current paper'):
            validate_author_analysis(value,self.paper)
        value=five_analysis('②')
        value['qualifying_papers'][0].update(url='https://arxiv.org/pdf/2610.00001v9.pdf')
        with self.assertRaisesRegex(ValueError,'current paper'):
            validate_author_analysis(value,self.paper)

    def test_status_labels_are_four_characters_and_echoes_are_removed(self):
        value=five_analysis('①')
        value['other_authors_reason']='是：Alexei 获学术奖项。'
        value['institution_reason']='是；Berkeley 为知名大学。'
        markup=author_markup(value)
        self.assertIn('积累深厚</span>',markup)
        self.assertEqual(markup.count('有影响力</span>'),2)
        self.assertIn('>Alexei 获学术奖项。</span>',markup)
        self.assertIn('>Berkeley 为知名大学。</span>',markup)
        self.assertNotIn('是：',markup)
        self.assertNotIn('是；',markup)
        for tier,expected in [('②','发表达标'),('⑤','尚未达标')]:
            self.assertIn(expected+'</span>',author_markup(five_analysis(tier)))
        self.assertIn('未见依据</span>',author_markup(five_analysis('⑤')))
        self.assertEqual(value['other_authors_reason'],'是：Alexei 获学术奖项。')

    def test_author_transport_enables_live_search_and_requires_search_events(self):
        client = codex.CodexClient(executable='python', retries=1)
        commands = []
        def run(command, **kwargs):
            commands.append((command, kwargs['input']))
            Path(command[command.index('--output-last-message') + 1]).write_text(json.dumps(structured_analysis()))
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps({
                'type': 'item.completed', 'item': {'type': 'web_search'}}), stderr='')
        with patch.object(codex.subprocess, 'run', side_effect=run):
            self.assertEqual(client.request_author_analysis({k: self.paper[k] for k in ('title', 'url')})['priority'], '②')
        command, prompt = commands[0]
        self.assertIn('web_search="live"', command)
        self.assertIn('--json', command)
        self.assertNotIn('Use only the paper data supplied below', prompt)
        self.assertNotIn(self.paper['abstract'], prompt)
        self.assertNotIn('检索日期（UTC）', prompt)
        self.assertIn('service_tier="default"', command)
        def without_search(command, **kwargs):
            run(command, **kwargs)
            return subprocess.CompletedProcess(command, 0, stdout='', stderr='')
        with patch.object(codex.subprocess, 'run', side_effect=without_search):
            # No tool use never becomes a completed author result.
            with self.assertRaisesRegex(RuntimeError, 'did not perform a web search'):
                client.request_author_analysis({k: self.paper[k] for k in ('title', 'url')})
