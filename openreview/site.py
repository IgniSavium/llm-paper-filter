"""Add conference statistics and two-direction readers to the daily Pages export."""
from urllib.parse import urlparse
import json
from pathlib import Path
import re
import shutil

from daily_arxiv.reporting.html import generate_mobile_html_report
from daily_arxiv.reporting.artifacts import load_completed_report, without_translation
from daily_arxiv.fetching.snapshots import paper_info_digest
from daily_arxiv.filtering.pipeline import translation_contract_sha256, validate_translated_paper
from daily_arxiv.filtering.prompts import validate_evaluation
from openreview.archive import CONFERENCES, render_archive

CATEGORIES = ('MechInterp', 'CompGen')
# Only these accepted main-track snapshots are eligible for public readers.
PROCEEDINGS_2026 = {
    'ACL': ('nlp2026-relevance', 'aclanthology.org'),
    'EMNLP': ('nlp2026-relevance', 'aclanthology.org'),
    'COLM': ('nlp2026-relevance', 'proceedings.colm.cc'),
    'CVPR': ('vision-relevance', 'openaccess.thecvf.com'),
}


def published_corpora(runs, folder):
    """An accepted report supersedes the corresponding saved submission snapshot."""
    paths = sorted(Path(runs).glob(f'*/{folder}/{folder}_*.json'))
    names = {p.parent.parent.name for p in paths}
    return [p for p in paths if not (p.parent.parent.name.endswith('_submitted')
            and p.parent.parent.name.removesuffix('_submitted') in names)]


def _proceedings_report(folder, name, host):
    """Check paired evaluation and translation snapshots before exposing any cards."""
    full = json.loads((folder / f'{name}.json').read_text(encoding='utf-8'))
    zh = json.loads((folder / f'{name}.zh.json').read_text(encoding='utf-8'))
    papers, hits = full['papers'], zh['papers']
    expected = dict(conference=name, conference_year=2026, target_date='2026-01-01',
                    paper_status='accepted', track='main', total_papers=len(papers),
                    source='cvf' if name == 'CVPR' else 'openreview',
                    paper_info_sha256=paper_info_digest(papers))
    for payload, stage in [(full, 'evaluation_only'), (zh, 'interest_hits_zh')]:
        if any(payload['metadata'].get(k) != v for k, v in dict(expected, stage=stage).items()):
            raise ValueError(f'Mismatched {name} metadata for {stage}')
    metadata = zh['metadata']
    if (metadata['total_hits'] != len(hits) or len({p['url'] for p in hits}) != len(hits)
            or metadata['translation_contract_sha256'] != translation_contract_sha256()):
        raise ValueError(f'Invalid {name} translation snapshot')
    for paper in papers:
        validate_evaluation(paper['eval'])
    selected = [p for p in papers if any(p['eval']['scores'][c] >= 4 for c in CATEGORIES)]
    for original, translated in zip(selected, hits, strict=True):
        validate_translated_paper(translated)
        url = urlparse(translated['url'])
        if url.scheme != 'https' or url.hostname != host or without_translation(translated) != original:
            raise ValueError(f'Mismatched {name} translation or paper URL')
    return dict(metadata, proceedings_host=host), hits


def _reports(corpora, runs):
    for translated in corpora:
        complete = load_completed_report(translated.parent.parent, translated.stem.removeprefix('hits_zh_'))
        payload = complete['hits_zh']
        metadata = payload['metadata']
        conference, year = metadata['conference'], metadata['conference_year']
        status = metadata.get('paper_status', 'accepted')
        if (metadata.get('source') != 'openreview' or conference not in CONFERENCES
                or type(year) is not int or status not in ('accepted', 'submitted')):
            raise ValueError(f'Invalid conference report metadata: {translated}')
        day = metadata['target_date']
        if day != f'{year}-01-01' or translated.name != f'hits_zh_{day}.json':
            raise ValueError(f'Mismatched conference report date: {translated}')
        yield metadata, payload['hits_zh']
    for name, (directory, host) in PROCEEDINGS_2026.items():
        folder = runs / directory
        if (folder / f'{name}.json').exists() or (folder / f'{name}.zh.json').exists():
            yield _proceedings_report(folder, name, host)


def export_openreview(source, destination):
    source, destination = Path(source), Path(destination)
    runs = source / 'runs'
    statistics = runs / 'direction_statistics'
    corpora = published_corpora(runs / 'gpt-6-luna_runs', 'hits_zh')
    output = destination / 'openreview'
    output.mkdir(parents=True, exist_ok=True)
    rows, keep = [], set()
    for metadata, hits in _reports(corpora, runs):
        conference, year = metadata['conference'], metadata['conference_year']
        status = metadata.get('paper_status', 'accepted')
        day = metadata['target_date']
        # Inference may be in progress: only export finalized readers.
        papers = [p for p in hits
                  if any(p['eval']['scores'].get(c, 0) in (4, 5) for c in CATEGORIES)]
        name = f'{conference}_{year}' + ('_submitted' if status == 'submitted' else '')
        if name in keep:
            raise ValueError(f'Duplicate conference report: {name}')
        keep.add(name)
        # Reuse the bilingual renderer without changing local inference artifacts.
        report = Path(generate_mobile_html_report(papers, day, output / name, metadata,
                                                  page_size=50, asset_dir=output / 'assets'))
        content = report.read_text(encoding='utf-8')
        nav = '<nav style="padding:12px 24px"><a href="../../../index.html#conference-reports">← 顶会论文归档</a></nav>'
        content = re.sub(r'(<body\b[^>]*>)', lambda m: m[1] + nav, content, count=1, flags=re.I)
        report.write_text(content, encoding='utf-8')
        rows.append(dict(conference=conference, year=year, status=status, papers=len(papers),
                         score_5_total=sum(any(p['eval']['scores'][c] == 5 for c in CATEGORIES)
                                           for p in papers),
                         url=report.relative_to(destination).as_posix(),
                         counts={c: {str(score): sum(p['eval']['scores'][c] == score for p in papers)
                                     for score in (4, 5)} for c in CATEGORIES}))
    if not rows and not (statistics / 'index.html').exists():
        return ''
    for stale in output.iterdir():
        if stale.is_dir() and re.fullmatch(r'(ICLR|ICML|NeurIPS)_\d{4}(_submitted)?', stale.name) and stale.name not in keep:
            shutil.rmtree(stale)
    if 'ICLR_2027' in keep:
        old = output / 'ICLR_2027_submitted/html_reports/report_2027-01-01.html'
        old.parent.mkdir(parents=True, exist_ok=True)
        target = '../../ICLR_2027/html_reports/report_2027-01-01.html'
        old.write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                       f'<meta http-equiv="refresh" content="0;url={target}">'
                       f'<title>ICLR 2027 · 已录用</title><a href="{target}">ICLR 2027 · 已录用</a></html>',
                       encoding='utf-8')
    return write_archive(rows, output, statistics)


def write_archive(rows, output, statistics):
    archive = render_archive(rows, output)
    analysis = ''
    if (statistics / 'index.html').is_file():
        stats_output = output / 'direction_statistics'
        stats_output.mkdir(exist_ok=True)
        for asset in statistics.iterdir():
            if asset.is_file() and asset.suffix in ('.html', '.json', '.csv', '.svg'):
                shutil.copyfile(asset, stats_output / asset.name)
        embedded = (statistics / 'index.html').read_text(encoding='utf-8')
        embedded_style = """<style>
html,body{overflow:hidden}
.shell{max-width:none;margin:0;padding:0}
.masthead{display:none}
.report{margin-top:0;border-radius:10px;box-shadow:none}
.chart-wrap{overflow:visible}
.chart{min-width:0}
@media(max-width:760px){.shell{padding:0}.chart{min-width:0}.chart-wrap{overflow:visible}}
</style>"""
        embedded = embedded.replace('</head>', embedded_style + '</head>', 1)
        (stats_output / 'embedded.html').write_text(embedded, encoding='utf-8')
        analysis = '''<iframe id="conference-statistics" title="AI 顶会论文方向统计分析" src="openreview/direction_statistics/embedded.html" scrolling="no" style="display:block;width:100%;height:720px;border:0;overflow:hidden" loading="lazy"></iframe>
<script>
(function () {
 const frame = document.getElementById('conference-statistics');
 frame.addEventListener('load', function () {
  const doc = frame.contentDocument;
  if (!doc) return;
  function theme() {
   doc.documentElement.dataset.theme = document.documentElement.dataset.theme;
   frame.contentWindow.updateTheme();
  }
  theme();
  new MutationObserver(theme).observe(document.documentElement, {attributes:true, attributeFilter:['data-theme']});
  const content = doc.querySelector('main') || doc.body;
  function resize() { frame.style.height = Math.ceil(content.getBoundingClientRect().height) + 2 + 'px'; }
  new ResizeObserver(resize).observe(content);
  resize();
 });
})();
</script>'''
    return ('<section id="openreview" aria-labelledby="conference-title" style="margin-top:48px;padding-top:16px;border-top:1px solid var(--line)">'
            '<h2 id="conference-title">AI 顶会 · 研究方向统计</h2>'
            '<p class="note">统计范围为 ICLR、ICML 和 NeurIPS。<a href="#conference-reports">查看全部会议报告 ↓</a></p>'
            + analysis + archive + '</section>')
