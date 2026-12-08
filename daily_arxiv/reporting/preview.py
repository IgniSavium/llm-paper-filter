"""Build an isolated UI preview with real paper text and illustrative author notes."""
import argparse
import copy
import json
from pathlib import Path

from daily_arxiv.paths import RUNS_DIR
from daily_arxiv.filtering.authors import AUTHOR_CONTRACT, PRIORITIES
from daily_arxiv.reporting.html import generate_mobile_html_report


def build_preview(output=None):
    output = Path(output or RUNS_DIR / 'previews' / 'author_review')
    candidates = sorted((RUNS_DIR / 'gpt-6-luna_runs' / 'hits_zh').glob('hits_zh_*.json'), reverse=True)
    papers = []
    for source in candidates:
        payload = json.loads(source.read_text(encoding='utf-8'))
        for original in payload['hits_zh']:
            if max(original['eval'].get('scores', {}).get(c, 0) for c in ('MechInterp', 'CompGen')) == 5:
                papers.append(copy.deepcopy(original))
                if len(papers) == 6:
                    break
        if len(papers) == 6:
            break
    if not papers:
        raise ValueError('A local translated daily report is needed for this preview')
    # Deliberately interleave to demonstrate actual priority sorting.
    ordering = ('②','⑤','①','③','④','①')
    for paper, priority in zip(papers, ordering):
        paper['eval']['scores'] = {c: paper['eval']['scores'][c] for c in ('MechInterp', 'CompGen')}
        count,other,institution={'①':(3,'是','是'),'②':(1,'否','是'),'③':(0,'是','是'),'④':(0,'否','是'),'⑤':(0,'否','否')}[priority]
        paper['eval']['author_analysis'] = dict(
            assessed_first_author='示例作者',first_author_level='积累深厚' if count==3 else '已达标' if count else '未达标',
            other_authors_influential=other,institution_influential=institution,
            first_author_reason=f'示例：已核实{count}篇主要作者顶会正式发表。' if count else '示例：未查到达标的历史发表。',
            other_authors_reason='示例：其他作者有较大领域影响力。' if other=='是' else '示例：未查到有较大影响力的其他作者。',
            institution_reason='示例：主要署名机构为知名研究机构。' if institution=='是' else '示例：未查到主要机构的显著研究影响力。',
            qualifying_papers=[dict(title=f'示例历史成果 {i+1}',url=f'https://example.org/paper/{i+1}',venue='示例顶会',year=2025,major_author_evidence='示例：该作者为共同一作。') for i in range(count)],
            priority=priority,search_status='completed',sources=[{'title':'论文原文（来源展示示例）','url':paper['url']}])
    return generate_mobile_html_report(papers, 'preview', output, metadata={
        'threshold_used': 5, 'author_analysis_contract': AUTHOR_CONTRACT, 'preview': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    print(build_preview(parser.parse_args().output))
