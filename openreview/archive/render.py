"""Render the conference archive from verified readers and local conference artwork."""
from datetime import date
from html import escape
from itertools import groupby
import json
from pathlib import Path
import re
import shutil

CONFERENCES = ('NeurIPS', 'ICML', 'ICLR')
BRAND = Path(__file__).with_name('brand')
STAR = '<svg class="conf-star" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.7 14.96 8.7 21.6 9.65 16.8 14.34 17.94 20.94 12 17.82 6.06 20.94 7.2 14.34 2.4 9.65 9.04 8.7Z"/></svg>'
CAL = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="5" width="17" height="16" rx="3.5"/><path d="M7.5 3v4m9-4v4m-13 3h17"/></svg>'
ARROW = '<svg class="icon conf-go" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 19 19 5M6 5h13v13"/></svg>'
MONTHS = ('Jan.','Feb.','Mar.','Apr.','May','June','July','Aug.','Sept.','Oct.','Nov.','Dec.')


def _brand_assets(output):
    target = output / 'brand'
    target.mkdir(exist_ok=True)
    assets = json.loads((BRAND / 'sources.json').read_text(encoding='utf-8'))
    for name in ['index.html', 'sources.json', *(a['asset'] for a in assets)]:
        shutil.copyfile(BRAND / name, target / name)
    return {a['conference']: a for a in assets}


def _symbol():
    # Share the symbol from the official NeurIPS wordmark across all years.
    svg = (BRAND / 'neurips.svg').read_text(encoding='utf-8')
    group = re.search(r'<g\s[^>]*id="cvpage2_top".*?</g>', svg, re.S)[0]
    return f'<svg width="0" height="0" aria-hidden="true" style="position:absolute"><defs>{group}</defs></svg>'


def _entry(row, asset):
    name, year = row['conference'], row['year']
    mech = row['counts']['MechInterp']['5']
    comp = row['counts']['CompGen']['5']
    five = row['score_5_total']
    muted = '' if name in CONFERENCES else ' conf-muted'
    mark = f'<img src="openreview/brand/{escape(asset["asset"])}" alt="">'
    if name == 'NeurIPS':
        mark = '<svg viewBox="-0.5 4 26.7 26.7" aria-hidden="true"><use href="#cvpage2_top"/></svg>'
    submitted = row['status'] == 'submitted'
    status = '在审投稿 · 尚未录用' if submitted else '已录用'
    badge = f'<small>{status}</small>' if submitted else ''
    deadline = row['submission_deadline']
    when, date_label = '', ''
    if deadline:
        dt = date.fromisoformat(deadline)
        kind = 'ARR 投稿截止' if name in ('EMNLP', 'ACL') else '全文投稿截止'
        date_label = f'{kind} {deadline}，'
        when = (f'<span class="conf-date" title="{kind} · {deadline}">{CAL}'
                f'<time datetime="{deadline}">{MONTHS[dt.month - 1]} {dt.day}</time></span>')
    label = (f'{name} {year} · {status}，{date_label}共 {five} 篇 5 分论文，'
             f'MechInterp {mech} 篇，CompGen {comp} 篇')
    return f'''<li><a class="conf-link{muted}" data-venue="{name}" href="{escape(row['url'])}" aria-label="{label}">
<span class="conf-mark" title="{escape(asset['description'])}" aria-hidden="true">{mark}</span>
<span class="conf-name">{name}{badge}</span>
{when}
<span class="conf-metrics"><span class="conf-count mech" title="MechInterp 5 分"><span>MechInterp</span><b>{mech}</b></span>
<span class="conf-count comp" title="CompGen 5 分"><span>CompGen</span><b>{comp}</b></span></span>
<span class="conf-total" title="5 分合计 {five} 篇，两个方向均为 5 分的 {mech + comp - five} 篇只计一次">{STAR}<b>{five}</b></span>
{ARROW}</a></li>'''


def render_archive(rows, output):
    deadlines = json.loads(Path(__file__).with_name('submission_deadlines.json').read_text(encoding='utf-8'))
    for row in rows:
        row['submission_deadline'] = deadlines.get(str(row['year']), {}).get(row['conference'])
    rows.sort(key=lambda r: (r['year'], r['submission_deadline'] or ''), reverse=True)
    (output / 'archive.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    assets = _brand_assets(output)
    total = sum(row['score_5_total'] for row in rows)
    parts = [f'''<div class="conf-archive">{_symbol()}<div class="conf-intro"><h2 id="conference-reports">顶会论文归档</h2><div class="conf-sum" title="每场会议内，两个方向都达到 5 分的论文只计一次">{STAR}<b>{total:,}</b> 篇 5 分论文</div><a href="#conference-title">顶会趋势 ↑</a></div>
<div class="conf-years">''']
    for year, group in groupby(rows, key=lambda row: row['year']):
        parts.append(f'<div class="conf-year" id="year-{year}"><h3>{year}</h3>'
                     f'<ul class="conf-list" aria-label="{year} 年会议报告">')
        parts.extend(_entry(row, assets[row['conference']]) for row in group)
        parts.append('</ul></div>')
    parts.append('</div></div>')
    return '\n'.join(parts)
