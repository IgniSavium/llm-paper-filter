"""Export completed daily reports and publish an isolated GitHub Pages branch."""
import argparse
from datetime import date, datetime, timedelta
import fcntl
import hashlib
from html import escape
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from zoneinfo import ZoneInfo

from daily_arxiv.paths import PROJECT_DIR, RUNS_DIR
from paper_processing.prompts import (
    CATEGORIES, LEGACY_CATEGORIES, REVIEW_INSTRUCTIONS, PAUSED_DIRECTIONS, report_categories,
)
from daily_arxiv.filtering.authors import AUTHOR_PROMPT, PRIORITIES
from daily_arxiv.reporting.artifacts import load_completed_report
from daily_arxiv.reporting.html import archive_reader, generate_mobile_html_report, heading_font_css, pages_theme_css
from daily_arxiv.reporting.venues import conference_tags

FIRST_DATE = '2026-10-08'
DAILY_PUBLICATION_THRESHOLD = 5


def report_generation_digest(reports):
    """Track result changes separately from the version of the HTML renderer."""
    return hashlib.sha256(json.dumps(reports, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def release_cutoff(now=None, timezone='Asia/Shanghai', day_lag=2):
    now = now or datetime.now(ZoneInfo(timezone))
    return (now.astimezone(ZoneInfo(timezone)).date() - timedelta(days=day_lag)).isoformat()


def _archive_month(month, days, expanded):
    # Use a shared scale within each month. Directions can overlap.
    categories = list(dict.fromkeys(key for day in days for key in day['score_5_counts']))
    scale = max((n for day in days for n in day['score_5_counts'].values()), default=0) or 1
    priorities = any(day.get('priority_counts') for day in days)
    year, number = month.split('-')
    count = sum(bool(day['url']) for day in days)
    paired = categories == ['MechInterp', 'CompGen'] and priorities
    layout = 'ledger'
    if len(categories) > 2:
        layout += ' legacy'
    elif paired:
        layout += ' paired'
    if priorities:
        layout += ' with-priority'
    columns = ''.join(f'<span class="direction {key}">{key}</span>' for key in categories)
    if priorities:
        columns += '<span class="priority-label" title="合计优先级 ① 与 ② 的论文数">优先读 <small>① + ②</small></span>'
        if paired:
            tiers = ''.join(f'<span>{tier}</span>' for tier in PRIORITIES)
            if any(day.get('priority_unanalyzed') for day in days):
                tiers += '<span>未分析</span>'
            columns += f'<span class="tier-labels">{tiers}</span>'
    heading = (f'<summary><span class="month-title">{year} 年 {int(number)} 月</span>'
               f'<span class="month-meta">{count} 份日报</span></summary>')
    labels = ('<div class="columns column-labels" aria-hidden="true">'
              f'<span>日期</span><span>候选</span>{columns}</div>')
    rows = '\n'.join(_archive_row(day, categories, scale, priorities) for day in days)
    opened = ' open' if expanded else ''
    return (f'<details class="archive-month" data-month="{month}"{opened}>{heading}'
            f'<div class="{layout}" style="--directions:{len(categories)}">{labels}'
            f'<div class="series"><ul class="archive">{rows}</ul>'
            '<svg aria-hidden="true"></svg></div></div></details>')


def _archive_row(row, categories, scale, priorities):
    iso = row['date']
    day = date.fromisoformat(iso)
    weekday = '一二三四五六日'[day.weekday()]
    stamp = (f'<time datetime="{iso}" aria-label="{iso} 周{weekday}">'
             f'{day:%m.%d}<small>周{weekday}</small></time>')
    if not row['url']:
        detail = '未找到有效更新' if row['status'] == 'no_updates' else '无符合筛选条件的论文'
        return f'<li class="columns archive-empty" aria-description="{detail}">{stamp}</li>'

    cells = []
    for key in categories:
        value = row['score_5_counts'].get(key)
        label = f'<span class="sr-only score-label">{key} 5 分 </span>'
        if value is None:
            cells.append(f'<span class="score missing">{label}—</span>')
        else:
            cells.append(f'<span class="score {key}" data-ratio="{value / scale:.4f}">{label}{value}</span>')

    breakdown = ''
    counts = row.get('priority_counts')
    if counts:
        total = counts['①'] + counts['②']
        cells.append(f'<b class="priority-total" data-ratio="{total / scale:.4f}">'
                     f'<span class="sr-only">优先读 ① + ② </span>{total}</b>')
        tiers = ''.join(f'<span><span class="tier">{tier} </span>{counts[tier]}</span>' for tier in PRIORITIES)
        if row.get('priority_unanalyzed'):
            tiers += f'<span class="unrated"><span class="tier">未分析 </span>{row["priority_unanalyzed"]}</span>'
        breakdown = f'<span class="breakdown">{tiers}</span>'
    elif priorities:
        cells.append('<span class="priority-total missing"><span class="sr-only">优先级未分析</span>—</span>')
    return (f'<li><a class="columns entry" href="{row["url"]}">{stamp}'
            f'<span class="candidates"><span class="sr-only">候选 </span>{row["papers"]}</span>{"".join(cells)}'
            f'<span class="go" aria-hidden="true">↗</span>{breakdown}</a></li>')


def _render_index(entries, latest, first_date, conference_section):
    """Render the archive independently of snapshot selection and file updates."""
    months = {}
    for row in entries:
        months.setdefault(row['date'][:7], []).append(row)
    # A month can begin with empty days. Keep the latest readable month visible too.
    latest_month = latest['date'][:7] if latest else None
    groups = [_archive_month(month, days, index == 0 or month == latest_month)
              for index, (month, days) in enumerate(months.items())]
    if latest:
        latest_card = (f'<a class="latest" href="{latest["url"]}">'
                       '<strong>阅读最新日报 <span aria-hidden="true">→</span></strong>'
                       f'<time datetime="{latest["date"]}">{latest["date"]}</time>'
                       f'<span>{latest["papers"]} 篇候选</span></a>')
    elif entries:
        latest_card = '<p>暂无有效日报，已检查的日期见下方归档。</p>'
    else:
        latest_card = f'<p>首份日报 · {first_date} 正在生成评分和双语摘要。</p>'
    # Use the actual prompt sections, so the displayed rubric follows code changes.
    interests, common = REVIEW_INSTRUCTIONS.split('READING PREFERENCE', 1)
    intro, directions = interests.split('RESEARCH INTERESTS', 1)
    sections = re.split(r'(?m)^\d+\. ', directions)[1:]
    if len(sections) != len(CATEGORIES):
        raise ValueError('Expected one prompt section per research category')
    prompt_cards = []
    for category, section in zip(CATEGORIES, sections):
        heading, text = section.strip().split('\n', 1)
        subtitle = heading.split(' — ', 1)[1]
        prompt_cards.append(f'<details><summary>{escape(category)}<small>{escape(subtitle)}</small></summary>'
                            f'<pre class="prompt" lang="en">{escape(text.strip())}</pre></details>')
    historical_sections = re.split(r'(?m)^\d+\. ', PAUSED_DIRECTIONS)[1:]
    paused_cards = []
    paused_categories = [category for category in LEGACY_CATEGORIES if category not in CATEGORIES]
    for category, section in zip(paused_categories, historical_sections, strict=True):
        heading, text = section.strip().split('\n', 1)
        subtitle = heading.split(' — ', 1)[1]
        paused_cards.append(f'<details><summary>{escape(category)}<small>{escape(subtitle)}</small></summary>'
                            f'<pre class="prompt" lang="en">{escape(text.strip())}</pre></details>')
    page = (Path(__file__).parent / 'templates/index.html').read_text(encoding='utf-8')
    replacements = {'PAGES_STYLE': pages_theme_css() + heading_font_css(),
                    'LATEST_CARD': latest_card, 'ARCHIVE_GROUPS': ''.join(groups),
                    'CATEGORY_PROMPTS': ''.join(prompt_cards),
                    'PAUSED_CATEGORY_PROMPTS': ''.join(paused_cards),
                    'AUTHOR_PROMPT': escape(AUTHOR_PROMPT.strip()),
                    'COMMON_PROMPT': escape(intro.strip() + '\n\nREADING PREFERENCE' + common)}
    for key, value in replacements.items():
        page = page.replace('{{' + key + '}}', value)
    shortcut = ''
    if 'id="conference-reports"' in conference_section:
        css = (Path(__file__).parent / 'templates/conferences.css').read_text(encoding='utf-8')
        page = page.replace('</head>', f'<style>{css}</style>\n</head>', 1)
        shortcut = '<a href="#conference-reports" class="top-action conf-shortcut">顶会论文</a>'
    if 'id="conference-statistics"' in conference_section:
        shortcut += '<a href="#conference-title" class="top-action">顶会趋势</a>'
    page = page.replace('{{CONFERENCE_SHORTCUT}}', shortcut)
    page = page.replace('{{CONFERENCE_SECTION}}', conference_section)
    return page


def export_site(model_dir, destination, first_date=FIRST_DATE, through_date=None, allow_pending=False,
                update_openreview=False):
    through_date = min(through_date or release_cutoff(), release_cutoff())
    date.fromisoformat(first_date)
    date.fromisoformat(through_date)
    destination = Path(destination)
    reports = destination / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    entries = []
    archive_path = destination / 'archive.json'
    previous = ({row['date']: row for row in json.loads(archive_path.read_text())}
                if archive_path.exists() else {})
    for translated_path in sorted((Path(model_dir) / 'hits_zh').glob('hits_zh_*.json'), reverse=True):
        match = re.fullmatch(r'hits_zh_(\d{4}-\d{2}-\d{2})\.json', translated_path.name)
        if not match or not first_date <= match[1] <= through_date:
            continue
        day = match[1]
        # Require final translated output as well as HTML; only run this exporter
        # after the runner has finished (the scheduler supplies its completed date).
        complete = load_completed_report(model_dir, day)
        payload = complete['hits_zh']
        categories = report_categories(complete['all_papers']['all_papers_evaluated'], payload['metadata'])
        published = [paper for paper in payload['hits_zh']
                     if any(paper.get('eval', {}).get('scores', {}).get(category) == DAILY_PUBLICATION_THRESHOLD
                            for category in categories)]
        priorities = [(paper.get('eval', {}).get('author_analysis') or {}).get('priority')
                      for paper in published]
        priority_counts = {tier: priorities.count(tier) for tier in PRIORITIES}
        priority_summary = ({'priority_counts': priority_counts,
                             'priority_unanalyzed': sum(tier not in PRIORITIES for tier in priorities)}
                            if any(priority_counts.values()) else {})
        venue_tags = conference_tags(published) if published else {}
        generation = None
        if categories == LEGACY_CATEGORIES:
            # Preserve historical HTML unless the day's papers or their tags changed.
            generation = report_generation_digest(dict(complete, venue_tags=venue_tags) if venue_tags else complete)
        existing = previous.get(day, {})
        existing_path = reports / f'report_{day}.html'
        if (generation and existing.get('report_generation_sha256') == generation
                and existing.get('url') == f'reports/report_{day}.html'
                and set(existing.get('score_5_counts', {})) == set(LEGACY_CATEGORIES)
                and existing_path.is_file()
                and hashlib.sha256(existing_path.read_bytes()).hexdigest() == existing.get('html_sha256')):
            # Published historical snapshots keep their original reading experience.
            # Changed source results or modified HTML are rebuilt and validated below.
            entries.append(dict(existing, **priority_summary))
            continue
        if not published:
            all_papers = complete['all_papers']
            hits = complete['hits']
            if (all_papers['metadata']['target_date'] != day or hits['metadata']['target_date'] != day
                    or (not payload['hits_zh'] and hits['hits'])):
                raise ValueError(f'Incomplete empty report: {day}')
            status = 'no_updates' if not all_papers['all_papers_evaluated'] else 'no_matches'
            entries.append({'date': day, 'url': None, 'papers': 0, 'status': status,
                            'score_5_counts': {category: 0 for category in categories}})
            continue
        # Render from the validated generation. This also upgrades legacy readers
        # locally, without rescoring or trusting their old, unversioned HTML.
        metadata = dict(payload['metadata'], threshold_used=DAILY_PUBLICATION_THRESHOLD,
                        total_hits=len(published),
                        new_papers=sum(paper.get('status') == 'v1 (New)' for paper in published))
        metadata['version_updates'] = len(published) - metadata['new_papers']
        source = Path(generate_mobile_html_report(published, day, destination, metadata=metadata,
                                                  venue_tags=venue_tags))
        content = source.read_text(encoding='utf-8')
        content = archive_reader(content, '../index.html', '日报归档')
        (reports / source.name).write_text(content, encoding='utf-8')
        source.unlink()
        counts = {category: sum(p.get('eval', {}).get('scores', {}).get(category) == 5
                                for p in published) for category in categories}
        entry = {'date': day, 'url': 'reports/' + source.name,
                 'papers': len(published), 'score_5_counts': counts, **priority_summary}
        if generation:
            entry.update(report_generation_sha256=generation,
                         html_sha256=hashlib.sha256((reports / source.name).read_bytes()).hexdigest())
        entries.append(entry)
    if (not entries or entries[-1]['date'] != first_date) and not (allow_pending and not entries):
        raise ValueError(f'Starting report {first_date} must exist before publication')
    keep = {Path(row['url']).name for row in entries if row['url']}
    for stale in reports.glob('report_*.html'):
        if stale.name not in keep:
            stale.unlink()
    if update_openreview:
        from openreview.site import export_openreview
        conference_section = export_openreview(PROJECT_DIR / 'openreview', destination)
    else:
        # Conference snapshots are updated manually. Daily publication preserves
        # the existing section and assets, without loading or rendering corpora.
        previous = destination / 'index.html'
        existing = previous.read_text(encoding='utf-8') if previous.exists() else ''
        match = re.search(r'<section id="openreview"[ >].*?</section>', existing, re.S)
        conference_section = match[0] if match else ''
    latest = next((row for row in entries if row['url']), None)
    page = _render_index(entries, latest, first_date, conference_section)
    (destination / 'index.html').write_text(page, encoding='utf-8')
    url = escape(latest['url'] if latest else 'index.html', quote=True)
    (destination / 'latest.html').write_text(f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={url}"><title>最新日报</title></head><body><a href="{url}">阅读最新日报</a></body></html>', encoding='utf-8')
    (destination / '.nojekyll').touch()
    temporary_reports = destination / 'html_reports'
    if temporary_reports.is_dir() and not any(temporary_reports.iterdir()):
        temporary_reports.rmdir()
    (destination / 'archive.json').write_text(json.dumps(entries, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return entries


def publish_site(through_date, model_dir=None, allow_pending=False, update_openreview=False):
    model_dir = Path(model_dir or RUNS_DIR / 'gpt-6-luna_runs')
    root = RUNS_DIR / '.site'
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        remote = subprocess.check_output(['git', 'remote', 'get-url', 'origin'], cwd=PROJECT_DIR, text=True).strip()
        # Fresh shallow clone avoids stale checkout state after failed pushes.
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            checkout = Path(temporary) / 'pages'
            def git(*args, cwd=checkout, check=True):
                return subprocess.run(['git', *args], cwd=cwd, check=check, text=True,
                                      capture_output=True, timeout=120,
                                      env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})
            exists = git('ls-remote', '--heads', remote, 'gh-pages', cwd=PROJECT_DIR).stdout.strip()
            if exists:
                git('clone', '--depth', '1', '--branch', 'gh-pages', remote, str(checkout), cwd=PROJECT_DIR)
            else:
                checkout.mkdir()
                git('init', '-b', 'gh-pages')
                git('remote', 'add', 'origin', remote)
            git('config', 'user.name', 'arXiv Daily Publisher')
            git('config', 'user.email', 'IgniSavium@users.noreply.github.com')
            entries = export_site(model_dir, checkout, through_date=through_date, allow_pending=allow_pending,
                                  update_openreview=update_openreview)
            latest_date = next((row['date'] for row in entries if row['url']), None)
            # The isolated checkout contains only website artifacts; this also
            # handles a site with no linked reports and stages removed pages.
            git('add', '-A')
            if git('diff', '--cached', '--quiet', check=False).returncode == 0:
                return {'status': 'unchanged', 'latest_date': latest_date}
            git('commit', '-m', f'Publish daily arXiv through {latest_date or "pending first report"}')
            git('push', 'origin', 'gh-pages')
            return {'status': 'pushed', 'latest_date': latest_date}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-date', default=release_cutoff())
    parser.add_argument('--output', type=Path, help='Export locally without pushing')
    parser.add_argument('--allow-pending', action='store_true', help='Bootstrap an empty site while the first report is being generated')
    parser.add_argument('--update-openreview', action='store_true',
                        help='Manually rebuild conference readers/statistics assets; daily exports preserve the published version')
    args = parser.parse_args()
    if args.output:
        result = export_site(RUNS_DIR / 'gpt-6-luna_runs', args.output, through_date=args.through_date, allow_pending=args.allow_pending, update_openreview=args.update_openreview)
    else:
        result = publish_site(args.through_date, allow_pending=args.allow_pending, update_openreview=args.update_openreview)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
