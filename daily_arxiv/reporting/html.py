"""Self-contained bilingual HTML reader shared by every model backend."""
from html import escape
import base64
import hashlib
from daily_arxiv.paths import DAILY_DIR, KATEX_DIR, TEMPLATE_PATH
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from urllib.parse import urlparse
import os
import shutil

from paper_processing.prompts import CATEGORIES, PROMPT_SHA256, category_labels, DEFAULT_FILTER_EXPRESSION, report_categories
from paper_processing.math_text import MATH_PATTERN, normalize_math_source
from daily_arxiv.reporting.venues import conference_tags


PROCEEDINGS = {
    'aclanthology.org': 'ACL Anthology',
    'proceedings.colm.cc': 'COLM Proceedings',
    'openaccess.thecvf.com': 'CVF Open Access',
}


def pages_theme_css():
    """Use the same palette in each independently rendered Pages document."""
    return TEMPLATE_PATH.with_name('pages-theme.css').read_text(encoding='utf-8')


def heading_font_css():
    """Embed the web subset and its license in self-contained Pages exports."""
    folder = DAILY_DIR / 'vendor' / 'wenkai'
    font = base64.b64encode((folder / 'headings.woff2').read_bytes()).decode('ascii')
    license_text = (folder / 'OFL.txt').read_text(encoding='utf-8')
    return (f'/* {license_text} */\n'
            '@font-face{font-family:"LXGW WenKai";font-display:swap;'
            f'src:url(data:font/woff2;base64,{font}) format("woff2")}}')


def archive_reader(content, href, label):
    """Add Pages navigation and typography only to the exported copy."""
    css = pages_theme_css() + TEMPLATE_PATH.with_name('pages-reader.css').read_text(encoding='utf-8')
    content = content.replace('</head>', f'<style>{css}</style>\n</head>', 1)
    nav = (f'<nav class="archive-nav"><a href="{escape(href)}">← {escape(label)}</a>'
           '<span lang="en">LLM Paper Filter</span></nav>')
    return re.sub(r'(<body\b[^>]*>)', lambda m: m[1] + nav, content, count=1, flags=re.I)


def bookmark_key(paper):
    """Keep an arXiv bookmark stable across protocols and paper revisions."""
    url = paper.get("url", "")
    parsed = urlparse(url)
    if parsed.hostname in ("arxiv.org", "www.arxiv.org", "export.arxiv.org") and parsed.path.startswith("/abs/"):
        return "arxiv:" + re.sub(r"v\d+$", "", parsed.path.removeprefix("/abs/"))
    if parsed.hostname in ('openreview.net', 'www.openreview.net'):
        from urllib.parse import parse_qs
        identifier = parse_qs(parsed.query).get('id', [None])[0]
        if identifier:
            # Retain the existing canonical URL key to preserve old bookmarks.
            return 'url:openreview.net/forum?id=' + identifier
    if parsed.scheme in ("http", "https"):
        return "url:" + parsed.netloc.lower() + parsed.path + ("?" + parsed.query if parsed.query else "")
    return "paper:" + hashlib.sha256((paper.get("title", "") + "\n" + paper.get("abstract", "")).encode()).hexdigest()

MATH_RE = re.compile(MATH_PATTERN, re.S)


def math_markup(text):
    text = normalize_math_source(text)
    parts = []
    start = 0
    for match in MATH_RE.finditer(text):
        parts.append(escape(text[start:match.start()]))
        raw = match.group()
        display = raw.startswith(("$$", r"\["))
        width = 2 if raw.startswith(("$$", r"\(", r"\[")) else 1
        tex = raw[width:-width]
        parts.append(f'<span class="math-source" data-tex="{escape(tex, quote=True)}" data-display="{str(display).lower()}">{escape(raw)}</span>')
        start = match.end()
    parts.append(escape(text[start:]))
    return "".join(parts)


def split_sentences(text, language):
    """Protect math and abbreviations after repairing escaped closing delimiters."""
    if not text:
        return []
    text = normalize_math_source(text)
    protected = []
    def protect(match):
        marker = f"\ue000{len(protected)}\ue001"
        protected.append(match.group())
        return marker
    masked = MATH_RE.sub(protect, text)
    if language == "en":
        masked = re.sub(r"\b(?:e\.g\.|i\.e\.|et al\.|Fig\.|Eq\.|Dr\.|Prof\.|vs\.|etc\.|[A-Z]\.)", protect, masked)
        boundary = r"[.!?]+[\"”’')\]]*(?:\s+|$)"
    else:
        boundary = r"[。！？]+[\"”’）\]]*\s*"
    sentences = []
    start = 0
    for match in re.finditer(boundary, masked):
        sentences.append(masked[start:match.end()])
        start = match.end()
    if start < len(masked):
        sentences.append(masked[start:])
    def restore(sentence):
        return re.sub(r"\ue000(\d+)\ue001", lambda m: protected[int(m.group(1))], sentence)
    return [restore(s) for s in sentences if s.strip()]


def align_sentences(english, chinese):
    """Approximate contiguous alignment, allowing translation splits and merges."""
    en = split_sentences(english, "en")
    zh = split_sentences(chinese, "zh")
    if not en or not zh:
        return en, zh, list(range(len(en))), list(range(len(zh)))
    if len(en) == len(zh):
        return en, zh, list(range(len(en))), list(range(len(zh)))
    def lengths(sentences):
        result = [0]
        for sentence in sentences:
            result.append(result[-1] + max(1, len(MATH_RE.sub("x", sentence).strip())))
        return result
    e, z = lengths(en), lengths(zh)
    n, m = len(en), len(zh)
    scores = {(0, 0): 0.0}
    previous = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if (i, j) not in scores:
                continue
            for a, b in ((1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1)):
                if i + a > n or j + b > m:
                    continue
                el = (e[i + a] - e[i]) / e[-1]
                zl = (z[j + b] - z[j]) / z[-1]
                cost = abs(math.log(el / zl)) + 0.25 * (a + b - 2)
                value = scores[i, j] + cost
                if value < scores.get((i + a, j + b), float("inf")):
                    scores[i + a, j + b] = value
                    previous[i + a, j + b] = (i, j)
    if (n, m) not in previous:
        # Unusual sentence-count ratios: normalized positions still preserve all text.
        size = min(n, m)
        return en, zh, [min(size - 1, i * size // n) for i in range(n)], [min(size - 1, j * size // m) for j in range(m)]
    groups = []
    point = (n, m)
    while point != (0, 0):
        prior = previous[point]
        groups.append((prior, point))
        point = prior
    en_ids, zh_ids = [0] * n, [0] * m
    for group, ((i, j), (end_i, end_j)) in enumerate(reversed(groups)):
        en_ids[i:end_i] = [group] * (end_i - i)
        zh_ids[j:end_j] = [group] * (end_j - j)
    return en, zh, en_ids, zh_ids


def sentence_markup(sentences, ids):
    return "".join(f'<span class="sentence" data-pair="{pair}" tabindex="0">{math_markup(sentence)}</span>' for sentence, pair in zip(sentences, ids))


@lru_cache(maxsize=1)
def math_assets():
    """Inline the pinned engine and fonts so a report remains a single offline file."""
    root = KATEX_DIR
    css = (root / "katex.min.css").read_text(encoding="utf-8")
    def embed(match):
        src = match.group()
        name = re.search(r"url\(([^)]+\.woff2)\)", src).group(1).strip('"\'')
        encoded = base64.b64encode((root / name).read_bytes()).decode("ascii")
        return f'src:url(data:font/woff2;base64,{encoded}) format("woff2")'
    css = re.sub(r"src:[^;{}]+", embed, css)
    license_text = (root / "LICENSE").read_text(encoding="utf-8").replace("*/", "* /")
    js = "/* KaTeX 0.19.0 — MIT license\n" + license_text + "\n*/\n"
    js += (root / "katex.min.js").read_text(encoding="utf-8").replace("</script", r"<\/script")
    return css, js


@lru_cache(maxsize=6)
def priority_marker(priority):
    if priority in ('①', '②', '③', '④', '⑤'):
        rank = ('①', '②', '③', '④', '⑤').index(priority) + 1
        return f'<span class="priority-level" data-priority-level="{rank}">{rank}</span>'
    return '?'


def reading_icon(priority, class_name='reading-icon'):
    from daily_arxiv.filtering.authors import PRIORITY_DESCRIPTIONS
    label = escape(priority + (' · ' + PRIORITY_DESCRIPTIONS[priority] if priority in PRIORITY_DESCRIPTIONS else ''), quote=True)
    return (f'<span class="{class_name}" title="{label}" role="img" '
            f'aria-label="阅读建议：{label}">{priority_marker(priority)}</span>')


def author_markup(analysis):
    """Render independently sourced author factors in a collapsed disclosure."""
    if not analysis:
        return ''
    from daily_arxiv.filtering.authors import validate_author_analysis
    validate_author_analysis(analysis)
    specs = (('first_author_reason', 'first_author_level', '一作发表'),
             ('other_authors_reason', 'other_authors_influential', '其他作者'),
             ('institution_reason', 'institution_influential', '学校机构'))
    status_labels = {'积累深厚': '积累深厚', '已达标': '发表达标', '未达标': '尚未达标',
                     '是': '有影响力', '否': '未见依据', '未知': '未能确认'}
    source_number = 0
    def source_links(sources):
        nonlocal source_number
        links = []
        for source in sources:
            source_number += 1
            links.append(
                f'<a href="{escape(source["url"], quote=True)}" target="_blank" '
                f'rel="noopener noreferrer" title="{escape(source["title"], quote=True)}">[{source_number}]</a>')
        return ' '.join(links)

    # Historical records can have only shared sources. Keep every such link
    # inline when removing the redundant footer, without changing saved data.
    covered = {source['url'] for key, _, _ in specs
               for source in analysis.get(key.removesuffix('_reason') + '_sources', [])}
    covered.update(source['url'] for item in analysis.get('qualifying_papers', [])
                   for source in item.get('sources', [{'title': item['title'], 'url': item['url']}]))
    shared_sources = [source for source in analysis['sources'] if source['url'] not in covered]

    facts = []
    for index, (key, flag, label) in enumerate(specs):
        text = analysis[key]
        factor_sources = list(analysis.get(key.removesuffix('_reason') + '_sources', []))
        if index == 0:
            factor_sources += shared_sources
        inline_sources = (f' <span class="author-sources">{source_links(factor_sources)}</span>'
                          if factor_sources else '')
        raw = analysis[flag]
        # The model may echo its categorical answer before the evidence.
        text = re.sub(r'^\s*' + re.escape(raw) + r'\s*[:：;；。．,，、]\s*', '', text)
        status = status_labels[raw]
        tone = ' answer-muted' if raw in ('否', '未知', '未达标') else ''
        facts.append(f'<p class="author-fact with-answer"><strong>{label}</strong>'
                     f'<span class="author-answer{tone}">{status}</span>'
                     f'<span class="author-evidence">{escape(text)}'
                     + inline_sources
                     + '</span></p>')
    parts = ''.join(facts)
    if analysis.get('qualifying_papers'):
        evidence = ''.join(
            f'<li>{escape(item["title"])} · {escape(item["venue"])} {item["year"]}'
            f"<p>{escape(item['major_author_evidence'])}</p>{source_links(item.get('sources', [{'title': item['title'], 'url': item['url']}]))}</li>"
            for item in analysis['qualifying_papers'])
        parts += '<details><summary>一作历史成果证据</summary><ol>' + evidence + '</ol></details>'
    return ('<details class="author-background" lang="zh-CN"><summary>作者与机构</summary>'
            '<div class="author-content">' + parts
            + '</div></details>')


def generate_mobile_html_report(translated_hits, target_date_str, save_dir, metadata=None, *,
                                page_size=None, asset_dir=None, venue_tags=None):
    conference_report = (metadata or {}).get('source') in ('openreview', 'cvf')
    proceedings = (metadata or {}).get('proceedings_host')
    categories = CATEGORIES if conference_report else report_categories(translated_hits, metadata)
    threshold = 4 if conference_report else (metadata or {}).get('threshold_used', 4)
    def report_score(evaluation):
        return max((evaluation['scores'].get(c, 0) for c in categories), default=0)
    papers = sorted([p for p in translated_hits if report_score(p.get('eval', {})) >= threshold],
                    key=lambda p: report_score(p['eval']), reverse=True)
    from daily_arxiv.filtering.authors import PRIORITIES, PRIORITY_DESCRIPTIONS
    display_priorities = PRIORITIES
    if not conference_report:
        if venue_tags is None:
            venue_tags = conference_tags(papers)

        def author_order(paper):
            a = paper['eval'].get('author_analysis', {})
            rank = display_priorities.index(a.get('priority')) if a.get('priority') in display_priorities else len(display_priorities)
            return (rank, a.get('other_authors_influential') != '是', a.get('institution_influential') != '是') if 'first_author_level' in a else (rank, False, False)
        papers.sort(key=author_order)
    has_author_analysis = not conference_report and (any(p['eval'].get('author_analysis') for p in papers)
                                                   or bool((metadata or {}).get('author_analysis_contract')))
    export_cache_path = Path(save_dir) / '.paper_metadata.json'
    export_cache = json.loads(export_cache_path.read_text()) if export_cache_path.exists() else {}
    cards, index_rows = [], []
    for index, paper in enumerate(papers, 1):
        evaluation = paper["eval"]
        labels = ([c for c in categories if evaluation.get('scores', {}).get(c, 0) >= threshold]
                  if conference_report else [c for c in category_labels(evaluation, threshold) if c in categories])
        badges = "".join(f'<span class="tag" data-tag="{escape(c, quote=True)}">{escape(c)}</span>' for c in labels)
        scores = evaluation.get("scores")
        if scores:
            scores = {c: scores[c] for c in categories if c in scores}
        score = report_score(evaluation)
        badges = "".join(f'<span class="tag{" tag-low" if scores[c] < threshold else ""}" data-tag="{c}">{c} {scores[c]}/5</span>' for c in categories if c in scores)
        analysis = evaluation.get('author_analysis') if not conference_report else None
        priority = analysis.get('priority', '未分析') if analysis else '未分析'
        author_section = author_markup(analysis)
        if has_author_analysis:
            rank = display_priorities.index(priority) if priority in display_priorities else len(display_priorities)
            badges += reading_icon(priority, f'reading-icon reading-tag reading-{rank}')
        score_caption = "/5"
        status = paper.get("status", "Update")
        url = paper.get("url", "")
        if not conference_report and url in venue_tags:
            label, forum = venue_tags[url]
            badges += (f'<a class="tag conference-tag" href="https://openreview.net/forum?id={escape(forum)}" '
                       f'target="_blank" rel="noopener noreferrer" title="查看主会录用记录">{escape(label)}</a>')
        host = urlparse(url).hostname
        reading_source = PROCEEDINGS.get(host, 'OpenReview' if host == 'openreview.net' else 'arXiv')
        if not url.startswith(("https://", "http://")):
            url = "#"
        official_link = ''
        official_url = paper.get('official_url', '')
        if official_url.startswith('https://') and urlparse(official_url).hostname == 'neurips.cc':
            official_link = f'<a href="{escape(official_url, quote=True)}" target="_blank" rel="noopener noreferrer">NeurIPS 官网 ↗</a>'
        extra = export_cache.get(paper.get('url', ''), {})
        export_metadata = {
            'title': paper.get('title', ''), 'authors': paper.get('authors', []),
            'published': paper.get('published'), 'updated': paper.get('updated'),
            'categories': paper.get('arxiv_categories', []), 'url': url,
            'comment': paper.get('comment', extra.get('comment', '未记录')),
            'journal_ref': paper.get('journal_ref', extra.get('journal_ref', '未记录')),
            'author_analysis': analysis,
        }
        en, zh, en_ids, zh_ids = align_sentences(paper.get("abstract", ""), paper.get("zh_abstract") or "暂无中文摘要")
        key = bookmark_key(paper)
        reading_actions = f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">在 {reading_source} 阅读 ↗</a>'
        if url != '#' and (key.startswith('arxiv:') or reading_source == 'OpenReview'):
            open_label = '在 OpenReview 阅读' if reading_source == 'OpenReview' else '查看 arXiv 摘要'
            reading_actions = f"""
    <div class="paper-actions">
      <button type="button" data-copy="entry" aria-label="复制论文条目">
        <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="3" width="8" height="4" rx="1.5"/><path d="M8 5H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2M8 12h8M8 16h5"/></svg>
      </button>
      <button type="button" data-copy="url" data-source="{reading_source}" aria-label="复制 {reading_source} 链接">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.72M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.72-1.72"/></svg>
      </button>
      <a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer" aria-label="{open_label}">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M10 5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5M14 3h7v7M21 3 10 14"/></svg>
      </a>
    </div>
    <span class="copy-status" role="status" hidden></span>
    <textarea class="copy-fallback" aria-label="论文条目或链接，可手动复制" readonly hidden></textarea>"""
        anchor = 'paper-' + hashlib.sha256(key.encode()).hexdigest()[:16]
        index_rows.append(dict(id=anchor, key=key, title=paper.get('title', ''),
                               authors=paper.get('authors', []), url=url,
                               scores=scores, score=score, priority=priority, new=status == 'v1 (New)'))
        cards.append(f'''<article id="{anchor}" class="paper-card" data-reading-priority="{escape(priority, quote=True)}" data-paper-metadata="{escape(json.dumps(export_metadata, ensure_ascii=False), quote=True)}" data-title="{escape(paper.get('title', ''), quote=True)}" data-bookmark-key="{escape(key, quote=True)}" data-categories="{escape(json.dumps(labels), quote=True)}" data-score="{score}" data-category-scores="{escape(json.dumps(scores), quote=True)}" data-new="{str(status == 'v1 (New)').lower()}">
  <div class="card-top"><div class="tags"><span class="result-position" aria-label="当前筛选中的位置">{index}/{len(papers)}</span>{badges}<span class="status">{escape(status)}</span></div><div class="card-actions"><button class="outline-return" type="button" aria-label="返回已收藏阅读目录" title="返回已收藏阅读目录" aria-controls="bookmarked-outline" hidden><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m7 10-4-4 4-4M3 6h12M10 13h11M10 19h11M4 13h.01M4 19h.01"/></svg></button><button class="bookmark-button" type="button" aria-pressed="false" aria-label="收藏这篇论文" title="收藏这篇论文"><span class="bookmark-icon" aria-hidden="true">☆</span></button><span class="score score-{score}">{score}<small>{score_caption}</small></span></div></div>
  <h2>{math_markup(paper.get('title', ''))}</h2>
  <p class="zh-title" lang="zh-CN">{math_markup(paper.get('zh_title', ''))}</p>
  <p class="authors">{escape(', '.join(paper.get('authors', [])))}</p>
  <section class="reason" aria-label="Recommendation Reason">
    <h3>Recommendation Reason <span>推荐理由</span></h3>
    <p lang="en">{math_markup(evaluation.get('reason', 'No recommendation reason available.'))}</p>
    <p lang="zh-CN">{math_markup(evaluation.get('zh_reason') or '暂无中文推荐理由')}</p>
  </section>
  {author_section}
  <details class="abstract" data-mode="both">
    <summary>阅读摘要 <span>Abstract</span></summary>
    <div class="abstract-toolbar"><select class="paper-mode" aria-label="这篇论文的摘要语言"><option value="both">中英对照</option><option value="en">仅英文</option><option value="zh">仅中文</option></select></div>
    <div class="abstract-columns"><section class="abstract-en" lang="en"><h3>ENGLISH</h3><p>{sentence_markup(en, en_ids)}</p></section><section class="abstract-zh" lang="zh-CN"><h3>中文</h3><p>{sentence_markup(zh, zh_ids)}</p></section></div>
  </details>
  <footer><span class="result-position" aria-label="当前筛选中的位置">{index}/{len(papers)}</span>{official_link}{reading_actions}</footer>
</article>''')
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    template = template.replace('{{REPORT_KIND}}', 'conference' if conference_report else 'daily')
    direction_options = "".join(
        f'<div class="direction-row"><label class="direction-name" for="{c}-mode">{c}</label>'
        f'<select id="{c}-mode" data-direction-mode="{c}" aria-label="{c} 匹配方式">'
        f'<option value="ignore"{" selected" if c not in ("MechInterp", "CompGen") else ""}>不限</option>'
        f'<option value="include"{" selected" if c in ("MechInterp", "CompGen") else ""}>匹配</option>'
        '<option value="exclude">NOT · 排除</option></select>'
        f'<select id="{c}-score" data-direction-score="{c}" aria-label="{c} 分数">'
        '<option value="4">4 分</option><option value="5" selected>5 分</option>'
        '<option value="4,5">4 和 5 分</option></select></div>'
        for c in categories)
    display_label = target_date_str
    if conference_report:
        display_label = f"{metadata['conference']} {metadata['conference_year']}"
        if metadata.get('paper_status') == 'submitted':
            display_label += ' · 在审投稿'
        elif metadata.get('discovery_method') == 'openreview_decisions':
            display_label += ' · 已录用'
        template = template.replace('</head>', '''<style>
.stat-status,.stat-priorities{display:none}
.stats,.direction-filters{grid-template-columns:repeat(2,minmax(0,1fr))}
@media(max-width:760px){.stats,.direction-filters{grid-template-columns:1fr}}
</style></head>''', 1)
        title = escape(metadata['conference']) if proceedings else 'OpenReview'
        template = template.replace('Daily ArXiv', title + ' Papers')
        template = template.replace('(MechInterp=5 OR CompGen=4) AND NOT Systems=5',
                                    'MechInterp=5 OR CompGen=4')
    author_controls = ''
    default_expression = DEFAULT_FILTER_EXPRESSION
    if has_author_analysis:
        author_controls = '<div class="direction-row reading-filters"><span class="direction-name">阅读优先级</span><div class="priority-options">' + ''.join(
            f'<label class="filter-chip reading-chip" title="{escape(label + (" · " + PRIORITY_DESCRIPTIONS[label] if label in PRIORITY_DESCRIPTIONS else ""), quote=True)}"><input type="checkbox" aria-label="{label}" data-reading-priority="{label}"'
            + (' checked' if label in display_priorities[:2] else '') + f'><span aria-hidden="true">{priority_marker(label)}</span></label>'
            for label in (*display_priorities, '未分析') if label != '未分析' or any(
                not p['eval'].get('author_analysis') for p in papers)) + '</div></div>'
        default_expression = (f'(({DEFAULT_FILTER_EXPRESSION}) AND (优先级=① OR 优先级=②))'
                              ' OR (MechInterp=5 AND CompGen=5)')
    reading_command = ''
    if not conference_report and not (metadata or {}).get('preview'):
        reading_command = (
            f'<button type="button" id="copy-reading-command" data-day="{escape(target_date_str, quote=True)}" '
            'title="按目录顺序复制本日报收藏的论文版本，粘贴到服务器仓库根目录的终端生成讲解和作者介绍">'
            '复制生成命令</button>')
    template = template.replace('{{READING_COMMAND}}', reading_command)
    template = template.replace('{{RESET_LABEL}}', '默认筛选' if has_author_analysis else '重置筛选')
    template = template.replace('{{AUTHOR_FILTERS}}', author_controls)
    template = template.replace('方向与分数筛选', '筛选条件')
    template = template.replace('(MechInterp=5 OR CompGen=4) AND NOT Systems=5',
                                '(MechInterp=5 OR CompGen=5) AND 优先级=①' if has_author_analysis else DEFAULT_FILTER_EXPRESSION)
    content = template.replace("{{DATE}}", escape(display_label)).replace("{{DIRECTION_OPTIONS}}", direction_options)
    source_note = ''
    if (metadata or {}).get('discovery_method') == 'neurips_official_website':
        source_note = '<p class="subtitle">NeurIPS 官方网站公开元数据 · 覆盖当前公开的主会录用列表，后续可能更新。</p>'
    if (metadata or {}).get('preview'):
        source_note = ('<p class="preview-note" role="note">界面预览 · 论文标题与摘要取自本地日报；'
                       '作者背景、知名度和阅读建议均为布局示例，非真实调查结论。未联网分析、未发布。</p>')
    content = content.replace('{{SOURCE_NOTE}}', source_note)
    content = content.replace("{{DEFAULT_EXPRESSION}}", escape(default_expression, quote=True))
    content = content.replace("{{DEFAULT_EXPRESSION_JSON}}", json.dumps(default_expression))
    note = "各方向独立选择 4 分、5 分或 4 和 5 分，支持 AND / OR / NOT；自定义表达式支持括号，裸方向名表示 4 或 5 分"
    if has_author_analysis:
        note += ' · ① 一作≥3篇，② 一作1–2篇，③ 其他作者有影响力，④ 仅机构有影响力，⑤ 均未达标；历史成果均为主要作者顶会／顶刊正式发表，排除本篇。'
    if metadata and metadata.get("filter_prompt_sha256") not in (None, PROMPT_SHA256):
        note = "这份报告使用此前版本的研究兴趣与评分规则；更新规则需要重新筛选原始论文。"
    elif not papers and not (metadata and metadata.get("filter_categories") == list(CATEGORIES)):
        note = "分类版本未记录；无法从空结果确认 Reasoning 和 Systems 是否已单独评估。"
    if metadata and metadata.get("source") == "recently_public":
        dates = metadata["submission_date_range"]
        kind = metadata.get('batch_kind')
        if kind == 'latest_updates':
            note += f" · 最新论文版本；收录日期：{metadata['collected_on']}（北京时间）"
        else:
            note += f" · 本次抓取日期：{target_date_str}（北京时间）"
        note += f"；版本提交时间：{dates[0]} 至 {dates[1]}"
        if metadata.get('metadata_datestamp_range'):
            changed = metadata['metadata_datestamp_range']
            note += f"；公开元数据修改日期：{changed[0]} 至 {changed[1]}（UTC）"
    if metadata and metadata.get('date_basis') == 'metadata_datestamp':
        note += f" · OAI 元数据修改日期：{target_date_str}（服务端记录日期）；每篇论文仅保留最新版本，版本提交时间单独记录"
    if conference_report:
        if metadata.get('paper_status') == 'submitted':
            note += f" · {metadata['conference']} {metadata['conference_year']} 主会公开在审投稿，尚未录用；不含已决定、撤稿及非公开论文，公开范围可能不完整；请使用 refresh 更新"
        elif proceedings:
            note += f" · {metadata['conference']} {metadata['conference_year']} 主会已录用论文（{PROCEEDINGS[proceedings]}）；默认展示任一方向达到 5 分的论文"
        else:
            provider = 'NeurIPS 官方网站公开元数据' if metadata.get('discovery_method') == 'neurips_official_website' else 'OpenReview 公开元数据'
            note += f" · {metadata['conference']} {metadata['conference_year']} 主会已录用论文（{provider}）；当年列表可能继续更新"
    content = content.replace("{{CLASSIFICATION_NOTE}}", escape(note))
    directory = Path(save_dir) / "html_reports"
    directory.mkdir(parents=True, exist_ok=True)
    css, js = math_assets()
    reader_js = TEMPLATE_PATH.with_name('reader.js').read_text(encoding='utf-8')
    reader_data = None
    if page_size is not None:
        if type(page_size) is not int or page_size < 1:
            raise ValueError('page_size must be a positive integer')
        content_digest = hashlib.sha256(f'page_size={page_size}\n'.encode())
        for card in cards:
            content_digest.update(card.encode())
        identity = content_digest.hexdigest()[:16]
        data_name = f'data_{target_date_str}_{identity}'
        data_dir = directory / data_name
        data_dir.mkdir(exist_ok=True)
        for offset in range(0, len(cards), page_size):
            name = f'{offset // page_size}.json'
            (data_dir / name).write_text(json.dumps(cards[offset:offset + page_size], ensure_ascii=False), encoding='utf-8')
            for position in range(offset, min(offset + page_size, len(cards))):
                index_rows[position]['chunk'] = f'{data_name}/{name}'
                index_rows[position]['slot'] = position - offset
        reader_data = {'pageSize': page_size, 'papers': index_rows}
        cards = []
        assets = Path(asset_dir) if asset_dir else directory / 'assets'
        assets.mkdir(parents=True, exist_ok=True)
        def asset(name, value):
            stem, suffix = name.rsplit('.', 1)
            filename = f'{stem}.{hashlib.sha256(value.encode()).hexdigest()[:16]}.{suffix}'
            path = assets / filename
            if not path.exists():
                path.write_text(value, encoding='utf-8')
            return escape(Path(os.path.relpath(path, directory)).as_posix(), quote=True)
        content = content.replace('{{MATH_STYLESHEET}}', f'<link rel="stylesheet" href="{asset("katex.css", css)}">')
        content = content.replace('<script>{{MATH_JS}}</script>', f'<script src="{asset("katex.js", js)}"></script>')
        content = content.replace('<script>{{READER_JS}}</script>', f'<script src="{asset("reader.js", reader_js)}"></script>')
        css = ''
    content = content.replace('{{MATH_STYLESHEET}}', '')
    content = content.replace("{{MATH_CSS}}", css).replace("{{MATH_JS}}", js)
    content = content.replace('{{READER_JS}}', reader_js.replace('</script', r'<\/script'))
    content = content.replace('{{READER_DATA}}', json.dumps(reader_data, ensure_ascii=False).replace('<', r'\u003c'))
    content = content.replace("{{TOTAL}}", str(len(papers))).replace("{{CARDS}}", "\n".join(cards))
    path = directory / f"report_{target_date_str}.html"
    path.write_text(content, encoding="utf-8")
    if page_size is not None:
        for stale in directory.glob(f'data_{target_date_str}_*'):
            if stale.is_dir() and stale.name != data_name:
                shutil.rmtree(stale)
    return str(path)
