"""Match arXiv cards to public, accepted main-track papers without network access."""
from collections import defaultdict
from functools import lru_cache
import json
import re
import unicodedata
import warnings

from daily_arxiv.paths import PROJECT_DIR
from openreview.fetching import CONFERENCES, is_accepted_paper


def _key(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def _authors(paper):
    # arXiv may store a comma-separated list inside a single array element.
    names = {_key(part) for name in paper.get('authors', []) for part in name.split(',')}
    return names - {'', 'anonymous', 'anonymousauthors', 'etal'}


@lru_cache(maxsize=1)
def _accepted_index(snapshots):
    """Parse once per snapshot revision, even when exporting many daily reports."""
    index = defaultdict(list)
    for path, conference, year, _mtime in snapshots:
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
            meta = payload['metadata']
            if (meta.get('source') != 'openreview' or meta.get('track') != 'main'
                    or meta.get('paper_status') != 'accepted' or meta.get('conference') != conference
                    or meta.get('conference_year') != year):
                continue
            for row in payload['papers']:
                forum = row.get('openreview_id', '')
                if (row.get('status') == f'{conference} {year} Accepted'
                        and is_accepted_paper(row, conference, year)
                        and re.fullmatch(r'[A-Za-z0-9_-]+', forum)):
                    index[_key(row['title'])].append((_authors(row), f'{conference} {year}', forum))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            warnings.warn(f'Cannot read conference snapshot {path}: {exc}')
    return index


def conference_tags(papers):
    """Return a venue and forum ID only for unambiguous title + author matches."""
    root = PROJECT_DIR / 'openreview' / 'paper_info'
    snapshots = []
    for path in sorted(root.glob('*_????/papers_????-01-01.json')):
        conference, year = path.parent.name.rsplit('_', 1)
        if conference in CONFERENCES and year.isdigit() and path.name == f'papers_{year}-01-01.json':
            snapshots.append((path, conference, int(year), path.stat().st_mtime_ns))
    index = _accepted_index(tuple(snapshots))
    tags = {}
    for paper in papers:
        title = _key(paper.get('title', ''))
        if not title or title not in index:
            continue
        names = _authors(paper)
        matches = {(label, forum) for authors, label, forum in index[title]
                   if len(names & authors) >= 2 or (names and names == authors)}
        if len(matches) == 1:
            tags[paper['url']] = matches.pop()
    return tags
