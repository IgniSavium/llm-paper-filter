"""Resolve an accepted reading list by forum ID, independent of the Pages exporter."""
import json
import re

from daily_arxiv.filtering.prompts import CATEGORIES
from daily_arxiv.reporting.artifacts import load_completed_report

TOP_RATED = 'ICLR_2027_top_rated'
VENUE = 'ICLR.cc/2027/Conference'
GROUPS = ('444', '4443', '44')


def accepted_report(runs, corpus):
    match = re.fullmatch(r'(ICLR|NeurIPS|ICML)_(\d{4})', corpus)
    if not match:
        raise ValueError('Expected a conference and year, e.g. NeurIPS_2026')
    report = load_completed_report(runs / 'gpt-6-luna_runs' / corpus, f'{match[2]}-01-01')
    meta = report['hits_zh']['metadata']
    if (meta['paper_status'] != 'accepted' or meta['conference'] != match[1]
            or meta['conference_year'] != int(match[2])):
        raise ValueError('Expected a matching accepted conference report')
    return report


def by_id(papers):
    selected = {}
    for paper in papers:
        key = paper['openreview_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', key) or key in selected:
            raise ValueError('Invalid or duplicate forum ID')
        selected[key] = paper
    return selected


def rated_selection(rows):
    """Read the same selection.json used by archived and new rating batches."""
    selected = {}
    seen = set()
    for row in rows:
        reviews = row['reviews']
        scores = row['scores']
        if (scores not in GROUPS or not isinstance(row['number'], int)
                or row['number'] <= 0 or len(reviews) != len(scores)):
            raise ValueError('Invalid review group')
        for (rating, confidence, review_id), expected in zip(reviews, scores):
            if (rating != int(expected) or type(confidence) is not int
                    or not re.fullmatch(r'[A-Za-z0-9_-]+', review_id) or review_id in seen):
                raise ValueError('Invalid or duplicate official review')
            seen.add(review_id)
        key = row['id']
        if (not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', key) or key in selected
                or row['url'] != f'https://openreview.net/forum?id={key}'
                or not re.fullmatch(r'[A-Za-z0-9_-]+', row['decision'])):
            raise ValueError('Invalid or duplicate rated paper')
        selected[key] = dict(row, openreview_id=key)
    if not selected:
        raise ValueError('Empty rating selection')
    return selected


def reading_list(runs, corpus):
    if corpus == TOP_RATED:
        path = runs / 'local_reading' / corpus / 'selection.json'
        if not path.exists():
            raise ValueError('Run python -m openreview.local_reading.ratings first')
        return rated_selection(json.loads(path.read_text(encoding='utf-8')))
    report = accepted_report(runs, corpus)
    return by_id(p for p in report['hits_zh']['hits_zh']
                 if any(p['eval']['scores'][c] == 5 for c in CATEGORIES))
