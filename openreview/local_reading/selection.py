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


WORKSHOPS = re.compile(r'([a-z]+)([0-9]{4})-workshops')


def reading_root(runs, corpus):
    if WORKSHOPS.fullmatch(corpus):
        return runs / corpus / 'local_reading'
    return runs / 'local_reading' / corpus


def five_point(papers):
    return by_id(p for p in papers if any(p['eval']['scores'][c] == 5 for c in CATEGORIES))


def workshop_list(batch, conference, year):
    """A batch contains only the workshop reports selected for this run."""
    items = []
    for directory in sorted((batch / 'gpt-6-luna_runs').iterdir()):
        if not directory.is_dir() or directory.name.startswith('.'):
            continue
        report = load_completed_report(directory, f'{year}-01-01')['hits_zh']
        meta = report['metadata']
        if (meta.get('paper_status') != 'accepted' or meta.get('track') != 'workshop'
                or meta.get('conference_year') != int(year)
                or meta.get('conference', '').lower() != conference
                or meta.get('venueid') != f"{meta['conference']}.cc/{year}/Workshop/{directory.name}"):
            raise ValueError(f'Invalid workshop metadata: {directory.name}')
        for paper in report['hits_zh']:
            if paper.get('workshop') != directory.name or paper.get('venueid') != meta['venueid']:
                raise ValueError(f'Mismatched workshop paper: {directory.name}')
            items.append(paper)
    if not items:
        raise ValueError('No completed workshop hits')
    selected = five_point(items)
    queue = batch / 'pdf-queue.json'
    if queue.exists():
        ids = json.loads(queue.read_text(encoding='utf-8'))
        if len(ids) != len(selected) or set(ids) != selected.keys():
            raise ValueError('Workshop PDF queue differs from the verified five-point selection')
    return selected


def reading_list(runs, corpus):
    match = WORKSHOPS.fullmatch(corpus)
    if match:
        return workshop_list(runs / corpus, *match.groups())
    if corpus == TOP_RATED:
        path = runs / 'local_reading' / corpus / 'selection.json'
        if not path.exists():
            raise ValueError('Run python -m openreview.local_reading.ratings first')
        return rated_selection(json.loads(path.read_text(encoding='utf-8')))
    report = accepted_report(runs, corpus)
    return five_point(report['hits_zh']['hits_zh'])
