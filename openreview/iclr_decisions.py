"""Join public ICLR 2027 decisions to the scored submission snapshot by forum ID."""
import argparse
from datetime import datetime, timezone

from daily_arxiv.reporting.artifacts import load_completed_report
from daily_arxiv.filtering.codex import CodexClient
from daily_arxiv.filtering.pipeline import process_batches, save_reports
from daily_arxiv.filtering.prompts import CATEGORIES, evaluation_score, normalize_evaluation
from openreview.fetching import (
    API_URLS, BASE_DIR, OpenReviewClient, load_credentials, normalize_note, value,
)

VENUE = 'ICLR.cc/2027/Conference'
DAY = '2027-01-01'


def public_acceptances(client):
    """Use chair decisions while the venue still labels papers as submissions."""
    submissions = client.query_notes(API_URLS[0], {
        'content.venueid': VENUE + '/Submission', 'sort': 'number:asc',
        'select': 'id,number,forum,invitations,content.venueid,content.venue,content.title,'
                  'content.abstract,content.authors,readers',
    })
    active = {note['id']: note for note in submissions}
    decisions = client.query_notes(API_URLS[0], {'parentInvitations': VENUE + '/-/Decision'})
    seen, accepted = set(), {}
    for note in decisions:
        forum = note.get('forum')
        paper = active.get(forum)
        field = note['content']['decision']
        if (not paper or forum in seen or note.get('replyto') != forum or note.get('ddate')
                or note.get('domain') != VENUE or note.get('signatures') != [VENUE + '/Program_Chairs']
                or 'everyone' not in note.get('readers', [])
                or 'everyone' not in field.get('readers', ['everyone'])
                or f"{VENUE}/Submission{paper['number']}/-/Decision" not in note['invitations']
                or paper['forum'] != forum or VENUE + '/-/Submission' not in paper['invitations']):
            raise ValueError(f'Unverified or duplicate ICLR decision for {forum}')
        seen.add(forum)
        if value(note['content'], 'decision') == 'Accept':
            current = normalize_note(paper, 'ICLR', 2027, paper_status='submitted')
            accepted[forum] = (note['id'], current)
    if not accepted or seen != set(active):
        raise ValueError('Incomplete ICLR decisions or no public acceptances')
    return accepted


def build_accepted(runs, accepted, *, client=None, workers=1, fetched_at=None):
    """Use public decision-time text with existing scores for the two reader directions."""
    saved = load_completed_report(runs / 'ICLR_2027_submitted', DAY)
    meta = saved['all_papers']['metadata']
    if (meta.get('venueid') != VENUE or meta.get('paper_status') != 'submitted'
            or meta.get('track') != 'main' or meta['threshold_used'] != 4):
        raise ValueError('Expected scored ICLR 2027 main-track submissions')
    papers = {p['openreview_id']: p for p in saved['all_papers']['all_papers_evaluated']}
    if not accepted or not accepted.keys() <= papers.keys():
        raise ValueError('Not every acceptance has a scored submission')

    rows, hits, pending = [], {}, []
    translations = {p['openreview_id']: p for p in saved['hits_zh']['hits_zh']}
    # Preserve the previous tie order for submissions scored on four directions.
    for key in sorted(accepted, key=lambda k: (-evaluation_score(papers[k]['eval']), k)):
        decision_id, current = accepted[key]
        if current['openreview_id'] != key:
            raise ValueError(f'OpenReview forum mismatch for {key}')
        evaluation = papers[key]['eval']
        scores = {c: evaluation['scores'][c] for c in CATEGORIES}
        row = dict(current, status='ICLR 2027 Accepted', decision_id=decision_id,
                   eval=normalize_evaluation(dict(scores=scores, reason=evaluation['reason'])))
        rows.append(row)
        if evaluation_score(row['eval']) < meta['threshold_used']:
            continue
        old = translations[key]
        if (old['title'], old['abstract']) == (row['title'], row['abstract']):
            hits[key] = dict(row, zh_title=old['zh_title'], zh_abstract=old['zh_abstract'],
                             eval=dict(row['eval'], zh_reason=old['eval']['zh_reason']))
        else:
            pending.append(row)

    if pending:
        if client is None:
            client = CodexClient(effort='low')
            client.check_login()
        cache = runs / 'ICLR_2027' / '.codex_cache'
        for paper in process_batches(pending, client, cache, batch_size=4, translation=True, workers=workers):
            key = paper['openreview_id']
            old = translations[key]
            for field in ('title', 'abstract'):
                if old[field] == paper[field]:
                    paper['zh_' + field] = old['zh_' + field]
            paper['eval']['zh_reason'] = old['eval']['zh_reason']
            hits[key] = paper

    translated = [hits[p['openreview_id']] for p in rows if p['openreview_id'] in hits]
    source = {k: meta[k] for k in ('source', 'conference', 'conference_year', 'venueid', 'track',
                                    'api_url', 'date_basis', 'filter_prompt_sha256')}
    source.update(paper_status='accepted', coverage='public_unconditional_accepts',
                  discovery_method='openreview_decisions', submission_fetched_at=meta['fetched_at'],
                  fetched_at=fetched_at or datetime.now(timezone.utc).isoformat())
    save_reports(rows, translated, DAY, 4, runs / 'ICLR_2027', source_metadata=source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    client = OpenReviewClient(credentials=load_credentials(), timeout=90)
    build_accepted(BASE_DIR / 'runs/gpt-6-luna_runs', public_acceptances(client), workers=args.workers)
