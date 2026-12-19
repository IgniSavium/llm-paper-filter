"""Join public ICLR 2027 decisions to the scored submission snapshot by forum ID."""
from datetime import datetime, timezone

from daily_arxiv.reporting.artifacts import load_completed_report
from daily_arxiv.filtering.pipeline import save_reports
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


def build_accepted(runs, accepted):
    """Keep original bilingual text paired with its scores, recording revisions separately."""
    saved = load_completed_report(runs / 'ICLR_2027_submitted', DAY)
    meta = saved['all_papers']['metadata']
    if (meta.get('venueid') != VENUE or meta.get('paper_status') != 'submitted'
            or meta.get('track') != 'main' or meta['threshold_used'] != 4):
        raise ValueError('Expected scored ICLR 2027 main-track submissions')
    papers = {p['openreview_id']: p for p in saved['all_papers']['all_papers_evaluated']}
    if not accepted or not accepted.keys() <= papers.keys():
        raise ValueError('Not every acceptance has a scored submission')

    def promote(paper):
        decision_id, current = accepted[paper['openreview_id']]
        row = dict(paper, status='ICLR 2027 Accepted', decision_id=decision_id,
                   authors=current['authors'])
        if any(current[k] != paper[k] for k in ('title', 'abstract')):
            row['revision'] = {k: current[k] for k in ('title', 'abstract')}
        return row

    rows = [promote(papers[key]) for key in sorted(accepted)]
    translations = {p['openreview_id']: p for p in saved['hits_zh']['hits_zh']}
    hits = [promote(translations[p['openreview_id']]) for p in rows if p['openreview_id'] in translations]
    source = {k: meta[k] for k in ('source', 'conference', 'conference_year', 'venueid', 'track',
                                    'api_url', 'date_basis', 'filter_categories', 'filter_prompt_sha256',
                                    'translation_contract_sha256')}
    source.update(paper_status='accepted', coverage='public_unconditional_accepts',
                  discovery_method='openreview_decisions', submission_fetched_at=meta['fetched_at'],
                  fetched_at=datetime.now(timezone.utc).isoformat())
    save_reports(rows, hits, DAY, 4, runs / 'ICLR_2027', source_metadata=source)


if __name__ == '__main__':
    client = OpenReviewClient(credentials=load_credentials(), timeout=90)
    build_accepted(BASE_DIR / 'runs/gpt-6-luna_runs', public_acceptances(client))
