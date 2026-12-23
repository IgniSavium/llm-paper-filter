"""Select high-rated ICLR 2027 papers from public reviews and an accepted report."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata

from daily_arxiv.filtering.pipeline import write_json
from openreview.fetching import API_URLS, BASE_DIR, OpenReviewClient, load_credentials
from .selection import GROUPS, TOP_RATED, VENUE, accepted_report, by_id, rated_selection, reading_list


def select(accepted, notes, *, include_two=False):
    """Compare complete score multisets. Never drop a review to qualify a paper."""
    groups = defaultdict(list)
    numbers = {}
    seen = set()
    for note in notes:
        key = note['forum']
        if key not in accepted or 'everyone' not in note['readers']:
            continue
        invitations = [re.fullmatch(VENUE + r'/Submission(\d+)/-/Official_Review', inv)
                       for inv in note['invitations']]
        matches = [int(match[1]) for match in invitations if match]
        if (len(matches) != 1 or note['domain'] != VENUE or note['replyto'] != key
                or note.get('ddate') or note['id'] in seen
                or numbers.setdefault(key, matches[0]) != matches[0]):
            raise ValueError(f'Invalid or duplicate official review for {key}')
        seen.add(note['id'])
        fields = [note['content'][field] for field in ('rating', 'confidence')]
        if any('everyone' not in f.get('readers', ['everyone']) or type(f.get('value')) is not int
               for f in fields) or fields[0]['value'] not in range(1, 5):
            raise ValueError(f'Incomplete public rating or confidence for {key}')
        groups[key].append([fields[0]['value'], fields[1]['value'], note['id']])
    if groups.keys() != accepted.keys():
        raise ValueError('Missing official reviews for accepted papers')
    rows = []
    for key, reviews in groups.items():
        reviews.sort(reverse=True)
        scores = ''.join(str(r[0]) for r in reviews)
        if scores not in GROUPS or (scores == '44' and not include_two):
            continue
        p = accepted[key]
        rows.append(dict(id=key, number=numbers[key], title=p['title'], abstract=p['abstract'],
                         url=p['url'], decision=p['decision_id'], reviews=reviews,
                         scores=scores, optional=scores == '44'))
    rated_selection(rows)
    return sorted(rows, key=lambda r: (GROUPS.index(r['scores']), r['number']))


def refresh(client, runs, include_two):
    report = accepted_report(runs, 'ICLR_2027')['all_papers']
    if report['metadata'].get('discovery_method') != 'openreview_decisions':
        raise ValueError('Expected the accepted report built by openreview.iclr_decisions')
    accepted = by_id(report['all_papers_evaluated'])
    notes = client.query_notes(API_URLS[0], {
        'parentInvitations': VENUE + '/-/Official_Review',
        'select': 'id,forum,invitations,readers,domain,replyto,ddate,content.rating,content.confidence',
    })
    rows = select(accepted, notes, include_two=include_two)
    write_json(runs / 'local_reading' / TOP_RATED / 'selection.json', rows)


def check_pdf(path, paper):
    def compact(text):
        return re.sub('[^a-z0-9]', '', unicodedata.normalize('NFKD', text).lower())

    with path.open('rb') as f:
        if f.read(5) != b'%PDF-':
            raise ValueError('Invalid PDF header')
        f.seek(max(0, path.stat().st_size - 4096))
        if b'%%EOF' not in f.read():
            raise ValueError('Truncated PDF')
    front = subprocess.check_output(['pdftotext', '-f', '1', '-l', '2', '-raw', str(path), '-'],
                                    timeout=45)
    text = compact(front.decode(errors='replace'))
    title, abstract = compact(paper['title']), compact(paper['abstract'])
    chunks = [abstract[i:i+12] for i in range(0, len(abstract)-11, 12)]
    if not (title and title in text) and not (
            chunks and sum(c in text for c in chunks) / len(chunks) > 0.35):
        raise ValueError(f"PDF does not match {paper['id']}")


def download(client, folder, paper):
    key = paper['id']
    dest = folder / key / f'{key}.pdf'
    if dest.exists():
        check_pdf(dest, paper)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    api = API_URLS[0]
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        partial = Path(temp) / 'download.part'
        with client.session.get(api + '/pdf', params={'id': key}, headers=client.auth_headers(api),
                                stream=True, timeout=(15, 90), allow_redirects=False) as response:
            if response.status_code != 200:
                retry = response.headers.get('Retry-After')
                hint = f' Retry-After: {retry}' if retry else ''
                raise RuntimeError(f'OpenReview PDF {key}: HTTP {response.status_code}.{hint}')
            with partial.open('wb') as f:
                for chunk in response.iter_content(262144):
                    f.write(chunk)
        check_pdf(partial, paper)
        partial.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-two', action='store_true', help='Also select 44 on creation or refresh')
    parser.add_argument('--refresh', action='store_true', help='Replace the saved selection after validation')
    parser.add_argument('--download', action='store_true', help='Fetch and verify missing PDFs')
    args = parser.parse_args()
    runs = BASE_DIR / 'runs'
    folder = runs / 'local_reading' / TOP_RATED
    create = args.refresh or not (folder / 'selection.json').exists()
    if args.include_two and not create:
        parser.error('Use --refresh with --include-two to change a saved selection')
    if create or args.download:
        client = OpenReviewClient(credentials=load_credentials())
    if create:
        refresh(client, runs, args.include_two)
    papers = reading_list(runs, TOP_RATED)
    print(TOP_RATED, dict(Counter(p['scores'] for p in papers.values())))
    if args.download:
        for paper in papers.values():
            download(client, folder / 'papers', paper)
            print(paper['id'], 'verified', flush=True)


if __name__ == '__main__':
    main()
