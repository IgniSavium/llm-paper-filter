"""Verify previously curated reading archives for both resumption and offline export."""
import csv
import json

from daily_arxiv.reporting.artifacts import file_digest


def check(path, digest):
    if not digest or file_digest(path) != digest:
        raise ValueError(f'Checksum mismatch: {path}')


def archive_entries(root, corpus, papers):
    """Bind old, manually verified versions to their exact forum and catalog title."""
    catalog = root.parent / 'catalog.csv'
    if not catalog.is_file():
        return {}
    with catalog.open(encoding='utf-8-sig') as stream:
        return {r['id']: r for r in csv.DictReader(stream)
                if r.get('conference') == corpus and r['id'] in papers
                and r['title'] == papers[r['id']]['title']
                and r['forum'] == papers[r['id']]['url']}


def archived_files(root, key, entry):
    """Support existing per-forum paper folders, including signed byline excerpts."""
    folder = root / 'papers' / key
    pdf, note = folder / f'{key}.pdf', folder / 'explanation.md'
    if entry is None:
        meta = json.loads((folder / 'generation.json').read_text(encoding='utf-8'))
        if meta['id'] != key:
            raise ValueError(f'Mismatched archive entry for {key}')
        check(pdf, meta['pdf_sha256'])
        check(note, meta['output_sha256'])
        return {'pdf': pdf, 'explanation': note}
    files = {}
    if entry['pdf']:
        check(pdf, entry['pdf_sha256'])
        check(note, entry['explanation_sha256'])
        files.update(pdf=pdf, explanation=note)
    elif entry['byline_excerpt'] and entry['authors']:
        files['byline_excerpt'] = folder / 'byline-excerpt.pdf'
    else:
        raise ValueError(f'Incomplete archive entry for {key}')
    if entry['authors']:
        files['authors'] = folder / 'authors.md'
        check(files['authors'], entry['authors_sha256'])
    return files
