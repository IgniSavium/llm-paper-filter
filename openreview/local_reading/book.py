"""Build an offline conference ZIP from validated local notes and PDFs."""
import argparse
import csv
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from daily_arxiv.reporting.artifacts import file_digest
from openreview.fetching import BASE_DIR
from .selection import TOP_RATED, reading_list

READER = Path(__file__).with_name('reader')
VSIX = 'Paper-Library.vsix'


def reading_copy(text):
    """Use Markdown Math delimiters only in the reading copy."""
    text = re.sub(r'(?<!\\)\\\((.+?)\\\)', lambda m: '$' + m[1].strip() + '$', text)
    text = re.sub(r'(?<!\\)\\\[(.*?)\\\]', lambda m: '$$' + m[1] + '$$', text, flags=re.S)
    return re.sub(r'\$([A-Za-z_<>＝=]+(?:、[A-Za-z_<>＝=]+)+)\$',
                  lambda m: '$' + m[1].replace('、', '$、$') + '$', text)


def markdown_title(text):
    return re.sub(r'([\\*\[\]_`|$])', r'\\\1', html.escape(' '.join(text.split())))


def check(path, digest):
    if not digest or file_digest(path) != digest:
        raise ValueError(f'Checksum mismatch: {path}')


def generated_files(root, pdf_dir, key, tier, authors_tier):
    """Read the resumable runner's outputs. Do not mix answers for different PDFs."""
    pdf = pdf_dir / key / f'{key}.pdf'
    if not pdf.is_file():
        pdf = pdf_dir / f'{key}.pdf'
    files = {'pdf': pdf}
    for kind, selected in [('explanation', tier), ('authors', authors_tier)]:
        if not selected:
            continue
        folder = root / kind / selected
        meta = json.loads((folder / f'{key}.json').read_text(encoding='utf-8'))
        note = folder / f'{key}.md'
        check(pdf, meta['pdf'])
        check(note, meta['answer'])
        files[kind] = note
    return files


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


def copy_files(book, key, files):
    folder = book / 'papers' / key
    original = book / 'original' / key
    folder.mkdir(parents=True)
    original.mkdir(parents=True)
    links = {}
    for kind, source in files.items():
        if kind in ('pdf', 'byline_excerpt'):
            dest = folder / source.name
            shutil.copyfile(source, dest)
        else:
            dest = folder / f'{kind}.md'
            raw = original / dest.name
            shutil.copyfile(source, raw)
            dest.write_text(reading_copy(raw.read_text(encoding='utf-8')), encoding='utf-8')
        links[kind] = dest.relative_to(book).as_posix()
    return links


def metadata(paper, files, title):
    row = dict(id=paper['openreview_id'], title=paper['title'], zh=title,
               by=', '.join(paper.get('authors') or []), full='pdf' in files, bio='authors' in files)
    if 'reviews' in paper:
        scores = paper['scores']
        row.update(number=paper['number'], scores=scores, mean=sum(map(int, scores)) / len(scores),
                   confidence='/'.join(str(c) for _, c, _ in paper['reviews']),
                   translation=title, zh=f'【{scores}】{title}')
    else:
        scores = paper['eval']['scores']
        row.update(m=scores['MechInterp'], c=scores['CompGen'])
    return row


def write_index(book, rows, records, rated):
    name = 'ICLR 2027' if rated else book.name.replace('_', ' ')
    payload = {'name': name, 'rows': rows}
    if rated:
        payload['collection'] = 'top-rated'
    template = (READER / 'ext/template.html').read_text(encoding='utf-8')
    encoded = json.dumps(payload, ensure_ascii=False).replace('<', r'\u003c')
    (book / 'index.html').write_text(template.replace('@@DATA@@', encoded), encoding='utf-8')

    heading = name + (' · 高分论文' if rated else '')
    lines = [f'# {heading}', '', f'共 {len(rows)} 篇。[使用说明](START.md)', '',
             '| 评分 | 论文 | 阅读 |', '| --- | --- | --- |']
    for row, record in zip(rows, records):
        score = row['scores'] if rated else f"MechInterp {row['m']} · CompGen {row['c']}"
        title = markdown_title(row['title'])
        if record['zh_title']:
            title += '<br>' + markdown_title(record['zh_title'])
        links = [f'[{label}]({record[field]})' for field, label in
                 [('pdf', 'PDF'), ('byline_excerpt', '署名摘录'), ('explanation', '讲解'),
                  ('authors', '作者简介'), ('decision', '录用决定')] if record[field]]
        lines.append(f"| {score} | {title}<br><code>{row['id']}</code> | {' · '.join(links)} |")
    (book / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with (book / 'catalog.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        for record in records:
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(
                ('=', '+', '-', '@')) else v for k, v in record.items()})


def build(runs, args, book):
    corpus = args.corpus
    rated = corpus == TOP_RATED
    root = runs / 'local_reading' / corpus
    papers = reading_list(runs, corpus)
    if not papers or len({k.casefold() for k in papers}) != len(papers):
        raise ValueError('Expected a nonempty list of IDs unique on case-insensitive filesystems')
    catalog = {}
    if args.archive and not rated:
        with (root.parent / 'catalog.csv').open(encoding='utf-8-sig') as stream:
            catalog = {r['id']: r for r in csv.DictReader(stream) if r['conference'] == corpus}
        if catalog.keys() != papers.keys():
            raise ValueError('Archive and selected paper IDs differ')
    titles = {}
    if args.titles:
        titles = dict(line.split(maxsplit=1) for line in args.titles.read_text(encoding='utf-8').splitlines()
                      if line.strip())

    book.mkdir()
    (book / '.vscode').mkdir()
    (book / 'assets').mkdir()
    shutil.copyfile(READER / 'workspace-settings.json', book / '.vscode/settings.json')
    shutil.copyfile(READER / 'notes.css', book / 'assets/notes.css')
    shutil.copyfile(READER / 'START.md', book / 'START.md')
    shutil.copyfile(runs / 'offline-readers' / VSIX, book / VSIX)
    rows, records = [], []
    for key, paper in papers.items():
        entry = catalog.get(key)
        if args.archive:
            files = archived_files(root, key, entry)
        else:
            files = generated_files(root, args.pdf_dir or root / 'papers', key,
                                    args.tier, args.authors_tier)
        links = copy_files(book, key, files)
        zh = titles.get(str(paper.get('number')), paper.get('zh_title', ''))
        row = metadata(paper, files, zh)
        rows.append(row)
        if entry:
            row['by'] = entry['byline']
        decision = paper.get('decision', paper.get('decision_id'))
        records.append(dict(id=key, title=paper['title'], zh_title=zh, byline=row['by'],
                            number=row.get('number', ''), scores=row.get('scores', ''),
                            confidence=row.get('confidence', ''), mean=row.get('mean', ''),
                            MechInterp=row.get('m', ''), CompGen=row.get('c', ''), forum=paper['url'],
                            decision=f"https://openreview.net/forum?id={key}&noteId={decision}" if decision else '',
                            pdf_source=entry['pdf_source'] if entry else paper.get('pdf_url', ''),
                            version=entry['version'] if entry else '',
                            **{k: links.get(k, '') for k in ('pdf', 'explanation', 'authors', 'byline_excerpt')}))
    write_index(book, rows, records, rated)
    subprocess.run(['node', str(READER / 'render.js'), str(book)], check=True)
    for record in records:
        for kind in ('explanation', 'authors'):
            if record[kind] and not (book / record[kind]).with_suffix('.html').is_file():
                raise ValueError(f'Missing rendered note: {record[kind]}')


def export(runs, args, destination):
    """Stage a fresh volume so partial builds and stale private files cannot enter a ZIP."""
    if not re.fullmatch(r'(?:ICLR|ICML|NeurIPS)_\d{4}', args.corpus) and args.corpus != TOP_RATED:
        raise ValueError('Invalid reading corpus')
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f'{args.corpus}-Offline.zip'
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        book = Path(tmp) / args.corpus
        build(runs, args, book)
        archive = Path(tmp) / target.name
        with ZipFile(archive, 'w', ZIP_DEFLATED, compresslevel=1) as z:
            for path in sorted(book.rglob('*')):
                if path.is_file():
                    z.write(path, path.relative_to(tmp))
        with ZipFile(archive) as z:
            bad = z.testzip()
            if bad is not None:
                raise ValueError(f'Invalid archived file: {bad}')
        archive.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus')
    parser.add_argument('--pdf-dir', type=Path)
    parser.add_argument('--tier', choices=['standard', 'fast'], default='standard')
    parser.add_argument('--authors-tier', choices=['standard', 'fast'])
    parser.add_argument('--archive', action='store_true', help='Use existing per-forum archives')
    parser.add_argument('--titles', type=Path, help='Optional rated title file, one NUMBER TITLE per line')
    args = parser.parse_args()
    if args.archive and (args.pdf_dir or args.authors_tier or args.tier != 'standard'):
        parser.error('Archive mode uses the PDFs and notes in the archive')
    if args.titles and args.corpus != TOP_RATED:
        parser.error('--titles applies to the rating collection only')
    runs = BASE_DIR / 'runs'
    print(export(runs, args, runs / 'offline-readers/dist'))


if __name__ == '__main__':
    main()
