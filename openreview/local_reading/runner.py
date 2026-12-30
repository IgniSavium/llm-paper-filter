"""Download and verify OpenReview PDFs and generate resumable private reading notes."""
import argparse
from contextlib import ExitStack, closing
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from paper_processing.storage import file_digest, write_json
from openreview.fetching import BASE_DIR
from .archive import archive_entries, archived_files
from .pdfs import DownloadDeferred, PDFClient, prepare_pdf
from .selection import TOP_RATED, reading_list, reading_root

MODEL = 'gpt-6.3-astra'
EFFORT = {'authors': 'medium', 'explanation': 'high'}
PROMPTS = Path(__file__).with_name('prompts')


def selected_papers(runs, corpus):
    return {key: paper_url(paper) for key, paper in reading_list(runs, corpus).items()}


def paper_url(paper):
    return paper.get('official_url') or paper['url']


def make_prompt(template, pdf, url):
    return (template.replace('{paper_openreview_url}', str(pdf))
            .replace('{paper_pdf_path}', str(pdf)).replace('{conference_url}', url))


def command(executable, task, fast, pdf, output):
    cmd = [executable, 'exec', '--ignore-user-config', '--ephemeral',
           '--skip-git-repo-check', '--sandbox', 'read-only', '-C', str(pdf.parent),
           '-m', MODEL, '-c', f'model_reasoning_effort="{EFFORT[task]}"',
           '-c', 'web_search="live"' if task == 'authors' else 'web_search="disabled"',
           '--disable', 'multi_agent']
    cmd += ['-c', 'service_tier="priority"'] if fast else ['--disable', 'fast_mode']
    return [*cmd, '--json', '-o', str(output), '-']


def check_run(events, output, task):
    last = None
    completed = read_pdf = searched = False
    for line in events:
        event = json.loads(line)
        if event['type'] == 'turn.completed':
            completed = True
        if event['type'] != 'item.completed':
            continue
        item = event['item']
        if item['type'] == 'agent_message':
            last = item['text']
        elif item['type'] == 'web_search':
            searched = True
        elif item['type'] == 'command_execution' and item.get('exit_code') == 0:
            if re.search(r'pdf|fitz|mutool', item['command'], re.I):
                read_pdf = True
    if not completed or not read_pdf or (task == 'authors' and not searched):
        raise ValueError('Missing completion, PDF read or author search event')
    if not last or not last.strip() or output.read_bytes() != last.encode():
        raise ValueError('Final message and Markdown file do not match')


def generate(key, url, pdf, folder, template, task, fast, executable):
    prompt = make_prompt(template, pdf, url).encode()
    identity = dict(pdf=file_digest(pdf), prompt=hashlib.sha256(prompt).hexdigest(),
                    model=MODEL, effort=EFFORT[task], fast=fast)
    answer = folder / f'{key}.md'
    marker = folder / f'{key}.json'
    if marker.exists() and answer.exists():
        if json.loads(marker.read_text()) == dict(identity, answer=file_digest(answer)):
            return 'cached'
    if not executable:
        raise RuntimeError('Codex CLI not found')
    with pdf.open('rb') as source:
        if not source.read(8).startswith(b'%PDF-'):
            raise ValueError('Invalid PDF header')
        source.seek(max(0, pdf.stat().st_size - 4096))
        if b'%%EOF' not in source.read():
            raise ValueError('Incomplete PDF')
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        result = Path(tmp) / 'answer.md'
        events = Path(tmp) / 'events.jsonl'
        with events.open('wb') as stream:
            subprocess.run(command(executable, task, fast, pdf, result), input=prompt,
                           stdout=stream, timeout=1800, check=True)
        with events.open(encoding='utf-8') as stream:
            check_run(stream, result, task)
        if identity['pdf'] != file_digest(pdf):
            raise ValueError('PDF changed during generation')
        result.replace(answer)
        write_json(marker, dict(identity, answer=file_digest(answer)))
    return 'saved'


def run_note(root, key, paper, pdf, task, fast, executable, template):
    # Older batches kept both service tiers side by side, one marker per paper.
    base = root / task
    marker = base / f'{key}.json'
    flat = (pdf.is_relative_to((root / 'papers').resolve())
            and ((root.parent / 'pdf-queue.json').is_file() or marker.exists()))
    if flat and marker.exists():
        fast = json.loads(marker.read_text())['fast']
    folder = base if flat else base / ('fast' if fast else 'standard')
    folder.mkdir(parents=True, exist_ok=True)
    result = generate(key, paper_url(paper), pdf, folder, template, task, fast, executable)
    if flat and pdf.parent.name == key:
        # The workshop index also links to the notes beside each PDF.
        source, link = folder / f'{key}.md', pdf.parent / f'{task}.md'
        if link.exists() and not link.samefile(source) and result == 'cached':
            if file_digest(link) != file_digest(source):
                raise ValueError(f'Conflicting note beside PDF: {link}')
        if not link.exists() or not link.samefile(source):
            with tempfile.TemporaryDirectory(dir=link.parent) as tmp:
                staged = Path(tmp) / link.name
                staged.hardlink_to(source)
                staged.replace(link)
    return result


def run_batch(runs, corpus, papers, task, *, pdf_dir=None, workers=4,
              fast=False, codex='codex', watch=False):
    """Validate one PDF at a time and feed both note types to a bounded worker pool."""
    root = reading_root(runs, corpus)
    pdf_dir = (pdf_dir or root / 'papers').resolve()
    default_store = pdf_dir == (root / 'papers').resolve()
    archive = archive_entries(root, corpus, papers) if default_store else {}
    with closing(PDFClient(runs / 'local_reading')) as client:
        return process_batch(root, papers, task, client, pdf_dir=pdf_dir, workers=workers,
                             fast=fast, codex=codex, watch=watch, archive=archive,
                             rated=default_store and corpus == TOP_RATED)


def process_batch(root, papers, task, client, *, pdf_dir, workers=4, fast=False, codex='codex',
                  watch=False, archive=None, rated=False, retries=0):
    """Run the shared PDF and note workers with a source-specific download client."""
    archive = archive or {}
    attempts = {}
    fetch = task in ('all', 'download')
    tasks = {'all': tuple(EFFORT), 'download': ()}.get(task, (task,))
    templates = {t: (PROMPTS / f'{t}.md').read_text(encoding='utf-8') for t in tasks}
    executable = shutil.which(codex) if tasks else None
    root.mkdir(parents=True, exist_ok=True)
    pending = {(key, 'pdf'): 0 for key in papers}
    ready, active = {}, {}
    failed = False
    with ExitStack() as stack:
        for name in tasks + (('download',) if fetch else ()):
            lock = stack.enter_context((root / f'.{name}.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        downloader = stack.enter_context(ThreadPoolExecutor(1))
        pool = stack.enter_context(ThreadPoolExecutor(workers))
        while pending or active:
            if watch and (root / 'PAUSE').exists():
                time.sleep(5)
                continue
            downloading = any(t == 'pdf' for _, t in active.values())
            for job, after in list(pending.items()):
                key, step = job
                if after > time.time():
                    continue
                if step == 'pdf':
                    if downloading:
                        continue
                    entry = archive.get(key, {})
                    if entry.get('byline_excerpt') and not entry.get('pdf'):
                        files = archived_files(root, key, entry)
                        if not files['byline_excerpt'].is_file():
                            raise FileNotFoundError(f'Missing archived byline: {key}')
                        print(key, 'archived byline only, skipping full-text processing', flush=True)
                        del pending[job]
                        continue
                    future = downloader.submit(prepare_pdf, client, pdf_dir, key, papers[key],
                                               fetch=fetch, known_digest=entry.get('pdf_sha256'))
                    downloading = True
                else:
                    if len(active) - int(downloading) >= workers:
                        continue
                    future = pool.submit(run_note, root, key, papers[key], ready[key], step,
                                         fast, executable, templates[step])
                active[future] = job
                del pending[job]
            if not active:
                if pending:
                    time.sleep(max(0, min(15, min(pending.values()) - time.time())))
                continue
            finished, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
            for future in finished:
                job = active.pop(future)
                key, step = job
                try:
                    result = future.result()
                    if step == 'pdf':
                        ready[key] = result
                        archived = {}
                        rated_archive = rated and (result.parent / 'generation.json').is_file()
                        if task == 'all' and (key in archive or rated_archive):
                            archived = archived_files(root, key, archive.get(key))
                        for name in tasks:
                            if name in archived:
                                continue
                            if task == 'all' and name == 'authors' and not papers[key].get('authors'):
                                continue
                            pending[key, name] = 0
                    print(key, step, result, flush=True)
                except (ValueError, OSError, subprocess.SubprocessError, DownloadDeferred) as exc:
                    print(key, step, str(exc), flush=True)
                    if not watch and attempts.get(job, 0) >= retries:
                        failed = True
                        continue
                    attempts[job] = attempts.get(job, 0) + 1
                    if isinstance(exc, DownloadDeferred):
                        after = exc.until
                    elif not watch:
                        after = time.time() + 30
                    else:
                        after = time.time() + (15 if isinstance(exc, FileNotFoundError) else 300)
                    pending[key, step] = after
    return int(failed)


def run(args):
    runs = BASE_DIR / 'runs'
    papers = reading_list(runs, args.corpus)
    print(f'{args.corpus}: {len(papers)} papers', flush=True)
    if args.list:
        for key, paper in papers.items():
            print(key, paper_url(paper))
        return 0
    return run_batch(runs, args.corpus, papers, args.task, pdf_dir=args.pdf_dir,
                     workers=args.workers, fast=args.fast, codex=args.codex, watch=args.watch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus')
    parser.add_argument('task', choices=('download', 'all', *EFFORT))
    parser.add_argument('--pdf-dir', type=Path)
    parser.add_argument('--list', action='store_true', help='Only list the default selection')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--codex', default='codex')
    parser.add_argument('--fast', action='store_true', help='Request priority service')
    parser.add_argument('--watch', action='store_true', help='Wait for missing PDFs and retry failures')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Use positive --workers')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
