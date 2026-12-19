"""Generate private, resumable Markdown notes from local conference PDFs."""
import argparse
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

from daily_arxiv.filtering.pipeline import write_json
from daily_arxiv.filtering.prompts import CATEGORIES
from daily_arxiv.reporting.artifacts import file_digest, load_completed_report
from openreview.fetching import BASE_DIR

MODEL = 'gpt-6.3-astra'
EFFORT = {'authors': 'medium', 'explanation': 'high'}
PROMPTS = BASE_DIR / 'prompts'


def selected_papers(runs, corpus):
    match = re.fullmatch(r'(ICLR|NeurIPS|ICML)_(\d{4})', corpus)
    if not match:
        raise ValueError('Expected a conference and year, e.g. NeurIPS_2026')
    day = f'{match[2]}-01-01'
    report = load_completed_report(runs / 'gpt-6-luna_runs' / corpus, day)['hits_zh']
    meta = report['metadata']
    if (meta['paper_status'] != 'accepted' or meta['conference'] != match[1]
            or meta['conference_year'] != int(match[2])):
        raise ValueError('Expected a matching accepted conference report')
    selected = {}
    for paper in report['hits_zh']:
        if not any(paper['eval']['scores'][c] == 5 for c in CATEGORIES):
            continue
        key = paper['openreview_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', key) or key in selected:
            raise ValueError('Invalid or duplicate forum ID')
        selected[key] = paper.get('official_url') or paper['url']
    return selected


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


def run(args):
    runs = BASE_DIR / 'runs'
    papers = selected_papers(runs, args.corpus)
    print(f'{args.corpus}: {len(papers)} papers', flush=True)
    if args.list:
        for key, url in papers.items():
            print(key, url)
        return 0
    executable = shutil.which(args.codex)
    if not executable:
        raise RuntimeError('Codex CLI not found')
    folder = runs / 'local_reading' / args.corpus / args.task / ('fast' if args.fast else 'standard')
    folder.mkdir(parents=True, exist_ok=True)
    template = (PROMPTS / f'{args.task}.md').read_text(encoding='utf-8')
    root = args.pdf_dir.resolve()
    with (folder / '.lock').open('a') as lock, ThreadPoolExecutor(args.workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending, active, retry = dict(papers), {}, {}
        while pending or active:
            for key, url in list(pending.items()):
                if len(active) >= args.workers:
                    break
                if retry.get(key, 0) > time.monotonic():
                    continue
                pdf = root / key / f'{key}.pdf'
                if not pdf.is_file():
                    pdf = root / f'{key}.pdf'
                if pdf.is_file():
                    job = pool.submit(generate, key, url, pdf, folder, template, args.task,
                                      args.fast, executable)
                    active[job] = key
                    del pending[key]
            if not active:
                print(f'Waiting for {len(pending)} PDFs', flush=True)
                if not args.watch:
                    return 1
                time.sleep(15)
                continue
            timeout = 15 if args.watch and pending and len(active) < args.workers else None
            finished, _ = wait(active, timeout=timeout, return_when=FIRST_COMPLETED)
            for job in finished:
                key = active.pop(job)
                try:
                    print(key, job.result(), flush=True)
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    print(key, str(exc), flush=True)
                    if not args.watch:
                        return 1
                    pending[key] = papers[key]
                    retry[key] = time.monotonic() + 300
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus')
    parser.add_argument('task', choices=EFFORT)
    parser.add_argument('--pdf-dir', type=Path)
    parser.add_argument('--list', action='store_true', help='Only list the default selection')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--codex', default='codex')
    parser.add_argument('--fast', action='store_true', help='Request priority service')
    parser.add_argument('--watch', action='store_true', help='Wait for missing PDFs and retry failures')
    args = parser.parse_args()
    if args.workers < 1 or (not args.list and not args.pdf_dir):
        parser.error('Use positive --workers and specify --pdf-dir unless listing')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
