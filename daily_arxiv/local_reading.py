"""Queue selected daily arXiv versions for private, full-text reading in VS Code."""
import argparse
from datetime import date
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time

import requests

from daily_arxiv.paths import PROJECT_DIR, RUNS_DIR
from daily_arxiv.reporting.artifacts import load_completed_report
from openreview.local_reading.pdfs import DownloadDeferred, retry_at
from openreview.local_reading.runner import process_batch
from paper_processing.storage import write_json

ROOT = RUNS_DIR / 'local_reading'
VERSION = re.compile(r'[0-9]{4}\.[0-9]{4,5}v[1-9][0-9]*')


def pdf_url(key):
    return f'https://arxiv.org/pdf/{key}'


def select_papers(day, ids):
    """Resolve the exact revisions shown on this day, never the latest by default."""
    if date.fromisoformat(day).isoformat() != day:
        raise ValueError('Expected YYYY-MM-DD')
    if not ids or not all(VERSION.fullmatch(key) for key in ids):
        raise ValueError('Expected versioned arXiv IDs, e.g. 2201.12091v9')
    report = load_completed_report(RUNS_DIR / 'gpt-6-luna_runs', day)
    by_url = {p['url']: p for p in report['hits_zh']['hits_zh']}
    papers = {}
    for key in ids:
        url = f'https://arxiv.org/abs/{key}'
        if url not in by_url:
            raise ValueError(f'{key} 不在 {day} 的本地日报中，请核对日期和版本。')
        papers[key] = dict(by_url[url], id=key, pdf_url=pdf_url(key))
    return papers


class ArxivClient:
    """The queue uses one serial downloader, including across consecutive batches."""
    def __init__(self):
        self.next_request = self.cooldown = 0

    def fetch(self, key, path):
        if self.cooldown > time.time():
            raise DownloadDeferred(self.cooldown, 'arXiv rate limit')
        time.sleep(max(0, self.next_request - time.monotonic()))
        url = pdf_url(key)
        self.next_request = time.monotonic() + 3
        with requests.get(url, stream=True, timeout=(15, 90)) as response:
            until = retry_at(response.headers, response.status_code, time.time())
            if until:
                self.cooldown = until
                if not response.ok:
                    raise DownloadDeferred(until, f'arXiv HTTP {response.status_code}')
            response.raise_for_status()
            if response.url not in (url, url + '.pdf'):
                raise ValueError(f'Unexpected PDF redirect for {key}: {response.url}')
            with path.open('wb') as stream:
                for chunk in response.iter_content(128 * 1024):
                    stream.write(chunk)


def update_index(day, papers):
    """Keep earlier picks, with the latest selection first in its reading order."""
    catalog = ROOT / 'selections.json'
    days = json.loads(catalog.read_text(encoding='utf-8')) if catalog.exists() else {}
    picks = {key: p.get('zh_title') or p['title'] for key, p in papers.items()}
    days[day] = picks | days.get(day, {})
    write_json(catalog, days, durable=True)
    lines = ['# Daily arXiv 精读', '', '[查看生成日志](reading.log)', '']
    for stamp in sorted(days, reverse=True):
        lines.extend([f'## {stamp}', ''])
        for key, title in days[stamp].items():
            label = re.sub(r'([\\`*_<>\[\]])', r'\\\1', ' '.join(title.split()))
            links = [f'[arXiv {key}](https://arxiv.org/abs/{key})']
            for name, path in [('PDF', f'papers/{key}/{key}.pdf'),
                               ('内容讲解', f'explanation/standard/{key}.md'),
                               ('作者介绍', f'authors/standard/{key}.md')]:
                if (ROOT / path).is_file():
                    links.append(f'[{name}]({path})')
            lines.extend([f'1. **{label}**  ', '   ' + ' · '.join(links), ''])
    temporary = ROOT / 'index.md.tmp'
    temporary.write_text('\n'.join(lines), encoding='utf-8')
    temporary.replace(ROOT / 'index.md')


def drain_queue():
    """A new submission also picks up any jobs interrupted by a restart."""
    client = ArxivClient()
    failed = False
    with (ROOT / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for path in sorted((ROOT / 'queue').glob('*.json')):
            job = json.loads(path.read_text(encoding='utf-8'))
            day, ids = job['date'], job['ids']
            print(f'{day} 开始处理', *ids, flush=True)
            try:
                papers = select_papers(day, ids)
                update_index(day, papers)
                result = process_batch(ROOT, papers, 'all', client, pdf_dir=ROOT / 'papers',
                                       workers=job['workers'], retries=1)
                update_index(day, papers)
            except (OSError, ValueError, RuntimeError) as exc:
                print(exc, flush=True)
                result = 1
            if result:
                failed = True
                print(f'{day} 部分任务失败，请重新提交原命令。', flush=True)
            else:
                print(f'{day} 处理完成', flush=True)
            path.unlink()
    return int(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    submit = commands.add_parser('submit', help='Queue the bookmarked versions in reading order')
    submit.add_argument('--date', required=True)
    submit.add_argument('--ids', nargs='+', required=True)
    submit.add_argument('--workers', type=int, default=4)
    submit.add_argument('--list', action='store_true', help='Check selection without queueing')
    commands.add_parser('resume', help='Process interrupted batches in the foreground')
    args = parser.parse_args(argv)
    if args.action == 'resume':
        ROOT.mkdir(parents=True, exist_ok=True)
        return drain_queue()
    if args.workers < 1:
        parser.error('Use positive --workers')
    try:
        papers = select_papers(args.date, args.ids)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for key, paper in papers.items():
        print(key, paper['title'])
    if args.list:
        return 0
    for executable in ('pdftotext', 'codex'):
        if not shutil.which(executable):
            parser.error(f'{executable} not found in PATH')
    path = ROOT / 'queue' / f'{time.time_ns()}-{os.getpid()}.json'
    write_json(path, dict(date=args.date, ids=list(papers), workers=args.workers), durable=True)
    log = ROOT / 'reading.log'
    with log.open('a') as stream:
        subprocess.Popen([sys.executable, '-u', '-m', 'daily_arxiv.local_reading', 'resume'],
                         cwd=PROJECT_DIR, stdin=subprocess.DEVNULL, stdout=stream,
                         stderr=subprocess.STDOUT, start_new_session=True)
    print(f'已提交 {len(papers)} 篇论文，后台生成中。\n阅读目录  {ROOT / "index.md"}\n查看进度  tail -f {log}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
