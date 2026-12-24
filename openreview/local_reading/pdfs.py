"""One validated PDF store and one rate-limited SDK session per reading run."""
from email.utils import parsedate_to_datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unicodedata

from daily_arxiv.filtering.pipeline import write_json
from daily_arxiv.reporting.artifacts import file_digest
from openreview.fetching import API_URLS, load_credentials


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
        raise ValueError(f"PDF does not match {paper.get('openreview_id', paper.get('id'))}")


def retry_at(headers, status, now):
    """OpenReview can send both relative seconds and absolute timestamps."""
    headers = {k.lower(): v for k, v in headers.items()}
    if (status != 429 and not (status == 503 and 'retry-after' in headers)
            and all(headers.get(k) != '0' for k in ('x-ratelimit-remaining', 'ratelimit-remaining'))):
        return 0
    times = []
    for name in ('retry-after', 'ratelimit-reset', 'x-ratelimit-reset'):
        value = headers.get(name, '')
        if value.isdigit():
            n = int(value)
            times.append(n / 1000 if n >= 10**12 else n if n >= 10**9 else now + n)
        elif value:
            try:
                times.append(parsedate_to_datetime(value).timestamp())
            except (TypeError, ValueError, OverflowError):
                pass
    return max((t for t in times if t > now), default=now + 3600) + 3


class DownloadDeferred(RuntimeError):
    def __init__(self, until, reason):
        self.until = until
        super().__init__(reason + ', paused until ' + time.strftime('%F %T', time.localtime(until)))


class PDFClient:
    """Keep the official SDK isolated from this repository's own openreview package."""
    def __init__(self, directory):
        self.directory = directory
        self.process = None

    def close(self):
        proc, self.process = self.process, None
        if proc is not None:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()

    def _request(self, key, path):
        if self.process is None:
            config = dict(api=API_URLS[0], credentials=load_credentials())
            venv = self.directory / '.venv/bin/python'
            python = os.environ.get('OPENREVIEW_SDK_PYTHON') or (venv if venv.is_file() else sys.executable)
            self.process = subprocess.Popen(
                [python, '-I', str(Path(__file__).with_name('_sdk.py'))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            self.process.stdin.write(json.dumps(config) + '\n')
        self.process.stdin.write(json.dumps(dict(id=key, path=str(path.resolve()))) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            self.close()
            raise RuntimeError('OpenReview SDK exited. Check requirements-reading.txt and OPENREVIEW_SDK_PYTHON')
        return json.loads(line)

    def fetch(self, key, path):
        # Share the server's reset time across concurrent corpora and restarts.
        self.directory.mkdir(parents=True, exist_ok=True)
        state = self.directory / 'pdf-retry.json'
        with (self.directory / 'pdf.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if state.exists():
                saved = json.loads(state.read_text())
                if saved['until'] > time.time():
                    raise DownloadDeferred(saved['until'], saved['reason'])
            reply = self._request(key, path)
            status = reply.get('status')
            phase = reply.get('phase', 'pdf')
            reason = f'OpenReview {phase} HTTP {status}'
            until = retry_at(reply.get('headers', {}), status, time.time())
            if until:
                write_json(state, {'until': until, 'reason': reason}, durable=True)
            if not reply.get('ok'):
                if until:
                    raise DownloadDeferred(until, reason)
                if phase == 'login' and status in (200, 400, 401, 403):
                    raise RuntimeError(f'{reason}. Check local credentials or configure a session token.')
                raise OSError(f"{reason}, {reply.get('error')}")


def prepare_pdf(client, folder, key, paper, *, fetch, known_digest=None):
    """Reuse a verified archive or validate a supplied/downloaded paper before publication."""
    dest = folder / key / f'{key}.pdf'
    flat = folder / f'{key}.pdf'
    if not dest.is_file() and flat.is_file():
        dest = flat
    if dest.is_file():
        if known_digest:
            if file_digest(dest) != known_digest:
                raise ValueError(f'Archived PDF changed: {key}')
        else:
            check_pdf(dest, paper)
        return dest
    if not fetch:
        raise FileNotFoundError(f'Missing PDF: {key}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        partial = Path(temp) / 'download.part'
        client.fetch(key, partial)
        check_pdf(partial, paper)
        if known_digest and file_digest(partial) != known_digest:
            raise ValueError(f'Fetched version differs from archive: {key}')
        write_json(dest.with_suffix('.source.json'), {'source': f'https://openreview.net/pdf?id={key}'})
        partial.replace(dest)
    return dest
