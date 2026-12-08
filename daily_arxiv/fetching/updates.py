"""Discover recently public versions and keep immutable, model-independent batches."""
import fcntl
import json
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from daily_arxiv.fetching.oai import DEFAULT_CATEGORIES, fetch_metadata_updates
from daily_arxiv.fetching.snapshots import load_paper_input, paper_info_digest, save_snapshot


def version_key(paper):
    match = re.search(r'/abs/(.+?)/?$', paper['url'])
    if not match:
        raise ValueError(f"Not an arXiv paper URL: {paper['url']}")
    identifier = match.group(1)
    if not re.search(r'v\d+$', identifier):
        version = re.search(r'v(\d+)', paper.get('status', ''))
        if not version:
            raise ValueError(f"Missing arXiv version: {paper['url']}")
        identifier += 'v' + version.group(1)
    return identifier


def snapshot_paths(directory):
    return sorted(Path(directory).glob('papers_*.json')) + sorted((Path(directory) / 'updates').glob('*/papers_*.json'))


def metadata_key(paper):
    """A version can receive bibliographic/administrative updates in place."""
    return version_key(paper), paper_info_digest([paper])


def _save_sync_json(path, payload):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as handle:
        json.dump(payload, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def latest_papers(rows):
    """Collapse cross-category races and multiple versions to one latest article."""
    latest = {}
    for paper in rows:
        key = version_key(paper)
        identifier, number = re.fullmatch(r'(.+)v(\d+)', key).groups()
        rank = (int(number), paper.get('oai_datestamp', ''))
        if identifier not in latest or rank > latest[identifier][0]:
            latest[identifier] = (rank, paper)
    return sorted((entry[1] for entry in latest.values()),
                  key=lambda p: (p['oai_datestamp'], version_key(p)))


def discover_updates(directory, max_results=5000, lookback_days=7, now=None, *,
                     sync_from=None, categories=DEFAULT_CATEGORIES, through_date=None):
    """Recover unseen latest versions and batch them by metadata modification day.

    A saved cursor widens the query after outages. Explicit dates elsewhere query
    the provider independently, without excluding versions collected on other days.
    """
    if max_results < 1 or lookback_days < 1:
        raise ValueError('Batch size and overlap days must be positive')
    now = now or datetime.now(timezone.utc)
    today = now.astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat()
    end = through_date or now.astimezone(timezone.utc).date().isoformat()
    datetime.strptime(end, '%Y-%m-%d')
    if end > now.astimezone(timezone.utc).date().isoformat():
        raise ValueError('Cannot fetch a future metadata modification date')
    start = (datetime.strptime(end, '%Y-%m-%d').date() - timedelta(days=lookback_days - 1)).isoformat()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    categories = tuple(dict.fromkeys(categories))
    with (directory / '.updates.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_path = directory / 'oai_sync_state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        origin_path = directory / 'oai_sync_origin.json'
        origin = json.loads(origin_path.read_text())['from'] if origin_path.exists() else start
        datetime.strptime(origin, '%Y-%m-%d')
        if state:
            if state.get('schema_version') != 1:
                raise ValueError('Unknown OAI sync state schema')
            previous = state.get('last_successful_until', state['last_successful_response_day'])
            start = min(start, (datetime.strptime(previous, '%Y-%m-%d').date()
                                - timedelta(days=lookback_days - 1)).isoformat())
            if set(categories) - set(state['categories']):
                start = min(start, state['initial_from'])
        if not state or origin < state.get('initial_from', origin):
            start = min(start, origin)
        if sync_from:
            datetime.strptime(sync_from, '%Y-%m-%d')
            if sync_from > end:
                raise ValueError('--sync_from must not be after --through_date')
            start = min(start, sync_from)
        if not origin_path.exists() or start < origin:
            _save_sync_json(origin_path, {'from': start})
        known = set()
        for path in snapshot_paths(directory):
            rows, _ = load_paper_input(path)
            known.update(metadata_key(p) for p in rows)
        print(f'Latest public metadata versions: {start} through {end}', flush=True)
        harvest = fetch_metadata_updates(start, until=end, categories=categories)
        groups = {}
        for paper in latest_papers(harvest.papers):
            day = paper['oai_datestamp']
            if not start <= day <= end:
                raise RuntimeError('Provider record is outside requested metadata dates; cursor not advanced')
            if metadata_key(paper) not in known:
                groups.setdefault(day, []).append(paper)
        for day, rows in sorted(groups.items()):
            for offset in range(0, len(rows), max_results):
                batch_rows = rows[offset:offset + max_results]
                batch = day + '_latest_updates_' + paper_info_digest(batch_rows)[:12]
                extra = {'batch_id': batch, 'batch_kind': 'latest_updates',
                         'discovered_at': now.isoformat(), 'collected_on': today,
                         'report_timezone': 'OAI datestamp', 'date_basis': 'metadata_datestamp',
                         'discovery_method': 'oai_pmh', 'arxiv_categories': list(categories),
                         'query_start_utc': start, 'query_end_utc': end,
                         'metadata_datestamp_range': [day, day],
                         'submission_date_range': [min(p['date'] for p in batch_rows), max(p['date'] for p in batch_rows)]}
                path = save_snapshot(batch_rows, day, directory / 'updates' / batch,
                                     source='recently_public', max_results=max_results, metadata_extra=extra)
                print(f'Latest updates for {day}: {path} ({len(batch_rows)} papers)', flush=True)
        if not groups:
            print('No unseen latest versions; pending model batches remain resumable.', flush=True)
        response_day = min(now.astimezone(timezone.utc).date().isoformat(), harvest.response_day)
        if state and response_day < state['last_successful_response_day']:
            raise RuntimeError('Provider response predates saved progress; cursor not advanced')
        _save_sync_json(state_path, {'schema_version': 1,
                       'last_successful_response_day': response_day,
                       'last_successful_until': min(end, harvest.response_day),
                       'initial_from': min(start, state.get('initial_from', start)),
                       'categories': list(categories), 'last_completed_at': now.isoformat(),
                       'last_record_count': harvest.record_count,
                       'last_deleted_identifiers': harvest.deleted_identifiers})
    return today, start


def completed_versions(model_dir, threshold=None, *, with_metadata=False):
    """Completed content stays complete after model, prompt or threshold changes."""
    from daily_arxiv.reporting.artifacts import load_completed_report
    done = set()
    for path in Path(model_dir).rglob('all_papers_*.json'):
        if any(part in path.parts for part in ('archives', '.history')) or any(part.startswith('.report-stage-') for part in path.parts):
            continue
        try:
            date = path.stem.removeprefix('all_papers_')
            reports = load_completed_report(path.parent.parent, date)
            done.update((metadata_key(p) if with_metadata else version_key(p))
                        for p in reports['all_papers']['all_papers_evaluated'])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return done


def pending_batches(directory, model_dir, threshold, start):
    done = completed_versions(model_dir, threshold, with_metadata=True)
    for path in snapshot_paths(directory):
        rows, date = load_paper_input(path)
        # Old explicit-date snapshots are backfilled only within the discovery window.
        if path.parent == Path(directory) and date < start:
            continue
        if rows and any(metadata_key(p) not in done for p in rows):
            yield path, date
