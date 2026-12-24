"""Isolated OpenReview SDK transport. Run with python -I to avoid the local package name."""
import contextlib
import json
import os
from pathlib import Path
import sys
import time

import openreview.api
import requests


def connect(config):
    # Use only the parent process's validated credentials. Never prompt in tmux.
    for name in ('OPENREVIEW_USERNAME', 'OPENREVIEW_PASSWORD'):
        os.environ.pop(name, None)
    api = config['api']
    client = openreview.api.OpenReviewClient(baseurl=api)
    client.session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
    request = client.session.request

    def send(method, url, **kwargs):
        if not url.startswith(api + '/'):
            raise ValueError('Unexpected SDK destination')
        kwargs.update(timeout=(15, 100), allow_redirects=False)
        return request(method, url, **kwargs)

    client.session.request = send
    return client


def require_token(method):
    raise RuntimeError('MFA requires a locally configured token')


def serve():
    jobs = sys.stdin
    sys.stdin = open(os.devnull)
    config = json.loads(jobs.readline())
    credentials = config['credentials']
    client = None
    for line in jobs:
        job = json.loads(line)
        reply = {'phase': 'login'}

        def observe(response, **kwargs):
            reply.update(status=response.status_code, headers={
                k.lower(): v for k, v in response.headers.items()
                if 'ratelimit' in k.lower() or k.lower() == 'retry-after'})
            if not 200 <= response.status_code < 300:
                raise requests.HTTPError()

        try:
            if client is None or time.monotonic() >= renew:
                client = connect(config)
                client.session.hooks['response'] = [observe]
                renew = time.monotonic() + 3000
                if 'token' in credentials:
                    client.headers['Authorization'] = 'Bearer ' + credentials['token']
                elif credentials:
                    client.login_user(**credentials, mfa_code_provider=require_token)
            reply = {'phase': 'pdf'}
            data = client.get_pdf(job['id'])
            Path(job['path']).write_bytes(data)
            reply['ok'] = True
        except Exception as exc:
            # SDK exceptions can include credentials or private response bodies.
            reply['error'] = type(exc).__name__
            if reply['phase'] == 'login' or reply.get('status') in (401, 403):
                client = None
        print(json.dumps(reply), file=sys.__stdout__, flush=True)


if __name__ == '__main__':
    with contextlib.redirect_stdout(sys.stderr):
        serve()
