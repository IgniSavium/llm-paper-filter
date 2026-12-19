# Private conference reading notes

Run these commands from the repository root on Linux with Python 3.11+, a
logged-in Codex CLI with access to GPT-6.3 Astra, and a completed accepted
conference report. The reader selects MechInterp = 5 or CompGen = 5, once per
OpenReview forum ID. Listing works offline and makes no model calls.

```sh
python -m openreview.local_reading ICLR_2027 explanation --list
python -m openreview.local_reading NeurIPS_2026 authors --list
```

## Inputs

Place a verified local PDF in `<pdf-dir>/<id>.pdf` or
`<pdf-dir>/<id>/<id>.pdf`. Match public preprints against the accepted title
and byline before using them. Prefer a signed conference version for author
roles. Keep anonymous papers out of the author queue until names are public.
When downloading in parallel, write to a temporary name and rename to
`.pdf` once the download and identity checks succeed.

| Task | Prompt | Reasoning | Search |
| --- | --- | --- | --- |
| explanation | [Paper explanation](../openreview/prompts/explanation.md) | High | Disabled |
| authors | [Author biographies](../openreview/prompts/authors.md) | Medium | Live |

The explanation template's historical `{paper_openreview_url}` slot takes the
absolute **local PDF path**. The author template receives that path and the
official conference URL, falling back to the OpenReview forum. Each paper
gets a separate read-only `codex exec` session. No OCR step is required.
The default disables Fast. Pass `--fast` to request priority service.

## Running and resuming

```sh
python -m openreview.local_reading ICLR_2027 explanation --pdf-dir ./openreview/runs/pdfs/ICLR_2027 --workers 8 --fast
tmux new-session -d -s paper-authors 'python -u -m openreview.local_reading NeurIPS_2026 authors --pdf-dir ./openreview/runs/pdfs/NeurIPS_2026 --workers 12 --watch'
```

Choose concurrency to fit the account quota. Use `--codex /path/to/codex` to
select an executable. A one-shot run exits nonzero for missing inputs or a
failed worker. Rerun the same command to resume. With `--watch`, the queue
checks for arriving PDFs, retries failures after five minutes and exits once
every selected entry succeeds. A detached tmux session survives SSH logout.

## Local outputs

Files go to `openreview/runs/local_reading/<corpus>/<task>/<standard-or-fast>/`.
Each Markdown file is the exact final message from Codex. A JSON sidecar
records the PDF, prompt and response checksums and model settings. These
files stay under the repository's ignored runs directory, outside the public
report and statistics inputs. The runner never publishes or pushes files.

The runner checks the completion event, evidence of PDF access, author search
events and byte-for-byte agreement with the final response. Verify important
claims against the linked sources, particularly the basis and date of citation
counts and the paper's explicit contribution statements.
