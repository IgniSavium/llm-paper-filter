# Read daily arXiv and conference papers locally

The [public archive](https://ignisavium.github.io/llm-paper-filter/) helps you
choose papers from abstracts. For a closer read, you can generate Chinese
notes from the full PDFs and build a searchable library for your own computer.
The library opens in a browser or in VS Code. It works offline once built.

The repository tracks the [reader code](../openreview/local_reading/) and
[prompts](../openreview/local_reading/prompts/). PDFs, notes, bookmarks and built packages
stay out of Git and GitHub Pages. Generating notes uses your signed-in Codex
account and sends paper content to the model. Author research also uses web
search. Use papers you have permission to process.

## Daily arXiv in VS Code

Use the server that holds the completed daily reports in
`daily_arxiv/runs/gpt-6-luna_runs/`. The project Python environment, Poppler's
`pdftotext` and a signed-in Codex CLI with GPT-6.3 Astra access are sufficient.
The daily workflow uses the conference explanation and author prompts.

1. Star papers on a daily report and open **仅看已收藏**. Arrange them in
   reading order. **复制生成命令** copies one command for all the stars in
   this report, including read papers and those hidden by score filters.
   Browser bookmarks span revisions. The command takes exact versions from
   this report. Copying alone leaves the server idle.
2. Paste the command into a VS Code terminal at the server repository root
   and press Enter. To check the selection without downloads or generation,
   append `--list` as in this example.

   ```sh
   python -m daily_arxiv.local_reading submit --date 2026-12-25 --ids 2201.12091v9 2201.12191v7 --list
   ```

3. A normal submission starts a detached worker. Close the terminal or
   follow progress with `tail -f daily_arxiv/runs/local_reading/reading.log`.
   Open `daily_arxiv/runs/local_reading/index.md` in VS Code Markdown Preview.
   The index groups selections by report date and links to available PDFs and
   notes when each batch finishes. These files stay out of Git and Pages.

Each submission checks the IDs against the local report. The worker processes
queued batches in order, downloads one PDF at a time and runs up to four note
tasks concurrently. Append `--workers 2` to reduce concurrency. Failed steps
get one retry. Paste the original command again to retry remaining failures.
Verified notes for the same revision are reused. A new revision gets its own
files. Removing a star leaves local copies in place.

After a server restart, the next submission resumes interrupted batches.
To resume them immediately in the foreground, run
`python -m daily_arxiv.local_reading resume`. Preserved historical Pages
snapshots may lack the button. The same command format works with their
report date and versioned IDs.

## Choose a conference reading list

Run the commands from the repository root on Linux with Python 3.11+ and the
[project dependencies](../requirements.txt). Start with a completed
[accepted conference report](../openreview/README.md). Each OpenReview forum
appears once in a list.

### By research interest

The default list includes papers with a MechInterp or CompGen score of 5.
Preview it without network access or model calls.

```sh
python -m openreview.local_reading ICLR_2027 all --list
python -m openreview.local_reading neurips2026-workshops all --list
```

For a workshop batch, put each completed accepted report under
`openreview/runs/<conference><year>-workshops/gpt-6-luna_runs/<workshop>/`.
The runner checks the venue and year of every report. When the batch has a
`pdf-queue.json`, its forum IDs must exactly match the five-point selection.

## Download and generate notes

Main conferences, workshops and the optional reviewer list share the same
download and note workers. Install Poppler for `pdftotext`. For automatic
downloads, install the official OpenReview SDK once in an isolated environment
to keep it separate from the repository's `openreview` package.

```sh
python -m venv openreview/runs/local_reading/.venv
openreview/runs/local_reading/.venv/bin/python -m pip install -r requirements-reading.txt
```

You can also set `OPENREVIEW_SDK_PYTHON` to an existing SDK interpreter.
Use [local credentials](../openreview/README.md#local-account-credentials)
for authenticated downloads. A fully cached run needs no SDK or login.

With a signed-in Codex CLI, choose the command for your list.

```sh
python -m openreview.local_reading NeurIPS_2026 all --watch --workers 4
python -m openreview.local_reading ICLR_2027 all --watch --workers 4
python -m openreview.local_reading neurips2026-workshops all --watch --workers 4
```

Use `download` in place of `all` to fetch and validate PDFs only. With `all`,
each verified PDF enters the explanation queue immediately. Author notes
also run when the report provides public names. A download limit leaves
local work running. The log distinguishes login and PDF errors. All lists
share the server's retry time in `openreview/runs/local_reading/pdf-retry.json`.
With `--watch`, a 429 without timing information pauses downloads for an hour
before retrying.

The default PDF directory is `openreview/runs/local_reading/<corpus>/papers/`
or `openreview/runs/<batch>/local_reading/papers/` for workshops. The `all`
command reuses verified historical notes and preserves byline-only entries
without treating them as full papers. For a manual source, use `--pdf-dir`.
Save each paper as `<pdf-dir>/<forum-id>.pdf` or
`<pdf-dir>/<forum-id>/<forum-id>.pdf`. Check the title and byline if you use
a preprint. The examples below use `openreview/runs/pdfs/ICLR_2027`.

## Optional list by reviewer scores

The ICLR 2027 high-rated list covers all research areas. Start with the
[report built from public chair decisions](../openreview/README.md#iclr-2027-public-decisions).
The selector checks the full set of public official ratings for each accepted
paper. It includes 444 and 4443. Add `--include-two` to include papers with
exactly two ratings of 4. Reviewer confidence is displayed separately.

```sh
python -m openreview.local_reading.ratings --include-two --download
python -m openreview.local_reading ICLR_2027_top_rated all --list
```

OpenReview may require [local credentials](../openreview/README.md#local-account-credentials).
The first command saves a selection under
`openreview/runs/local_reading/ICLR_2027_top_rated/`. Downloads use Poppler's
`pdftotext` to check the title or abstract on the first two pages. After an
interruption, run `python -m openreview.local_reading.ratings --download`
to reuse the selection and check existing PDFs. Use `--refresh` to recompute
the list, including `--include-two` again if desired.

## Run a single note task from local PDFs

Use a signed-in Codex CLI with access to GPT-6.3 Astra. Choose the command for
your list. The high-rated collection uses its own PDF directory by default.

```sh
python -m openreview.local_reading ICLR_2027 explanation --pdf-dir openreview/runs/pdfs/ICLR_2027
python -m openreview.local_reading ICLR_2027_top_rated explanation
```

Each paper runs in a separate read-only Codex session. The
[explanation prompt](../openreview/local_reading/prompts/explanation.md) uses high reasoning
effort with search disabled. Its historical `{paper_openreview_url}` field
receives the absolute local PDF path. Check key claims against the paper,
especially when the available PDF predates the acceptance decision.

For a collection with public author names and signed PDFs, you can also run
the [author prompt](../openreview/local_reading/prompts/authors.md). It uses medium reasoning
effort, the official paper link and live search. Verify author roles and
citation dates against the cited sources.

```sh
python -m openreview.local_reading NeurIPS_2026 authors --pdf-dir openreview/runs/pdfs/NeurIPS_2026
```

Set `--workers N` to control concurrency, `--fast` to request priority service,
or `--codex PATH` to select a CLI. A one-shot run exits with an error if a
PDF is missing or a worker fails. Rerun the command to resume. For a long
batch, use `--watch` inside tmux to wait for PDFs and retry failed jobs.
To pause dispatch while watching, create a file named `PAUSE` in the list's
local reading directory. Remove it to resume. Active workers can finish.

The runner saves the final answer and checksums under
`<local reading directory>/<task>/<standard-or-fast>/`. Existing workshop
queues retain their original per-paper markers and service tiers directly
under `<task>/` so that resuming a mixed batch reuses every verified answer.
It checks for PDF access, completion and an exact match between the response
and the Markdown file. Author sessions must also show a search event.

## Build and open the library

Install Node.js 22+ and npm on the build machine. Run these commands once
and repeat them after changing the extension.

```sh
npm ci --ignore-scripts --prefix openreview/local_reading/reader
npm run package --prefix openreview/local_reading/reader
```

Build the volume that matches your generated notes.

```sh
python -m openreview.local_reading.book ICLR_2027 --pdf-dir openreview/runs/pdfs/ICLR_2027
python -m openreview.local_reading.book ICLR_2027_top_rated
```

If you used `--fast`, add `--tier fast`. To include author notes, add
`--authors-tier standard` or `--authors-tier fast`. The builder checks each
note against its PDF and saved checksums. For high-rated papers, an optional
`--titles PATH` accepts a UTF-8 file with one submission number and Chinese
title per line, separated by a space.

If you already keep a per-paper archive in `local_reading/<corpus>/papers/`,
use `--archive` instead of the PDF and tier options. This reads the existing
`local_reading/catalog.csv` for direction lists or each paper's
`generation.json` for the high-rated list. Building a ZIP makes no model calls.

The VSIX is built at `openreview/runs/offline-readers/Paper-Library.vsix`.
If you already have a library, install this file to update the extension.
For a new library, the builder writes
`openreview/runs/offline-readers/dist/<corpus>-Offline.zip`.
Extract the entire ZIP on your PC. Open `index.html` in a browser, or open the
folder in desktop VS Code 1.120+ and install the included `Paper-Library.vsix`
using **Extensions: Install from VSIX**. Right-click `index.html` and choose
**Paper Library: Open Index**. Each document opens in a tab in the same editor
group. Return to the index tab to keep browsing with the same filters.

Browser and VS Code stars are stored separately. The high-rated list has its
own stars. The ZIP keeps the original Markdown in `original/` and the reading
copies with local math rendering in `papers/`. Store personal annotations
separately so a rebuild leaves them intact.
