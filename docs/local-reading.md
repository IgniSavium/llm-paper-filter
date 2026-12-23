# Read conference papers locally

The [public archive](https://ignisavium.github.io/llm-paper-filter/) helps you
choose papers from abstracts. For a closer read, you can generate Chinese
notes from the full PDFs and build a searchable library for your own computer.
The library opens in a browser or in VS Code. It works offline once built.

The repository tracks the [reader code](../openreview/local_reading/) and
[prompts](../openreview/prompts/). PDFs, notes, bookmarks and built packages
stay out of Git and GitHub Pages. Generating notes uses your signed-in Codex
account and sends paper content to the model. Author research also uses web
search. Use papers you have permission to process.

## Choose a reading list

Run the commands from the repository root on Linux with Python 3.11+ and the
[project dependencies](../requirements.txt). Start with a completed
[accepted conference report](../openreview/README.md). Each OpenReview forum
appears once in a list.

### By research interest

The default list includes papers with a MechInterp or CompGen score of 5.
Preview it without network access or model calls.

```sh
python -m openreview.local_reading ICLR_2027 explanation --list
```

Save each paper as `<pdf-dir>/<forum-id>.pdf` or
`<pdf-dir>/<forum-id>/<forum-id>.pdf`. Check the title and byline if you use
a preprint. The examples below use `openreview/runs/pdfs/ICLR_2027`.

### By reviewer scores

The ICLR 2027 high-rated list covers all research areas. Start with the
[report built from public chair decisions](../openreview/README.md#iclr-2027-public-decisions).
The selector checks the full set of public official ratings for each accepted
paper. It includes 444 and 4443. Add `--include-two` to include papers with
exactly two ratings of 4. Reviewer confidence is displayed separately.

```sh
python -m openreview.local_reading.ratings --include-two --download
python -m openreview.local_reading ICLR_2027_top_rated explanation --list
```

OpenReview may require [local credentials](../openreview/README.md#local-account-credentials).
The first command saves a selection under
`openreview/runs/local_reading/ICLR_2027_top_rated/`. Downloads use Poppler's
`pdftotext` to check the title or abstract on the first two pages. After an
interruption, run `python -m openreview.local_reading.ratings --download`
to reuse the selection and check existing PDFs. Use `--refresh` to recompute
the list, including `--include-two` again if desired.

## Generate Markdown

Use a signed-in Codex CLI with access to GPT-6.3 Astra. Choose the command for
your list. The high-rated collection uses its own PDF directory by default.

```sh
python -m openreview.local_reading ICLR_2027 explanation --pdf-dir openreview/runs/pdfs/ICLR_2027
python -m openreview.local_reading ICLR_2027_top_rated explanation
```

Each paper runs in a separate read-only Codex session. The
[explanation prompt](../openreview/prompts/explanation.md) uses high reasoning
effort with search disabled. Its historical `{paper_openreview_url}` field
receives the absolute local PDF path. Check key claims against the paper,
especially when the available PDF predates the acceptance decision.

For a collection with public author names and signed PDFs, you can also run
the [author prompt](../openreview/prompts/authors.md). It uses medium reasoning
effort, the official paper link and live search. Verify author roles and
citation dates against the cited sources.

```sh
python -m openreview.local_reading NeurIPS_2026 authors --pdf-dir openreview/runs/pdfs/NeurIPS_2026
```

Set `--workers N` to control concurrency, `--fast` to request priority service,
or `--codex PATH` to select a CLI. A one-shot run exits with an error if a
PDF is missing or a worker fails. Rerun the command to resume. For a long
batch, use `--watch` inside tmux to wait for PDFs and retry failed jobs.

The runner saves the final answer and checksums under
`openreview/runs/local_reading/<corpus>/<task>/<standard-or-fast>/`.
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
