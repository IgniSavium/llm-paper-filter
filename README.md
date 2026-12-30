# LLM Paper Filter

AI-filtered, bilingual arXiv and conference reading lists by [IgniSavium](https://github.com/IgniSavium).

**[Read the paper archive →](https://ignisavium.github.io/llm-paper-filter/)**

Fetches papers from **cs.AI, cs.LG, cs.CL, and stat.ML**, independently scores
**MechInterp and CompGen** from 1–5, and translates selected
papers into Chinese. Reports support custom filters, formulas, bookmarks, and
light/dark themes. Bookmarks and reading order can be backed up to a local JSON
file and restored after clearing browser data. Conference web readers load 50
papers per page; the original offline reports remain self-contained.
The website groups reports by month and shows each direction's
5-point paper count.

![Bilingual reading report](imgs/html_gui.png)

## Quick start

Requires Linux, Python 3.11+, Node.js, and a ChatGPT-authenticated Codex CLI.
The default backend is `gpt-6-luna`; no GPU is needed. GPT scoring and
translation use one concurrent request by default for stable unattended runs.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
npm install -g @openai/codex
codex login  # Use --device-auth on a headless machine
python daily_arxiv/run_daily_arxiv.py --date 2026-10-08 --workers 1
```

Open `daily_arxiv/runs/gpt-6-luna_runs/html_reports/report_YYYY-MM-DD.html`.
Daily arXiv papers are translated, retained as hits, and published only when
at least one direction scores 5, including historical reports. Raw inputs and
evaluation records remain available for recovery without rescoring rejected papers.
Conference admission remains at 4 or higher.

New GPT daily reports rank shortlisted papers by author and institution evidence.
The [default filter](docs/usage.md#html-filters-and-reading) shows the two highest
priority tiers plus every paper scoring 5 in both directions.

To review the new interface without inference or publishing:

```bash
python -m daily_arxiv.reporting.preview
```

Open the printed HTML file. It uses local paper text and clearly labeled example
author assessments; it does not perform research or update daily reports.

Dates refer to **UTC arXiv OAI metadata modification dates**, not submission or
announcement dates. Historical queries use currently available metadata.

Customize the [filter prompt](paper_processing/prompts.py).
See [advanced usage](docs/usage.md) for date ranges and local vLLM models.

### Read selected daily papers in VS Code

Star papers in a daily report, open **仅看已收藏**, and click **复制生成命令**.
Paste the command into the server terminal at the repository root. Open
`daily_arxiv/runs/local_reading/index.md` in VS Code to read the PDFs,
Chinese explanations and author profiles. See the
[daily reading guide](docs/local-reading.md#daily-arxiv-in-vs-code) for setup and retries.

## Conference papers

Fetch accepted ICML, NeurIPS and ICLR main-track papers and reuse the same
scoring, translation and HTML reader. Defaults cover 2023–2026 in 2026;
current-year lists can be refreshed as accepted papers become public.
Use `--paper_status submitted` to screen public active submissions before decisions
(for example ICLR 2027); availability depends on the venue's disclosure policy.

```bash
python openreview/fetch_openreview_papers.py
python openreview/run_openreview.py --workers 1
python openreview/run_openreview.py --paper_status submitted --conferences ICLR --years 2027 --workers 1
```

Conference data is updated manually, independently of the daily arXiv scheduler.
After a conference run, regenerate and publish its statistics and readers explicitly:

```bash
pip install -r requirements-statistics.txt
python openreview/analyze_direction_counts.py
python -m daily_arxiv.reporting.site --update-openreview
```

See the [conference guide](openreview/README.md) for OpenReview access, the
NeurIPS website and other official proceedings.

### Optional local reading

After choosing papers, you can [build a personal reading library](docs/local-reading.md)
with full PDFs and Chinese notes for a browser or VS Code. You can also select
ICLR 2027 papers by reviewer scores across all research areas. The library
and its generated notes stay on your computer and are excluded from GitHub Pages.

## Daily updates and website

```bash
python daily_arxiv/scheduler.py start \
  --at 01:00 --timezone Asia/Shanghai --day_lag 2 --lookback_days 7 \
  --workers 1 --publish-site
python daily_arxiv/scheduler.py status
```

The `arxiv-daily` tmux session runs at **01:00 Beijing time**, processing
**two days earlier**. The website starts at **2026-10-08**. Completed reports
and historical corrections are automatically pushed to `gh-pages`; future-dated
reports are withheld. Empty dates appear as unlinked archive entries;
“Read the latest report” skips them. Configure GitHub Pages to serve `gh-pages` at `/` and
provide Git credentials that allow unattended pushes to `origin`.

Inference resumes from caches; failed jobs and uploads retry automatically.
When a job finishes after a daily trigger or the scheduler restarts, it checks
for overdue reports and runs a catch-up immediately, respecting existing retry
and quota waits.
State and logs are in `daily_arxiv/runs/.scheduler/`. To change options, stop
with `python daily_arxiv/scheduler.py stop`, then start again. After a machine
restart, start the scheduler again using the same state directory.

To preview the complete website locally after a run:

```bash
python -m daily_arxiv.reporting.site --update-openreview --output /tmp/arxiv-site
python -m http.server 8000 --bind 127.0.0.1 --directory /tmp/arxiv-site
```

Open `http://localhost:8000/`; conference pagination requires HTTP(S).
To publish manually or export through a specific date:

```bash
python -m daily_arxiv.reporting.site --through-date 2026-10-08 --output /tmp/arxiv-site
python -m daily_arxiv.reporting.site --through-date 2026-10-08
```

Code lives on `main`; website files live on `gh-pages`. Generated inputs,
caches, and logs stay local.

The homepage also contains manually published OpenReview direction statistics and
conference reports grouped by year and sorted by submission deadline. The 2026
archive includes ACL, EMNLP, COLM and CVPR alongside ICLR, ICML and NeurIPS.
Daily publication preserves these sections and assets
without fetching, scoring or rebuilding conference content. Conference readers include
only MechInterp / CompGen scores of 4 or 5; the daily archive uses only MechInterp and CompGen. See [OpenReview Pages](openreview/README.md#github-pages).

## Project structure

| Task | Start here |
| --- | --- |
| Score and translate | [Prompts](paper_processing/prompts.py), [formula handling](paper_processing/math_text.py), [file I/O](paper_processing/storage.py) |
| Run daily arXiv | [Fetching](daily_arxiv/fetching/), [runner](daily_arxiv/cli/runner.py), [scheduler](daily_arxiv/scheduling/scheduler.py) |
| Inspect filtering | [Shared pipeline](daily_arxiv/filtering/pipeline.py), [Codex](daily_arxiv/filtering/codex.py), [daily author review](daily_arxiv/filtering/authors.py) |
| Screen conferences | [Sources](openreview/README.md#source-code), [queue](openreview/process_snapshots.py), [translation repair](openreview/repair_translations.py) |
| Read full papers | [Selection](openreview/local_reading/selection.py), [PDFs](openreview/local_reading/pdfs.py), [prompts](openreview/local_reading/prompts/), [offline reader](openreview/local_reading/reader/) |
| Edit reports and Pages | [Homepage](daily_arxiv/reporting/templates/index.html), [reader](daily_arxiv/reporting/templates/report.html), [publisher](daily_arxiv/reporting/site.py), [conference archive](openreview/archive/) |

Both `daily_arxiv/` and `openreview/` keep inputs in `paper_info/` and outputs,
caches and job state in `runs/`. Git ignores both directories.

## Development

Run the [daily and shared tests](tests/), [conference and reading tests](openreview/tests/)
and VS Code extension test from the repository root.

```bash
python -m pytest tests openreview/tests -q
node --test openreview/local_reading/reader/extension.test.js
```

## License

[MIT](LICENSE). Bundled KaTeX retains its upstream license;
paper content remains subject to each article's license.
