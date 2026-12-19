# hf-find

An [`hf` CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) extension for semantic search over the Hugging Face Hub — datasets and models — from your terminal. It searches by meaning rather than keywords, finds repos similar to one you already have, and shows what's trending.

It queries a Hub semantic-search backend (embeddings plus one-sentence summaries over ~567k dataset cards and ~688k model cards) and follows `hf`'s agent-ergonomics contract: data on stdout, hints on stderr, and every error carries its remedy.

## When to use it

| Need | Use |
|---|---|
| Concept or description ("aerial segmentation datasets") | `hf find datasets "aerial segmentation datasets"` |
| Exact or partial repo name ("iSAID", "rtdetr") | `hf datasets ls --search` / `hf models ls --search` |
| More like a repo you already have | `hf find similar <repo_id>` |

`hf find` matches by meaning over one-sentence card summaries. `hf datasets ls --search` and `hf models ls --search` match substrings in repo names, so they miss anything phrased differently.

## Install

```bash
hf extensions install davanstrien/hf-find
hf find --help
```

Update or uninstall:

```bash
hf extensions update find
hf extensions remove find
```

`hf extensions list` shows installed extensions, and `hf extensions search` finds `hf-find` (extensions are tagged with the `hf-extension` topic on GitHub). Installed extensions are not listed in `hf`'s main command tree, so use `hf extensions list` rather than `which hf-find`.

## Usage

```
hf find datasets "medieval manuscripts"     # semantic dataset search
hf find models   "OCR" --min-params 100M    # model search + param filter
hf find similar  <repo_id>                  # similar repos (auto-detects type)
hf find trending [datasets|models]          # what's trending
hf find status                              # backend health + index freshness
```

### Options and filters

| Option | Applies to | Notes |
|---|---|---|
| `-k N` | `datasets`, `models`, `similar`, `trending` | Result count, 1–100 (default 10; the backend caps at 100). `trending` also accepts `-n` / `--limit`. |
| `--sort-by similarity\|likes\|downloads\|trending\|updated` | `datasets`, `models`, `similar` | Re-rank the matches. Default `similarity`. |
| `--min-likes`, `--min-downloads` | `datasets`, `models`, `similar`, `trending` | Quality floor; `--min-downloads 100` cuts most abandoned repos. |
| `--min-params`, `--max-params` | `models` | Accepts `500M`, `1.5B`, `2B`, or a plain int. |
| `--no-quantized` | `models` | Drop quantized mirrors (GGUF/MLX/AWQ/GPTQ/FP8). Quantized copies are already demoted by default unless the query asks for GGUF/MLX/etc., and fine-tunes are never penalized — this drops them entirely. |
| `--task` | `datasets`, `models`, `similar` | Exact pipeline tag, e.g. `image-segmentation`, `text-generation`. |
| `--license` | `datasets`, `models`, `similar` | Case-insensitive, e.g. `apache-2.0` or `Apache-2.0`. |
| `--language` | `datasets`, `models`, `similar` | Exact language tag, e.g. `en`. Datasets only in practice — model cards rarely set it. |
| `--modified-since` | `datasets`, `models`, `similar` | ISO date or datetime, e.g. `2026-01-01`; normalized to UTC. |
| `--type dataset\|model` | `similar` | Skips auto-detection, which otherwise resolves the type in one `/lookup` call. |
| `--format auto\|human\|agent\|json\|quiet` | all commands | `auto` picks a human table in a terminal, TSV when an agent is detected. |

All filters are exact-match and combine with the semantic query:

```bash
hf find models "OCR" --task image-text-to-text --license apache-2.0
hf find datasets "speech" --language en --modified-since 2026-01-01
hf find models "OCR" --license Apache-2.0 --min-downloads 100 --sort-by downloads
```

Ranking is by semantic similarity alone, so a 0-download mirror can outrank the canonical repo. When it matters that a result is real and maintained, add `--min-downloads` or `--sort-by downloads` rather than trusting the default order.

Invalid input fails fast client-side with a one-line remedy, never a raw backend error: an empty query, `-k 0`, `-k 200`, `--sort-by bogus`, `similar --type bogus`, negative `--min-likes` / `--min-downloads`, `--min-params` greater than `--max-params`, a non-ISO `--modified-since`, or an unparseable size.

### Example outputs

Each row carries `license` and `task` alongside the id, similarity, likes, downloads, and a one-sentence summary, so checking a candidate's licence does not need a per-result `hf datasets info` call. The summary describes the card, not the files: confirm the repo actually holds what you need (`hf datasets info <id>` / `hf models info <id>`) before committing to a dataset.

The examples below pass `--format human` so the table renders even when an agent is detected. Likes and downloads are compacted (e.g. `150.3k`); summaries are truncated to fit the terminal, and multi-value `license` / `task` fields show the first value plus a count of the rest (e.g. `automatic-speech-recognition+1`).

`hf find datasets "medieval manuscripts" -k 3 --format human`

```
ID                                            SIM LIKES DLOADS LICENSE      TASK                 SUMMARY
------------------------------------------- ----- ----- ------ ------------ -------------------- ------------------------
Vault-of-History/Medival_Manuscripts        82.7%     0     29 cc-by-nc-4.0 text-classification  This English, Latin, an…
biglam/icdar2021-historical-document-dating 82.4%     2     13 cc-by-4.0    image-classification This dataset contains 1…
wjbmattingly/medieval-letters-htr-synthetic 81.1%     0     97 -            -                    This dataset provides 8…
```

`hf find models "OCR" --license apache-2.0 --min-params 100M -k 3 --format human`

```
ID                 SIM LIKES DLOADS PARAMS LICENSE    TASK                 SUMMARY
---------------- ----- ----- ------ ------ ---------- -------------------- -------------------------
PleIAs/OCRerrcr  72.1%    15      3 434.0M apache-2.0 token-classification OCRerrcr is a DeBERTa-v2…
reducto/RolmOCR  67.1%   585 150.3k   8.3B apache-2.0 image-text-to-text   RolmOCR is a Qwen2.5-VL-…
kp-forks/RolmOCR 67.1%     0      1   8.3B apache-2.0 image-text-to-text   RolmOCR is a fine-tuned…
```

`hf find similar wjbmattingly/medieval-letters-htr-synthetic -k 3 --format human` — the repo type is auto-detected (dataset) via one `/lookup` call:

```
ID                                            SIM LIKES DLOADS LICENSE   TASK                 SUMMARY
------------------------------------------- ----- ----- ------ --------- -------------------- ------------------------
biglam/icdar2021-historical-document-dating 88.2%     2     13 cc-by-4.0 image-classification This dataset contains 1…
dh-unibe/image-text_bullinger-autoren       87.3%     0    142 mit       -                    This dataset contains 8…
samaritan-ai/samaritan_hebrew_LightOnOcr    87.2%     0     34 cc-by-4.0 image-to-text        This dataset contains 4…
```

`hf find trending models -k 3 --format human`

```
ID                      SIM LIKES DLOADS PARAMS LICENSE    TASK                SUMMARY
-------------------- ------ ----- ------ ------ ---------- ------------------- ------------------------
MiniMaxAI/MiniMax-H3 100.0%  7.4k   6.5M      0 other      image-text-to-video MiniMax H3 is an omni-m…
krea/Krea-2-Turbo    100.0%  2.3k  87.7k  12.8B other      text-to-image       Krea 2 Text-to-Image Mo…
hexgrad/Kokoro-82M   100.0%  7.5k  13.8M      0 apache-2.0 text-to-speech      Kokoro is an 82-million…
```

## Agent mode

When a coding agent is driving — detected the same best-effort way native `hf` does (a Hub-maintained agent-harness registry plus `AI_AGENT` / `AGENT`) — output switches automatically: TSV rows on stdout, hints on stderr. Force it with `--format agent`; force the human table with `--format human`. Coding agents can use the bundled [`SKILL.md`](SKILL.md), which covers the same commands, filters, and output contract.

TSV columns are `id`, `similarity` (raw float), `likes`, `downloads`, [`param_count` for models], `license`, `task`, `created_at`, and `summary` last (free text; tabs and newlines escaped, so it parses as a clean table):

```bash
$ AI_AGENT=1 hf find models "OCR" -k 2   # stdout (tab-separated):
model_id	similarity	likes	downloads	param_count	license	task	created_at	summary
PleIAs/OCRerrcr	0.7209532856941223	15	3	434014210	apache-2.0	token-classification	2025-11-18T14:22:10Z	OCRerrcr is a DeBERTa-v2-based token classification model for English, French, and German that detects OCR errors, trained on 1,000 documents from the Finance Commons and Common Corpus with an agnostic error rate.
Fondelton/Richardson	0.6932852864265442	0	0	0	cc0-1.0	None	2026-02-04T09:11:03Z	This English OCR model is a fine-tune of DeepSeek-OCR trained on the FineWiki and GSM8K datasets for text recognition tasks.
```

(Missing card fields render as `None` in TSV, matching native `hf` agent tables.)

For a structured payload, pass **`--format json`** — one object per invocation:

```bash
$ hf find datasets "medieval manuscripts" -k 2 --format json   # stdout:
{"query": "medieval manuscripts", "type": "datasets", "count": 2, "results": [{"dataset_id": "Vault-of-History/Medival_Manuscripts", "similarity": 0.8268911838531494, "summary": "This English, Latin, and Greek text-classification dataset archives medieval manuscript records from the 5th to 15th centuries, focusing on their historical context, typology, and illumination status for digital humanities research.", "likes": 0, "downloads": 29, "task": "text-classification", "license": "cc-by-nc-4.0", "language": "en, la, el", "last_modified": "2026-08-13T07:55:01Z", "created_at": "2026-08-13T07:50:12Z"}, {"dataset_id": "biglam/icdar2021-historical-document-dating", "similarity": 0.824470043182373, "summary": "This dataset contains 13,810 medieval manuscript page images from e-codices, labeled with their period and confidence interval to support palaeographical dating tasks.", "likes": 2, "downloads": 13, "task": "image-classification", "license": "cc-by-4.0", "language": null, "last_modified": "2026-08-03T16:58:54Z", "created_at": "2024-06-12T10:15:00Z"}]}
```

The object carries `{query, type, count, results[]}`; each result has `dataset_id` / `model_id`, `similarity`, `summary`, `likes`, `downloads`, `license`, `task`, `language`, `last_modified`, `created_at` (and `param_count` for models). `similar` swaps `query` for `repo_id`; `trending` returns `{type, count, results[]}`, and `status` a single object — so `status` emits JSON in both agent and json modes.

Hints go to **stderr** in `human` and `agent` modes. Here is the stderr from the medieval-manuscripts example above:

```
Hint: explore: hf find similar Vault-of-History/Medival_Manuscripts
Hint: view: hf datasets card Vault-of-History/Medival_Manuscripts
Hint: narrow: --task text-classification --license cc-by-nc-4.0 --min-downloads 100
```

**`--format json` and `--format quiet` keep stderr empty**, so a combined `2>&1` capture still parses cleanly — no need to remember `2>/dev/null`. (`human` and `agent` are the modes a person or an agent reads interactively; the machine formats stay silent.)

### Chained-discovery hints

Hints go to stderr and point at existing commands the caller can run next — never a pre-fetched extra API call:

- after `datasets` / `models` → `explore: hf find similar <top-id>` and `view: hf datasets card <id>`; an unfiltered search whose top match is strong also gets a `narrow:` line with filters built from the result set
- when the top similarity is below `0.70` → a low-similarity warning, and the `narrow:` hint is suppressed, because narrowing a bad result set points further into the wrong neighbourhood
- when fewer than `-k` results come back → a short-result-set warning (filters and near-duplicate collapse both shrink result sets)
- on `models` searches where results skew older than a year (`created_at`) or `--sort-by downloads`/`likes` is used without a recency filter → a `recent models?` nudge toward `--created-since` / `--sort-by trending`
- the bulk/offline DuckDB pointer (`duckdb -c ...`) appears only for empty/weak matches or large pulls (`-k >= 50`), so an ordinary search stays at a few lines
- after `similar` → the text-search variant and the card view
- after `trending` → `explore: hf find similar <top-id>`; when empty, a pointer to `hf find status` (stale index?) and `hf datasets ls --sort trending_score` (live Hub trending)
- after `status` → a warning when the last data refresh (or index timestamp) is more than 7 days old

### Errors carry their remedy

A bad repo id or an unreachable backend prints a one-line cause on stderr **and** the next step:

```
$ hf find similar this/does-not-exist-xyz          # stderr, exit 1:
Error: 'this/does-not-exist-xyz' not found as a dataset or model in the index
Hint: check the id, or search for it: hf find datasets "<name>"
```

## Bulk / offline access

The CLI is built for interactive, per-query lookups. When you want to filter or aggregate across the whole corpus, join it against your own data, or work offline, go straight to the public dataset the backend is built from, [`davanstrien/search-v3-embeddings`](https://huggingface.co/datasets/davanstrien/search-v3-embeddings): one-sentence summaries, embeddings, and card metadata for the indexed dataset and model cards. On an empty/weak match or a large pull (`-k >= 50`), the CLI prints this as a stderr hint.

With `hf datasets sql`:

```bash
hf datasets sql "
  SELECT id, summary, license, downloads
  FROM 'hf://datasets/davanstrien/search-v3-embeddings/models/part-*.parquet'
  WHERE task = 'text-generation' AND low_confidence = false
  ORDER BY downloads DESC
  LIMIT 20
"
```

Or directly in DuckDB, which reads the parquet over `hf://` and prunes to the columns you name, so metadata-only queries never touch the vectors:

```bash
duckdb -c "
  SELECT id, summary, license, downloads
  FROM 'hf://datasets/davanstrien/search-v3-embeddings/models/part-*.parquet'
  WHERE task = 'text-generation' AND low_confidence = false
  ORDER BY downloads DESC
  LIMIT 20
"
```

The embeddings are in there too (fp16, 1024-d, null for refusal rows) for building your own index or running `array_cosine_similarity` in DuckDB — see the dataset card for the schema and a find-similar example.

## Backend

Default: `https://davanstrien-hub-search-api.hf.space`. Override with `HF_FIND_URL`. `hf find status` reports readiness, indexed counts, embedding model, index revision, and the last data refresh (when the backend reports it; otherwise the index timestamp).

The backend runs on a free-tier Space, so the first request may wait on a cold start: `status` shows it as not ready while the Space boots and hints to retry in ~60s. The daily data refresh can also stall; when the last refresh is more than 7 days old, `hf find status` prints a stale-data warning on stderr, and recent repos may be missing from search results.

## Development

```bash
uv run pytest -q          # offline suite; HTTP client mocked/stubbed
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

CI runs all four on Python 3.10 and 3.13 (`.github/workflows/ci.yml`).

`eval/` holds a small evaluation set for regression triage. `uv run eval/run_eval.py` runs **live HTTP queries** against the backend (unlike the offline `pytest` suite), scoring recall against hand-picked expected ids; see its docstring for what it can and cannot measure. `--verify` checks the expected ids are still present in the index.

`hf-find` depends on `huggingface_hub`'s CLI output sink (`huggingface_hub.cli._output`), a **private API**, for agent detection, `--format`, and stderr styling — the same approach as `hf-ds` / `hf-jobsx`. Loosely pinned (`>=1.20`); pin exactly if the sink API shifts.
