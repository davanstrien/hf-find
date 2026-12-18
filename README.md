# hf-find

An [`hf` CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) extension for **semantic search over the Hugging Face Hub** — datasets and models — from your terminal. Search by meaning, not keywords; find similar repos; see what's trending.

It queries a Hub semantic-search backend (embeddings + summaries over ~567k dataset cards and ~688k model cards) and is built to the house **agent-ergonomics contract**: stdout is data (TSV for agents, like native `hf`; JSON via `--format json`), stderr is hints, and every error carries its remedy.

## Install

```bash
hf extensions install davanstrien/hf-find
hf find --help
```

Uninstall: `hf extensions remove find`.

## Usage

```
hf find datasets "medieval manuscripts"        # semantic dataset search
hf find models   "OCR" --min-params 100000000  # model search + param filter
hf find similar  <repo_id>                      # similar repos (auto-detects type)
hf find trending [datasets|models]              # what's trending
hf find status                                  # backend health + index freshness
```

Common options: `-k N` (results, 1–100 — the backend caps at 100; `trending` also accepts `-k`, with `-n`/`--limit` as aliases), `--sort-by similarity|likes|downloads|trending|updated` (default `similarity`), `--min-likes`, `--min-downloads`; models also take `--min-params` / `--max-params`, which accept size suffixes (`2B`, `500M`, `1.5B`) or plain ints. `similar` takes `--type dataset|model` to skip auto-detection (otherwise it resolves the type in one `/lookup` call) and accepts the same `--sort-by`, `--min-likes` / `--min-downloads` and metadata filters; `trending` accepts `--min-likes` / `--min-downloads`. Invalid input (empty query, `-k 0`, `-k 200`, `--sort-by bogus`, `similar --type bogus`, negative `--min-likes`/`--min-downloads`, `--min-params` greater than `--max-params`, a non-ISO `--modified-since`, an unparseable size) fails fast client-side with a one-line remedy — never a raw backend error.

**Metadata filters** (on `datasets`, `models`, and `similar`): `--task` (exact tag, e.g. `text-generation`), `--license` (case-insensitive, e.g. `apache-2.0` or `Apache-2.0`), `--language` (e.g. `en` — datasets only in practice; model cards rarely set it), and `--modified-since` (ISO date or datetime, e.g. `2026-01-01`). All are exact-match and combine with the semantic query:

```bash
hf find models "OCR" --task image-text-to-text --license apache-2.0
hf find datasets "speech" --language en --modified-since 2026-01-01
hf find models "OCR" --license Apache-2.0 --min-downloads 100 --sort-by downloads
```

### `hf find datasets "medieval manuscripts" -k 2`

```
ID                                            SIM LIKES DLOADS LICENSE      TASK                 SUMMARY
------------------------------------------- ----- ----- ------ ------------ -------------------- ------------------------
Vault-of-History/Medival_Manuscripts        82.7%     0     29 cc-by-nc-4.0 text-classification  This English, Latin, an…
biglam/icdar2021-historical-document-dating 82.4%     1      2 cc-by-4.0    image-classification This dataset contains 1…
```

(The summary column is truncated to fit the terminal width; likes/downloads are compacted, e.g. `22.2k`. Multi-value `license`/`task` fields show the first value plus a count of the rest, e.g. `image-segmentation+1`.)

### `hf find models "OCR" --min-params 100000000 -k 3`

```
ID                      SIM LIKES DLOADS PARAMS LICENSE    TASK                 SUMMARY
--------------------- ----- ----- ------ ------ ---------- -------------------- ------------------------------
PleIAs/OCRerrcr       72.1%    15      3 434.0M apache-2.0 token-classification OCRerrcr is a DeBERTa-v2-base…
specsGuy/Deepseek-ocr 67.7%     0      4   3.3B mit        image-text-to-text   DeepSeek-OCR is a multilingua…
MdMonsur/dots.ocr-1.5 68.4%     0      0   3.0B mit        image-text-to-text   dots.ocr-1.5 is a 3B-paramete…
```

### `hf find similar wjbmattingly/medieval-letters-htr-synthetic -k 3` (type auto-detected)

```
ID                                            SIM LIKES DLOADS LICENSE   TASK                 SUMMARY
------------------------------------------- ----- ----- ------ --------- -------------------- ------------------------
biglam/icdar2021-historical-document-dating 88.2%     1      2 cc-by-4.0 image-classification This dataset contains 1…
dh-unibe/image-text_bullinger-autoren       87.3%     0    142 mit       -                    This dataset contains 8…
samaritan-ai/samaritan_hebrew_LightOnOcr    87.2%     0     34 cc-by-4.0 image-to-text        This dataset contains 4…
```

## Agent mode

When a coding agent is driving (detected via `CLAUDECODE`, `CODEX_SANDBOX`, `AI_AGENT`, … — reused from `huggingface_hub`'s own agent detection), output switches automatically, mirroring native `hf`: **TSV rows on stdout**, hints on stderr. Force it with `--format agent`; force human output with `--format human`.

TSV columns are `id`, `similarity` (raw float), `likes`, `downloads`, [`param_count` for models,] `license`, `task`, and `summary` last (free text; tabs/newlines escaped, so it parses as a clean table):

```bash
$ AI_AGENT=1 hf find models "OCR" -k 2   # stdout (tab-separated):
model_id	similarity	likes	downloads	param_count	license	task	summary
PleIAs/OCRerrcr	0.7209532856941223	15	3	434014210	apache-2.0	token-classification	OCRerrcr is a DeBERTa-v2-based token classification model for English, French, and German …
Fondelton/Richardson	0.6932852864265442	0	0	0	cc0-1.0	None	This English OCR model is a fine-tune of DeepSeek-OCR …
```

(Missing card fields render as `None` in TSV, matching native `hf` agent tables.)

For a structured payload instead, pass **`--format json`** — one object per invocation:

```bash
$ hf find datasets "medieval manuscripts" -k 2 --format json   # stdout:
{"query": "medieval manuscripts", "type": "datasets", "count": 2, "results": [{"dataset_id": "Vault-of-History/Medival_Manuscripts", "similarity": 0.8268911838531494, "summary": "This English, Latin, and Greek text-classification dataset archives medieval manuscript records ...", "likes": 0, "downloads": 29, "task": "text-classification", "license": "cc-by-nc-4.0", "language": "en, la, el", "last_modified": "2026-08-13T07:55:01Z"}, {"dataset_id": "biglam/icdar2021-historical-document-dating", "similarity": 0.824470043182373, "summary": "This dataset contains 13,810 medieval manuscript page images ...", "likes": 1, "downloads": 2, "task": "image-classification", "license": "cc-by-4.0", "language": null, "last_modified": "2026-08-03T16:58:54Z"}]}
```

The JSON object carries `{query, type, count, results[]}`; each result has `similarity`, `summary`, `likes`, `downloads`, `license`, `task` (and `param_count` for models). `similar` swaps `query` for `repo_id`; `trending` and `status` return their own shapes (`status` is a single object, so it emits JSON in both agent and json modes).

Hints go to **stderr** in `human` and `agent` modes:

```
Hint: explore: hf find similar wjbmattingly/medieval-letters-htr-synthetic
Hint: view: hf datasets card wjbmattingly/medieval-letters-htr-synthetic
```

**`--format json` and `--format quiet` keep stderr empty**, so a combined `2>&1` capture still parses cleanly — no need to remember `2>/dev/null`. (The two chatty modes, `human` and `agent`, are the ones a person or an agent reads interactively; the two machine formats stay silent.)

### Chained-discovery hints

Hints go to stderr and point at **existing commands** the caller can run next — never a pre-fetched extra API call:

- after `datasets`/`models` → `explore: hf find similar <top-id>` and `view: hf datasets card <id>`, plus a `narrow: --task … --license … --min-downloads 100` hint built from the result set when no filter was used and the matches are strong
- when the top similarity is below `0.70` → a low-similarity warning (and the `narrow:` hint is suppressed, because narrowing a bad result set points further into the wrong neighbourhood)
- when fewer than `-k` results come back → a short-result-set warning (filters and near-duplicate collapse both shrink result sets)
- the bulk/offline DuckDB pointer below is only shown for weak matches or bulk searches (`-k >= 20`), so an ordinary search stays at a few lines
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

The CLI is built for interactive, per-query lookups. When you want the *whole* corpus — filtering or aggregating across the Hub, joining against your own data, or working offline — go straight to the public dataset the backend is built from, [`davanstrien/search-v3-embeddings`](https://huggingface.co/datasets/davanstrien/search-v3-embeddings): one-sentence summaries, embeddings, and card metadata for ~567k datasets and ~688k models. On a weak match or a bulk search (`-k >= 20`), the CLI prints this as a stderr hint.

DuckDB reads it directly over `hf://`, pruning to the columns you name (so metadata-only queries never touch the vectors):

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

Default: `https://davanstrien-hub-search-api.hf.space`. Override with `HF_FIND_URL`.

> The backend is a free-tier Space — it may cold-start (~60s on first hit). `hf find status` shows readiness, counts, and index freshness (`last data refresh` when the backend reports it, otherwise the index timestamp), and warns when the data is more than 7 days old.

## Notes

- Depends on `huggingface_hub`'s CLI output sink (`huggingface_hub.cli._output`), a **private API**, for agent detection and stderr styling — same approach as `hf-ds` / `hf-jobsx`. Loosely pinned (`>=1.20`); pin exactly if the sink API shifts.
- Automated offline test suite (`pytest`, with the HTTP client mocked/stubbed), plus `ruff check`, `ruff format --check`, and `ty check`, run in CI on Python 3.10 and 3.13 (`.github/workflows/ci.yml`).
- `eval/` holds a small evaluation set for regression triage. `uv run eval/run_eval.py` runs live HTTP queries against the backend (unlike the offline `pytest` suite), so it needs a reachable backend — see its docstring for what it can and cannot measure.
