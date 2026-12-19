---
name: hf-find
description: Semantic search over Hugging Face Hub datasets and models via the `hf find` CLI extension. Use when looking for datasets or models by what they are rather than by name — "find aerial segmentation datasets", "a permissively licensed real-time detector", "datasets like X". For an exact repo name, use `hf datasets ls --search` instead.
---

# hf find

`hf find` searches the Hub by meaning, over an index of one-sentence summaries of every dataset
and model card. It complements the built-in `hf datasets ls --search` / `hf models ls --search`,
which match substrings in repo names and miss anything phrased differently.

Pick the right tool:

| Need | Use |
|---|---|
| Concept / description ("aerial segmentation datasets") | `hf find datasets "..."` |
| Exact or partial repo name ("iSAID", "rtdetr") | `hf datasets ls --search` / `hf models ls --search` |
| More like a repo you already have | `hf find similar <repo_id>` |

## Commands

```
hf find datasets QUERY     # semantic search over datasets
hf find models QUERY       # semantic search over models
hf find similar REPO_ID    # repos similar to this one (auto-detects dataset vs model)
hf find trending [datasets|models]
hf find status             # backend health + index freshness
```

`-k N` sets the result count on `datasets`, `models`, `similar`, and `trending` (not `status`),
`1`–`100` (the backend caps at 100); invalid input fails fast client-side with a remedy. `similar`
takes `--type dataset|model` to skip auto-detection.

## Filters — use these, they do most of the work

Available on `datasets`, `models` and `similar`:

- `--task` — pipeline/task tag, e.g. `image-segmentation`, `object-detection`, `text-generation`
- `--license` — e.g. `apache-2.0`, `mit`, `cc-by-4.0` (case-insensitive)
- `--language` — e.g. `en` (also matches ISO-639-3 equivalents)
- `--created-since` — ISO date on original repo creation (`created_at`), e.g. `2026-01-01`
- `--modified-since` — ISO date on last repo commit (`last_modified`, includes README/metadata edits)
- `--min-likes`, `--min-downloads` — quality floor; `--min-downloads 100` cuts most abandoned repos
- `--sort-by likes|downloads|trending|updated|created` — re-rank the matches (default: semantic similarity)

Models also take `--min-params` / `--max-params`, accepting `2B`, `500M` or a plain int, and
`--no-quantized`, which drops quantized mirrors (GGUF/MLX/AWQ/GPTQ/FP8) entirely. Quantized copies
are already demoted by default unless the query asks for GGUF/MLX/etc., and fine-tunes are never
penalized. `trending` takes `--min-likes` / `--min-downloads`.

```bash
hf find datasets "aerial segmentation" --task image-segmentation --min-downloads 100
hf find models "real-time object detection" --license apache-2.0 --max-params 2B
```

Ranking is by semantic similarity alone, so a 0-download mirror can outrank the canonical repo.
When it matters that a result is real and maintained, add `--min-downloads` or `--sort-by
downloads` rather than trusting the default order.

For **models**, both semantic search and `--sort-by downloads` favour older, heavily cited
checkpoints. When picking a base model to fine-tune, check `created_at` and pair with
`--created-since` or `--sort-by trending` (prefer `--created-since` over `--modified-since`:
old checkpoints often have recent `last_modified` dates from README or metadata edits).

For **evaluation splits**, note that `hf find similar <train_ds>` surfaces same-family derivatives
and sibling repackagings — useful for finding more training data or checking provenance, not for
picking an independent OOD eval set. For an independent OOD benchmark, run a separate filtered
`hf find datasets` query (e.g. with `--task text-retrieval` or your target task).

## Reading the output

Each result carries `license`, `task`, and `created_at` alongside the id, similarity, likes,
downloads and a one-sentence summary — so there is no need to call `hf datasets info` /
`hf models info` per candidate just to check a licence or release date (`last_modified` is also
included in `--format json`).

The summary describes the card, not the files. Before committing to a dataset for training,
confirm it actually holds what you need (`hf datasets info <id>`): some repos hold annotations
only, with images hosted elsewhere.

Output adapts to the caller: an aligned table in a terminal, TSV when an agent is detected,
`--format json` for one structured object, `--format quiet` for bare ids. Data goes to stdout,
hints to stderr; `json` and `quiet` keep stderr empty so a `2>&1` capture still parses.

Hints on stderr suggest the next command — a `narrow:` line proposes concrete filters for an
unfiltered search, and a low-similarity warning means nothing in the index really matched.

## Install

```bash
hf extensions install davanstrien/hf-find
```

Installed extensions are not listed in `hf`'s main command tree — check with
`hf extensions list`, not `which hf-find`.
