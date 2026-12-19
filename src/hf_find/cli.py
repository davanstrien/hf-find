"""``hf find`` — semantic search over the Hugging Face Hub.

Queries Daniel's Hub semantic-search backend and applies the house
agent-ergonomics contract: stdout is data, stderr is hints; humans get an
aligned table, agents get native-style TSV (JSON via --format json); every
error carries its remedy; hints point at existing commands the caller can run
next (never a pre-fetch).

Agent-mode detection, ``--format`` handling, and stderr styling are borrowed
from ``huggingface_hub``'s own CLI output sink so this reads exactly like the
rest of the ``hf`` CLI. (That sink is a private API — see README for the pin.)
"""

from __future__ import annotations

import datetime
import json
import re
import shutil
import sys
from typing import Annotated, Any, NoReturn

import typer

# Reuse huggingface_hub's own CLI output sink (a private API) so this reads like
# the rest of `hf`: agent-mode auto-detection, `--format`, and stderr styling.
from huggingface_hub.cli._output import OutputFormat, out
from huggingface_hub.utils import tabulate

from . import client
from .client import SearchError

# Rich collapses single newlines, so each line is its own paragraph (blank-line
# separated) to survive help rendering.
_EPILOG = (
    "Examples:\n\n"
    '  hf find datasets "digitized herbarium specimens" -k 5\n\n'
    '  hf find datasets "aerial segmentation" --task image-segmentation --license apache-2.0\n\n'
    '  hf find models "real-time object detection" --license apache-2.0 --max-params 2B\n\n'
    '  hf find models "OCR" --min-downloads 100 --sort-by downloads\n\n'
    "  hf find similar biglam/hmd_newspapers   (auto-detects dataset vs model)\n\n"
    "  hf find trending datasets --format json   (one JSON object for scripts)\n\n"
    "Filters (datasets, models and similar): --task, --license, --language, --created-since, "
    "--modified-since, --min-likes, --min-downloads; models also take --min-params/--max-params "
    "(2B / 500M) and --no-quantized; trending takes --min-likes/--min-downloads. "
    "Re-rank with --sort-by similarity|likes|downloads|trending|updated.\n\n"
    "Output: a table in a terminal; TSV when an agent is detected; --format json for a "
    "structured object; --format quiet for bare ids. Data on stdout, hints on stderr."
)

app = typer.Typer(
    name="find",
    help="Semantic search over the Hugging Face Hub (datasets & models).",
    epilog=_EPILOG,
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def _root() -> None:
    """Semantic search over the Hugging Face Hub (datasets & models)."""


FormatOpt = Annotated[
    OutputFormat,
    typer.Option(
        "--format",
        help=(
            "Output format. Default: human table in a terminal, TSV when an agent is detected. "
            "Use 'json' for one structured object, 'quiet' for bare ids. Data on stdout, hints on stderr."
        ),
    ),
]

# Metadata filters — exact-match on the card fields, shared across commands.
TaskOpt = Annotated[
    str | None,
    typer.Option("--task", help="Filter by task/pipeline tag (exact match, e.g. text-generation)."),
]
LicenseOpt = Annotated[
    str | None,
    typer.Option("--license", help="Filter by license (exact match, e.g. apache-2.0). Case-insensitive."),
]
LanguageOpt = Annotated[
    str | None,
    typer.Option("--language", help="Filter by language tag (exact match, e.g. en). Datasets only in practice."),
]
ModifiedSinceOpt = Annotated[
    str | None,
    typer.Option("--modified-since", help="Only repos modified on/after this ISO date (e.g. 2026-01-01)."),
]
CreatedSinceOpt = Annotated[
    str | None,
    typer.Option("--created-since", help="Only repos created on/after this ISO date (e.g. 2026-01-01)."),
]
SortByOpt = Annotated[
    str | None,
    typer.Option("--sort-by", help="Re-rank results: similarity, likes, downloads, trending, updated, or created."),
]
MinLikesOpt = Annotated[
    int | None,
    typer.Option("--min-likes", help="Only repos with at least this many likes (>= 0)."),
]
MinDownloadsOpt = Annotated[
    int | None,
    typer.Option("--min-downloads", help="Only repos with at least this many downloads (>= 0)."),
]

# The public corpus behind the backend — surfaced as a bulk/offline escape hatch.
_CORPUS_REPO = "davanstrien/search-v3-embeddings"


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def _id_key(kind: str) -> str:
    return "dataset_id" if kind == "datasets" else "model_id"


def _fmt_count(n: int | None) -> str:
    """Human-friendly integer (12 400 -> '12.4k')."""
    if n is None:
        return "-"
    if n < 1000:
        return str(n)
    for div, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "k")):
        if n >= div:
            return f"{n / div:.1f}{suffix}"
    return str(n)


def _fmt_meta(value: str | None) -> str:
    """First value of a comma-joined card field, with a count of any extras.

    `task` and `language` are multi-value in the source cards ('image-segmentation,
    object-detection'); the human table has no room for the full list, so show the
    first and flag the rest. Agent TSV gets the raw value instead.
    """
    if not value:
        return "-"
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        return "-"
    return parts[0] if len(parts) == 1 else f"{parts[0]}+{len(parts) - 1}"


def _human_table(items: list[dict[str, Any]], kind: str) -> str:
    id_key = _id_key(kind)
    is_models = kind == "models"

    # Fixed (non-summary) columns, formatted up front. LICENSE and TASK earn
    # their width: they are the two fields callers most often need a second
    # command to recover, and they name the filters that narrow the search.
    headers = ["ID", "SIM", "LIKES", "DLOADS"]
    if is_models:
        headers.append("PARAMS")
    headers += ["LICENSE", "TASK", "SUMMARY"]

    fixed_rows: list[list[str]] = []
    summaries: list[str] = []
    for it in items:
        row = [
            str(it.get(id_key, "")),
            f"{it.get('similarity', 0.0) * 100:.1f}%",
            _fmt_count(it.get("likes")),
            _fmt_count(it.get("downloads")),
        ]
        if is_models:
            row.append(_fmt_count(it.get("param_count")))
        row += [_fmt_meta(it.get("license")), _fmt_meta(it.get("task"))]
        fixed_rows.append(row)
        summaries.append(" ".join((it.get("summary") or "").split()))

    # Budget the summary column against the terminal width.
    term_width = shutil.get_terminal_size((100, 20)).columns
    fixed_widths = [max(len(h), *(len(r[i]) for r in fixed_rows)) for i, h in enumerate(headers[:-1])]
    gaps = len(headers) - 1  # tabulate joins columns with single spaces
    summary_budget = max(24, term_width - sum(fixed_widths) - gaps)

    rows: list[list[str | int]] = [
        [*fixed, _truncate(summary, summary_budget)] for fixed, summary in zip(fixed_rows, summaries, strict=True)
    ]
    aligns = {"SIM": "right", "LIKES": "right", "DLOADS": "right", "PARAMS": "right"}
    return tabulate(rows, headers=headers, alignments=aligns)


def _truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return text[: width - 1].rstrip() + "…"


def _agent_headers(kind: str) -> list[str]:
    """Column order for agent TSV: id, similarity, counts, [params,] meta, summary last.

    Summary goes last because it is free text; the raw API field names are used
    (matching the JSON payload) and floats/ints are emitted unrounded for agents.
    `license`, `task`, and `created_at` ride in the result row because an agent
    otherwise has to spend a `hf models info` call per candidate to check
    permissions or true release age (`last_modified` also rides in `--format json`).
    """
    headers = [_id_key(kind), "similarity", "likes", "downloads"]
    if kind == "models":
        headers.append("param_count")
    headers += ["license", "task", "created_at", "summary"]
    return headers


def _emit(items: list[dict[str, Any]], kind: str, **envelope: Any) -> None:
    """Write results to stdout in the resolved output mode.

    Mirrors native `hf`: agents get TSV rows (the default when auto-detected),
    `--format json` gets one structured object, humans get an aligned table.
    """
    match out.mode:
        case OutputFormat.human:
            if not items:
                print("No results found.")
            else:
                print(_human_table(items, kind))
        case OutputFormat.json:
            print(json.dumps({**envelope, "type": kind, "count": len(items), "results": items}))
        case OutputFormat.quiet:
            for it in items:
                print(it.get(_id_key(kind), ""))
        case _:  # agent (and any other non-human mode): native TSV, no truncation
            out.table(items, headers=_agent_headers(kind))
    # Flush so result rows always precede the stderr hints that follow, even
    # when a caller merges the two streams (`2>&1`).
    sys.stdout.flush()


def _hint(message: str) -> None:
    """Emit a stderr hint only in human/agent modes.

    `json` and `quiet` are machine formats: keep stderr empty so a `2>&1` capture
    still parses. This matches `quiet`'s native behavior and overrides the sink,
    which otherwise keeps hints in `json` mode.
    """
    if out.mode in (OutputFormat.human, OutputFormat.agent):
        out.hint(message)


def _fail(err: SearchError) -> NoReturn:
    out.error(err.message)
    if err.remedy:
        _hint(err.remedy)
    raise typer.Exit(1)


# --------------------------------------------------------------------------- #
# input validation (client-side; never surface the backend's raw 422)
# --------------------------------------------------------------------------- #
def _validate_query(query: str) -> None:
    if not query.strip():
        _fail(SearchError("query is empty", 'provide search text, e.g. hf find datasets "OCR datasets"'))


# The backend caps k at 100; catching it here keeps the promise that invalid
# input fails fast client-side with a remedy, never a raw backend rejection.
_MAX_K = 100


def _validate_k(k: int, flag: str = "-k") -> None:
    if not 1 <= k <= _MAX_K:
        _fail(SearchError(f"{flag} must be between 1 and {_MAX_K} (got {k})", f"pass a count in range, e.g. {flag} 10"))


_VALID_SORT_BY = ("similarity", "likes", "downloads", "trending", "updated", "created")


def _validate_sort_by(sort_by: str | None) -> str | None:
    """Normalize --sort-by to lowercase and fail fast on unsupported values."""
    if sort_by is None:
        return None
    normalized = sort_by.strip().lower()
    if normalized not in _VALID_SORT_BY:
        _fail(
            SearchError(
                f"--sort-by: '{sort_by}' is not a supported sort",
                f"use one of: {', '.join(_VALID_SORT_BY)} (e.g. --sort-by downloads)",
            )
        )
    return normalized


def _validate_min(value: int | None, flag: str) -> None:
    """Reject negative quality floors before the backend turns them into a 422."""
    if value is not None and value < 0:
        _fail(SearchError(f"{flag} must be >= 0 (got {value})", f"pass a non-negative count, e.g. {flag} 100"))


def _normalize_license(license: str | None) -> str | None:
    """Normalize --license to the lowercase slug the index stores (apache-2.0)."""
    if license is None:
        return None
    return license.strip().lower() or None


def _parse_iso_date(value: Any) -> datetime.date | None:
    """Best-effort ISO-8601 date or datetime prefix -> date; None if unusable."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return datetime.date.fromisoformat(text)
    except ValueError:
        pass
    try:
        return datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


_WEEK_DATE_RE = re.compile(r"^\d{4}-?W\d{2}")
_DATE_ONLY_RE = re.compile(r"^(?:\d{4}-\d{2}-\d{2}|\d{8})$")


def _invalid_iso_date(value: str, flag: str) -> NoReturn:
    _fail(
        SearchError(
            f"{flag}: '{value}' is not an ISO date",
            f"use an ISO date, e.g. {flag} 2026-01-01",
        )
    )


def _validate_iso_date(value: str | None, flag: str) -> str | None:
    """Normalize an ISO date option to canonical UTC ISO; the backend compares lexically.

    The backend checks ``<col> >= ?`` against UTC stamps of the form
    ``YYYY-MM-DDTHH:MM:SSZ``, so compact dates (``20260101``) and offset datetimes
    must be canonicalized before they are forwarded.
    """
    if value is None:
        return None
    text = value.strip()
    if _WEEK_DATE_RE.match(text):
        _fail(
            SearchError(
                f"{flag}: '{value}' is an ISO week date, which is not supported",
                f"use a calendar date, e.g. {flag} 2026-01-01",
            )
        )
    if _DATE_ONLY_RE.match(text):
        try:
            if len(text) == 8:
                parsed_date = datetime.date(int(text[:4]), int(text[4:6]), int(text[6:]))
            else:
                parsed_date = datetime.date.fromisoformat(text)
        except ValueError:
            _invalid_iso_date(value, flag)
        return parsed_date.isoformat()
    iso = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed_dt = datetime.datetime.fromisoformat(iso)
    except ValueError:
        _invalid_iso_date(value, flag)
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=datetime.timezone.utc)
    else:
        parsed_dt = parsed_dt.astimezone(datetime.timezone.utc)
    return parsed_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _validate_modified_since(value: str | None) -> str | None:
    return _validate_iso_date(value, "--modified-since")


def _validate_created_since(value: str | None) -> str | None:
    return _validate_iso_date(value, "--created-since")


_SIZE_FACTORS = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000, "t": 1_000_000_000_000}


def _parse_count(value: str | None, flag: str) -> int | None:
    """Parse an int with an optional K/M/B/T suffix: '2B' -> 2_000_000_000.

    Plain ints ('2000000000'), decimals with a suffix ('1.5B'), and grouping
    separators ('1_000', '1,000') all work. Invalid input fails cleanly.
    """
    if value is None:
        return None
    s = value.strip().replace("_", "").replace(",", "")
    mult = 1
    if s and s[-1].lower() in _SIZE_FACTORS:
        mult = _SIZE_FACTORS[s[-1].lower()]
        s = s[:-1]
    try:
        n = int(float(s) * mult)
    except ValueError:
        _fail(SearchError(f"{flag}: '{value}' is not a valid size", f"use an int or a K/M/B suffix, e.g. {flag} 2B"))
    if n < 0:
        _fail(SearchError(f"{flag} must be >= 0 (got {value})", f"use a non-negative size, e.g. {flag} 500M"))
    return n


# --------------------------------------------------------------------------- #
# chained-discovery hints (stderr; point at existing commands, never pre-fetch)
# --------------------------------------------------------------------------- #
def _card_cmd(kind: str, repo_id: str) -> str:
    return f"hf {'datasets' if kind == 'datasets' else 'models'} card {repo_id}"


def _escape_hatch_hint(kind: str) -> None:
    """Point at the public corpus for bulk/offline work the API isn't shaped for.

    Two stderr lines (human/agent only): the repo, plus a one-line DuckDB example
    over its parquet. Filtering/aggregating the whole Hub is a query, not N API calls.
    """
    cfg = "datasets" if kind == "datasets" else "models"
    _hint(f"bulk/offline? the full corpus is public: hf://datasets/{_CORPUS_REPO}")
    _hint(f"  e.g. duckdb -c \"SELECT id, summary FROM 'hf://datasets/{_CORPUS_REPO}/{cfg}/part-*.parquet' LIMIT 10\"")


# Below this cosine the result set is topically unrelated rather than merely
# imperfect: "iSAID aerial" peaks at 0.66 and returns aircraft-CFD datasets.
_WEAK_SIM = 0.70

# Age threshold (days) for nudging model searches toward recency filters.
_MODEL_RECENCY_DAYS = 365

# Bulk `-k` threshold for showing the offline DuckDB escape hatch on strong matches.
_BULK_K_THRESHOLD = 50


def _modal(items: list[dict[str, Any]], field: str) -> str | None:
    """Most common single value of a card field across a result set."""
    counts: dict[str, int] = {}
    for it in items:
        for part in (it.get(field) or "").split(","):
            part = part.strip()
            if part:
                counts[part] = counts.get(part, 0) + 1
    return max(counts, key=lambda key: counts[key]) if counts else None


def _narrow_hint(items: list[dict[str, Any]], used_filters: bool) -> None:
    """Name the filters, in the data path, as a runnable command.

    Top-level ``--help`` is the only place these flags were documented, and an
    agent does not read it unless told to — so an unfiltered search advertises
    the narrowing it could have done, built from values actually present in the
    results. Same contract as the other hints: a next command, never a pre-fetch.
    """
    if used_filters:
        return
    parts = []
    if (task := _modal(items, "task")) is not None:
        parts.append(f"--task {task}")
    if (license_ := _modal(items, "license")) is not None:
        parts.append(f"--license {license_}")
    parts.append("--min-downloads 100")
    _hint(f"narrow: {' '.join(parts)}")


def _recency_hint(
    items: list[dict[str, Any]],
    kind: str,
    *,
    sort_by: str | None = None,
    modified_after: str | None = None,
    created_after: str | None = None,
) -> None:
    """Nudge model searches toward recency when results or sort order skew old.

    Only applies to models (classic datasets are not stale). Fires when the
    caller sorted by cumulative popularity (`downloads`/`likes`) or when at
    least half of dated results were created over a year ago (falling back to
    `last_modified` if an older backend omits `created_at`) — unless the caller
    already asked for recency (`--created-since`, `--modified-since`,
    `--sort-by trending`/`created`/`updated`).
    """
    if (
        kind != "models"
        or created_after is not None
        or modified_after is not None
        or sort_by in ("trending", "created", "updated")
    ):
        return
    cutoff = datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=_MODEL_RECENCY_DAYS)
    popularity_sort = sort_by in ("downloads", "likes")
    dated = [d for it in items if (d := _parse_iso_date(it.get("created_at") or it.get("last_modified"))) is not None]
    mostly_old = bool(dated) and sum(1 for d in dated if d < cutoff) * 2 >= len(dated)
    if popularity_sort or mostly_old:
        _hint(f"recent models? try --created-since {cutoff.isoformat()} (past year) or --sort-by trending")


def _search_hints(
    items: list[dict[str, Any]],
    kind: str,
    *,
    used_filters: bool = False,
    requested: int | None = None,
    sort_by: str | None = None,
    modified_after: str | None = None,
    created_after: str | None = None,
) -> None:
    if not items:
        _hint("no matches — try broader terms or drop --min-likes/--min-downloads filters")
        _escape_hatch_hint(kind)
        return
    top = items[0].get(_id_key(kind), "")
    # Re-ranking (--sort-by likes/downloads/...) can put a lower-similarity hit
    # first even when another result matches strongly, so judge the whole set.
    max_sim = max((it.get("similarity") or 0.0) for it in items)
    weak = max_sim < _WEAK_SIM
    if weak:
        _hint(
            "low similarity — nothing in the index closely matches these terms; "
            f'for an exact repo name try: hf {kind} ls --search "<name>"'
        )
    if requested is not None and len(items) < requested:
        _hint(
            f"returned {len(items)} of {requested} — filters and near-duplicate collapse "
            "both shrink a result set; widen the filters or raise -k"
        )
    _hint(f"explore: hf find similar {top}")
    _hint(f"view: {_card_cmd(kind, top)}")
    # A narrowing hint built from a weak result set points further into the wrong
    # neighbourhood ("iSAID" -> --task tabular-classification), so skip it there.
    if not weak:
        _narrow_hint(items, used_filters)
        _recency_hint(
            items,
            kind,
            sort_by=sort_by,
            modified_after=modified_after,
            created_after=created_after,
        )
    # The bulk/offline pointer is static and repeats on every search; only spend
    # the two lines when the caller looks like they need it.
    if weak or (requested is not None and requested >= _BULK_K_THRESHOLD):
        _escape_hatch_hint(kind)


def _similar_hints(items: list[dict[str, Any]], kind: str) -> None:
    if not items:
        return
    top = items[0].get(_id_key(kind), "")
    noun = "datasets" if kind == "datasets" else "models"
    _hint(f'search by text: hf find {noun} "<terms>"')
    _hint(f"view: {_card_cmd(kind, top)}")


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
@app.command()
def datasets(
    query: Annotated[str, typer.Argument(help="Free-text query.")],
    k: Annotated[int, typer.Option("-k", "--k", help="Number of results (1-100).")] = 10,
    sort_by: SortByOpt = None,
    min_likes: MinLikesOpt = None,
    min_downloads: MinDownloadsOpt = None,
    task: TaskOpt = None,
    license: LicenseOpt = None,
    language: LanguageOpt = None,
    modified_since: ModifiedSinceOpt = None,
    created_since: CreatedSinceOpt = None,
    format: FormatOpt = OutputFormat.auto,
) -> None:
    """Semantic search over datasets."""
    out.set_mode(format)
    _validate_query(query)
    _validate_k(k)
    sort_by = _validate_sort_by(sort_by)
    _validate_min(min_likes, "--min-likes")
    _validate_min(min_downloads, "--min-downloads")
    license = _normalize_license(license)
    modified_after = _validate_modified_since(modified_since)
    created_after = _validate_created_since(created_since)
    try:
        items = client.search(
            "datasets",
            query,
            k=k,
            sort_by=sort_by,
            min_likes=min_likes,
            min_downloads=min_downloads,
            task=task,
            license=license,
            language=language,
            modified_after=modified_after,
            created_after=created_after,
        )
    except SearchError as e:
        _fail(e)
    _emit(items, "datasets", query=query)
    used = any(
        f is not None
        for f in (sort_by, min_likes, min_downloads, task, license, language, modified_after, created_after)
    )
    _search_hints(
        items,
        "datasets",
        used_filters=used,
        requested=k,
        sort_by=sort_by,
        modified_after=modified_after,
        created_after=created_after,
    )


@app.command()
def models(
    query: Annotated[str, typer.Argument(help="Free-text query.")],
    k: Annotated[int, typer.Option("-k", "--k", help="Number of results (1-100).")] = 10,
    sort_by: SortByOpt = None,
    min_likes: MinLikesOpt = None,
    min_downloads: MinDownloadsOpt = None,
    min_params: Annotated[
        str | None, typer.Option("--min-params", help="Minimum params, e.g. 100M, 1.5B, or 2000000000.")
    ] = None,
    max_params: Annotated[
        str | None, typer.Option("--max-params", help="Maximum params, e.g. 2B, 500M, or 2000000000.")
    ] = None,
    task: TaskOpt = None,
    license: LicenseOpt = None,
    language: LanguageOpt = None,
    modified_since: ModifiedSinceOpt = None,
    created_since: CreatedSinceOpt = None,
    no_quantized: Annotated[
        bool,
        typer.Option(
            "--no-quantized",
            help="Exclude quantized mirrors (GGUF/MLX/AWQ/GPTQ/FP8); fine-tunes stay included.",
        ),
    ] = False,
    format: FormatOpt = OutputFormat.auto,
) -> None:
    """Semantic search over models."""
    out.set_mode(format)
    _validate_query(query)
    _validate_k(k)
    sort_by = _validate_sort_by(sort_by)
    _validate_min(min_likes, "--min-likes")
    _validate_min(min_downloads, "--min-downloads")
    license = _normalize_license(license)
    modified_after = _validate_modified_since(modified_since)
    created_after = _validate_created_since(created_since)
    min_pc = _parse_count(min_params, "--min-params")
    max_pc = _parse_count(max_params, "--max-params")
    if min_pc is not None and max_pc is not None and min_pc > max_pc:
        _fail(
            SearchError(
                f"--min-params ({min_params}) is greater than --max-params ({max_params})",
                "swap the bounds or drop one, e.g. --min-params 100M --max-params 2B",
            )
        )
    try:
        items = client.search(
            "models",
            query,
            k=k,
            sort_by=sort_by,
            min_likes=min_likes,
            min_downloads=min_downloads,
            min_param_count=min_pc,
            max_param_count=max_pc,
            task=task,
            license=license,
            language=language,
            modified_after=modified_after,
            created_after=created_after,
            exclude_quantized=no_quantized,
        )
    except SearchError as e:
        _fail(e)
    _emit(items, "models", query=query)
    used = no_quantized or any(
        f is not None
        for f in (
            sort_by,
            min_likes,
            min_downloads,
            min_pc,
            max_pc,
            task,
            license,
            language,
            modified_after,
            created_after,
        )
    )
    _search_hints(
        items,
        "models",
        used_filters=used,
        requested=k,
        sort_by=sort_by,
        modified_after=modified_after,
        created_after=created_after,
    )


@app.command()
def similar(
    repo_id: Annotated[str, typer.Argument(help="Dataset or model id, e.g. 'org/name'.")],
    type: Annotated[str | None, typer.Option("--type", help="'dataset' or 'model'. Default: auto-detect.")] = None,
    k: Annotated[int, typer.Option("-k", "--k", help="Number of results (1-100).")] = 10,
    sort_by: SortByOpt = None,
    min_likes: MinLikesOpt = None,
    min_downloads: MinDownloadsOpt = None,
    task: TaskOpt = None,
    license: LicenseOpt = None,
    language: LanguageOpt = None,
    modified_since: ModifiedSinceOpt = None,
    created_since: CreatedSinceOpt = None,
    format: FormatOpt = OutputFormat.auto,
) -> None:
    """Find datasets or models similar to a given repo (auto-detects the type)."""
    out.set_mode(format)
    _validate_k(k)
    sort_by = _validate_sort_by(sort_by)
    _validate_min(min_likes, "--min-likes")
    _validate_min(min_downloads, "--min-downloads")
    license = _normalize_license(license)
    modified_after = _validate_modified_since(modified_since)
    created_after = _validate_created_since(created_since)

    if type is not None:
        requested = type.strip().lower()
        if requested not in ("dataset", "model"):
            _fail(
                SearchError(
                    f"--type: '{type}' is not a repo type",
                    "use --type dataset or --type model",
                )
            )
        order = ["datasets"] if requested == "dataset" else ["models"]
    else:
        # One /lookup call resolves the type instead of probing both routes. If
        # the route is absent (older backend), fall back to the try-both probe.
        try:
            resolved = client.lookup(repo_id)
        except SearchError as e:
            _fail(e)  # genuine not-in-index (not_found) or connectivity — surface it
        if resolved == "dataset":
            order = ["datasets"]
        elif resolved == "model":
            order = ["models"]
        else:
            order = ["datasets", "models"]

    last: SearchError | None = None
    for kind in order:
        try:
            items = client.similarity(
                kind,
                repo_id,
                k=k,
                sort_by=sort_by,
                min_likes=min_likes,
                min_downloads=min_downloads,
                task=task,
                license=license,
                language=language,
                modified_after=modified_after,
                created_after=created_after,
            )
            _emit(items, kind, repo_id=repo_id)
            _similar_hints(items, kind)
            return
        except SearchError as e:
            last = e
            if not e.not_found:
                _fail(e)  # connectivity/5xx — don't mask it as "wrong type"
            # else: a clean 404, try the next kind
    _fail(
        SearchError(
            f"'{repo_id}' not found as a {' or '.join(t.rstrip('s') for t in order)} in the index",
            'check the id, or search for it: hf find datasets "<name>"',
        )
        if last is None or last.not_found
        else last
    )


@app.command()
def trending(
    kind: Annotated[str, typer.Argument(help="'datasets' or 'models'.")] = "datasets",
    # -k is the unified count flag across commands; -n/--limit kept as compat aliases.
    limit: Annotated[int, typer.Option("-k", "--limit", "-n", help="Number of results (1-100).")] = 10,
    min_likes: MinLikesOpt = None,
    min_downloads: MinDownloadsOpt = None,
    format: FormatOpt = OutputFormat.auto,
) -> None:
    """Show trending datasets or models."""
    out.set_mode(format)
    if kind not in ("datasets", "models"):
        _fail(SearchError(f"unknown kind '{kind}'", "use 'datasets' or 'models': hf find trending datasets"))
    _validate_k(limit)
    _validate_min(min_likes, "--min-likes")
    _validate_min(min_downloads, "--min-downloads")
    try:
        items = client.trending(kind, limit=limit, min_likes=min_likes, min_downloads=min_downloads)
    except SearchError as e:
        _fail(e)
    _emit(items, kind)
    if items:
        _hint(f"explore: hf find similar {items[0].get(_id_key(kind), '')}")
    else:
        _hint("nothing trending in the index — it may be stale; check: hf find status")
        _hint(f"or see live Hub trending: hf {kind} ls --sort trending_score")


# Days after which the index's own refresh stamp counts as stale.
_STALE_AFTER_DAYS = 7


def _status_hints(info: dict[str, Any]) -> None:
    """Warn (stderr, human/agent only) when the backend or its data looks stale."""
    if not info.get("ready"):
        _hint("index not ready — the Space may be booting; retry in ~60s")
    refreshed = _parse_iso_date(info.get("last_refresh_date"))
    if refreshed is None:
        refreshed = _parse_iso_date(info.get("index_last_modified"))
    if refreshed is None:
        return
    age_days = (datetime.datetime.now(datetime.timezone.utc).date() - refreshed).days
    if age_days > _STALE_AFTER_DAYS:
        _hint(
            f"data is {age_days} days old (last refresh {refreshed.isoformat()}) — "
            "the daily refresh may have stalled; recent repos may be missing"
        )


@app.command()
def status(format: FormatOpt = OutputFormat.auto) -> None:
    """Check backend health and index freshness (wraps /health)."""
    out.set_mode(format)
    try:
        info = client.health()
    except SearchError as e:
        _fail(e)

    info["backend_url"] = client.base_url()
    match out.mode:
        case OutputFormat.human:
            counts = info.get("counts", {})
            ready = "ready" if info.get("ready") else "NOT ready"
            print(f"backend: {client.base_url()}  [{ready}]")
            print(f"  datasets indexed: {_fmt_count(counts.get('dataset_cards'))}")
            print(f"  models indexed:   {_fmt_count(counts.get('model_cards'))}")
            print(f"  embedding model:  {info.get('embedding_model')} (dim {info.get('dim')})")
            print(f"  index revision:   {info.get('index_revision')} @ {info.get('index_last_modified')}")
            if info.get("last_refresh_date"):
                print(f"  last data refresh: {info.get('last_refresh_date')}")
        case OutputFormat.quiet:
            print("ready" if info.get("ready") else "not-ready")
        case _:
            print(json.dumps(info))
    sys.stdout.flush()
    _status_hints(info)


def main() -> None:
    code = 0
    try:
        app()
    except SystemExit as exc:  # typer/click signal exit via SystemExit
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
    sys.exit(code)


if __name__ == "__main__":
    main()
