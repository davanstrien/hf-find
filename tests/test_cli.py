"""Offline CLI tests: rendering modes, filters, validation, hints, and stream order.

The HTTP client is stubbed throughout; one subprocess test drives the real
``hf-find`` entry point against a throwaway localhost server to prove that
stdout rows always reach a merged ``2>&1`` capture before the stderr hints.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from hf_find import cli, client
from hf_find.client import SearchError

BASE = "https://backend.test"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# Every harness var huggingface_hub's agent detection looks at, plus the generic
# ones. The test process itself may run inside an agent, so clear them all.
_AGENT_ENV_VARS = (
    "AI_AGENT",
    "AGENT",
    "ANTIGRAVITY_AGENT",
    "CLAUDECODE",
    "CLAUDE_CODE",
    "CLAUDE_CODE_IS_COWORK",
    "CODEX_SANDBOX",
    "CODEX_CI",
    "CODEX_THREAD_ID",
    "COPILOT_MODEL",
    "CURSOR_AGENT",
    "GEMINI_CLI",
    "OPENCODE_CLIENT",
    "PI_CODING_AGENT",
)

DATASET_ITEMS: list[dict[str, Any]] = [
    {
        "dataset_id": "org/alpha",
        "similarity": 0.82,
        "likes": 1200,
        "downloads": 22_200,
        "license": "apache-2.0",
        "task": "image-segmentation, object-detection",
        "last_modified": "2026-11-01T10:00:00Z",
        "created_at": "2026-10-01T10:00:00Z",
        "summary": "Alpha dataset summary.",
    },
    {
        "dataset_id": "org/beta",
        "similarity": 0.78,
        "likes": 4,
        "downloads": 12,
        "license": "mit",
        "task": "image-segmentation",
        "last_modified": "2026-10-15T08:00:00Z",
        "created_at": "2026-09-15T08:00:00Z",
        "summary": "Beta dataset summary.",
    },
]

MODEL_ITEMS: list[dict[str, Any]] = [
    {
        "model_id": "org/model-a",
        "similarity": 0.72,
        "likes": 15,
        "downloads": 3,
        "param_count": 434_014_210,
        "license": "apache-2.0",
        "task": "image-text-to-text",
        "last_modified": "2026-11-10T12:00:00Z",
        "created_at": "2026-10-10T12:00:00Z",
        "summary": "Model A summary.",
    },
]

FRESH_HEALTH: dict[str, Any] = {
    "ready": True,
    "counts": {"dataset_cards": 567_000, "model_cards": 688_000},
    "embedding_model": "BAAI/bge-m3",
    "dim": 1024,
    "index_revision": "abc123",
    "index_last_modified": "2026-12-18T10:00:00Z",
}


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def utc_today() -> datetime.date:
    """Today's date in UTC — mirrors the staleness math in ``cli._status_hints``."""
    return datetime.datetime.now(datetime.timezone.utc).date()


class Stub:
    """In-memory stand-in for ``hf_find.client`` that records every call."""

    def __init__(self) -> None:
        self.search_items = list(DATASET_ITEMS)
        self.similarity_items = list(DATASET_ITEMS)
        self.trending_items = list(DATASET_ITEMS)
        self.health_info: dict[str, Any] = dict(FRESH_HEALTH, last_refresh_date=utc_today().isoformat())
        self.lookup_result: str | None = "dataset"
        self.search_error: SearchError | None = None
        self.lookup_error: SearchError | None = None
        self.trending_error: SearchError | None = None
        self.health_error: SearchError | None = None
        self.similarity_error: SearchError | None = None
        self.similarity_errors: dict[str, SearchError] = {}
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def search(self, kind: str, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(("search", (kind, query), kwargs))
        if self.search_error is not None:
            raise self.search_error
        return self.search_items

    def similarity(self, kind: str, repo_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(("similarity", (kind, repo_id), kwargs))
        if self.similarity_error is not None:
            raise self.similarity_error
        if kind in self.similarity_errors:
            raise self.similarity_errors[kind]
        return self.similarity_items

    def lookup(self, repo_id: str) -> str | None:
        self.calls.append(("lookup", (repo_id,), {}))
        if self.lookup_error is not None:
            raise self.lookup_error
        return self.lookup_result

    def trending(self, kind: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(("trending", (kind,), kwargs))
        if self.trending_error is not None:
            raise self.trending_error
        return self.trending_items

    def health(self) -> dict[str, Any]:
        self.calls.append(("health", (), {}))
        if self.health_error is not None:
            raise self.health_error
        return dict(self.health_info)

    def calls_to(self, name: str) -> list[tuple[str, tuple[Any, ...], dict[str, Any]]]:
        return [call for call in self.calls if call[0] == name]


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _AGENT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_FIND_URL", BASE)
    monkeypatch.setattr(cli.shutil, "get_terminal_size", lambda fallback=(100, 20): os.terminal_size((160, 24)))


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> Stub:
    fake = Stub()
    for name in ("search", "similarity", "lookup", "trending", "health"):
        monkeypatch.setattr(client, name, getattr(fake, name))
    return fake


def run(*args: str):
    return CliRunner().invoke(cli.app, list(args))


# --------------------------------------------------------------------------- #
# help / Typer union compatibility
# --------------------------------------------------------------------------- #
def test_help_lists_commands_and_full_sort_by_values() -> None:
    result = run("--help")
    assert result.exit_code == 0
    text = strip_ansi(result.stdout)
    for command in ("datasets", "models", "similar", "trending", "status"):
        assert command in text
    assert "similarity|likes|downloads|trending|updated" in text


@pytest.mark.parametrize("command", ["datasets", "models", "similar", "trending", "status"])
def test_subcommand_help_resolves_optional_annotations(command: str) -> None:
    result = run(command, "--help")
    assert result.exit_code == 0
    assert command in strip_ansi(result.stdout)


def test_similar_and_trending_help_expose_new_filters() -> None:
    similar_help = strip_ansi(run("similar", "--help").stdout)
    for flag in ("--type", "--sort-by", "--min-likes", "--min-downloads", "--task", "--license"):
        assert flag in similar_help
    trending_help = strip_ansi(run("trending", "--help").stdout)
    for flag in ("--min-likes", "--min-downloads", "-k"):
        assert flag in trending_help


# --------------------------------------------------------------------------- #
# output modes and columns
# --------------------------------------------------------------------------- #
def test_datasets_human_table_has_license_task_and_multi_value_marker(stub: Stub) -> None:
    result = run("datasets", "medieval manuscripts", "--format", "human")
    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    for header in ("ID", "SIM", "LIKES", "DLOADS", "LICENSE", "TASK", "SUMMARY"):
        assert header in lines[0]
    row = lines[2]
    assert "org/alpha" in row
    assert "82.0%" in row
    assert "1.2k" in row
    assert "22.2k" in row
    assert "apache-2.0" in row
    assert "image-segmentation+1" in row
    assert "Alpha dataset summary." in row


def test_models_human_table_has_params_license_task(stub: Stub) -> None:
    stub.search_items = list(MODEL_ITEMS)
    result = run("models", "OCR", "--format", "human")
    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    assert "PARAMS" in lines[0]
    assert "LICENSE" in lines[0]
    assert "TASK" in lines[0]
    row = lines[2]
    assert "org/model-a" in row
    assert "434.0M" in row
    assert "apache-2.0" in row
    assert "image-text-to-text" in row


def test_datasets_agent_tsv_columns_and_raw_meta(stub: Stub) -> None:
    result = run("datasets", "medieval manuscripts", "-k", "2", "--format", "agent")
    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    assert lines[0] == "dataset_id\tsimilarity\tlikes\tdownloads\tlicense\ttask\tcreated_at\tsummary"
    assert lines[1] == (
        "org/alpha\t0.82\t1200\t22200\tapache-2.0\timage-segmentation, object-detection\t"
        "2026-10-01T10:00:00Z\tAlpha dataset summary."
    )
    assert lines[2].startswith("org/beta\t0.78\t4\t12\tmit\timage-segmentation\t2026-09-15T08:00:00Z\t")
    stderr = strip_ansi(result.stderr)
    assert "Hint: explore: hf find similar org/alpha" in stderr
    assert "Hint: view: hf datasets card org/alpha" in stderr


def test_models_agent_tsv_includes_param_count(stub: Stub) -> None:
    stub.search_items = list(MODEL_ITEMS)
    result = run("models", "OCR", "-k", "1", "--format", "agent")
    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    assert lines[0] == "model_id\tsimilarity\tlikes\tdownloads\tparam_count\tlicense\ttask\tcreated_at\tsummary"
    assert lines[1].startswith(
        "org/model-a\t0.72\t15\t3\t434014210\tapache-2.0\timage-text-to-text\t2026-10-10T12:00:00Z\t"
    )


def test_datasets_json_payload_and_empty_stderr(stub: Stub) -> None:
    result = run("datasets", "medieval manuscripts", "--format", "json")
    assert result.exit_code == 0
    assert result.stderr == ""
    payload = json.loads(result.stdout)
    assert payload == {"query": "medieval manuscripts", "type": "datasets", "count": 2, "results": DATASET_ITEMS}


def test_datasets_quiet_and_empty_stderr(stub: Stub) -> None:
    result = run("datasets", "medieval manuscripts", "--format", "quiet")
    assert result.exit_code == 0
    assert result.stdout == "org/alpha\norg/beta\n"
    assert result.stderr == ""


def test_similar_json_uses_repo_id_envelope(stub: Stub) -> None:
    result = run("similar", "org/base", "--type", "dataset", "--format", "json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["repo_id"] == "org/base"
    assert payload["type"] == "datasets"
    assert payload["count"] == 2
    assert result.stderr == ""


def test_trending_json_envelope(stub: Stub) -> None:
    result = run("trending", "models", "--format", "json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload == {"type": "models", "count": 2, "results": DATASET_ITEMS}
    assert result.stderr == ""


@pytest.mark.parametrize("fmt", ["human", "agent", "json", "quiet"])
@pytest.mark.parametrize(
    ("args", "uses_models", "expected_ids"),
    [
        (("datasets", "q"), False, ["org/alpha", "org/beta"]),
        (("models", "q"), True, ["org/model-a"]),
        (("similar", "org/base", "--type", "dataset"), False, ["org/alpha", "org/beta"]),
        (("trending", "datasets", "-k", "2"), False, ["org/alpha", "org/beta"]),
    ],
)
def test_every_command_renders_in_every_format(
    stub: Stub, fmt: str, args: tuple[str, ...], uses_models: bool, expected_ids: list[str]
) -> None:
    if uses_models:
        stub.search_items = list(MODEL_ITEMS)
    result = run(*args, "--format", fmt)
    assert result.exit_code == 0
    if fmt == "json":
        payload = json.loads(result.stdout)
        assert payload["count"] == len(expected_ids)
        assert result.stderr == ""
    elif fmt == "quiet":
        assert result.stdout.splitlines() == expected_ids
        assert result.stderr == ""
    elif fmt == "agent":
        assert result.stdout.splitlines()[1].split("\t")[0] == expected_ids[0]
    else:
        assert all(repo_id in result.stdout for repo_id in expected_ids)


def test_status_renders_in_every_format(stub: Stub) -> None:
    stub.health_info = dict(FRESH_HEALTH, last_refresh_date=utc_today().isoformat())
    for fmt in ("human", "agent", "json"):
        result = run("status", "--format", fmt)
        assert result.exit_code == 0
        if fmt == "human":
            assert "backend: " in result.stdout and "[ready]" in result.stdout
        else:
            assert json.loads(result.stdout)["ready"] is True
        assert result.stderr == ""
    quiet = run("status", "--format", "quiet")
    assert quiet.stdout == "ready\n"
    assert quiet.stderr == ""


def test_auto_mode_detects_agent(monkeypatch: pytest.MonkeyPatch, stub: Stub) -> None:
    monkeypatch.setenv("AI_AGENT", "1")
    result = run("datasets", "medieval manuscripts", "-k", "2")
    assert result.exit_code == 0
    assert result.stdout.splitlines()[0].startswith("dataset_id\tsimilarity\tlikes")
    # Agent mode hints are plain text (no ANSI styling).
    assert result.stderr.startswith("Hint: ")


def test_auto_mode_is_human_without_agent_env(stub: Stub) -> None:
    result = run("datasets", "medieval manuscripts")
    assert result.exit_code == 0
    assert result.stdout.splitlines()[0].startswith("ID ")
    assert "---" in result.stdout.splitlines()[1]


# --------------------------------------------------------------------------- #
# filter forwarding and normalization
# --------------------------------------------------------------------------- #
def test_datasets_forwards_all_filters_and_normalizes(stub: Stub) -> None:
    result = run(
        "datasets",
        "aerial segmentation",
        "-k",
        "3",
        "--sort-by",
        "  UPDATED ",
        "--min-likes",
        "2",
        "--min-downloads",
        "10",
        "--task",
        "image-segmentation",
        "--license",
        " Apache-2.0 ",
        "--language",
        "en",
        "--modified-since",
        "2026-01-01",
        "--format",
        "json",
    )
    assert result.exit_code == 0
    (_, args, kwargs) = stub.calls_to("search")[-1]
    assert args == ("datasets", "aerial segmentation")
    assert kwargs == {
        "k": 3,
        "sort_by": "updated",
        "min_likes": 2,
        "min_downloads": 10,
        "task": "image-segmentation",
        "license": "apache-2.0",
        "language": "en",
        "modified_after": "2026-01-01",
        "created_after": None,
    }


def test_models_forwards_param_bounds_and_normalizes_license(stub: Stub) -> None:
    stub.search_items = list(MODEL_ITEMS)
    result = run(
        "models",
        "OCR",
        "--min-params",
        "100M",
        "--max-params",
        "2B",
        "--license",
        "Apache-2.0",
        "--format",
        "json",
    )
    assert result.exit_code == 0
    (_, args, kwargs) = stub.calls_to("search")[-1]
    assert args == ("models", "OCR")
    assert kwargs["min_param_count"] == 100_000_000
    assert kwargs["max_param_count"] == 2_000_000_000
    assert kwargs["license"] == "apache-2.0"


def test_models_forwards_no_quantized_and_marks_a_filter_used(stub: Stub) -> None:
    stub.search_items = list(MODEL_ITEMS)
    result = run("models", "Qwen3.8", "--no-quantized", "-k", "2", "--format", "agent")
    assert result.exit_code == 0
    (_, args, kwargs) = stub.calls_to("search")[-1]
    assert args == ("models", "Qwen3.8")
    assert kwargs["exclude_quantized"] is True
    # --no-quantized counts as a filter, so the unfiltered-search narrow hint stays suppressed.
    assert "narrow:" not in strip_ansi(result.stderr)


def test_models_defaults_to_not_excluding_quantized(stub: Stub) -> None:
    stub.search_items = list(MODEL_ITEMS)
    result = run("models", "Qwen3.8", "--format", "json")
    assert result.exit_code == 0
    assert stub.calls_to("search")[-1][2]["exclude_quantized"] is False


def test_models_accepts_equal_param_bounds(stub: Stub) -> None:
    stub.search_items = list(MODEL_ITEMS)
    result = run("models", "OCR", "--min-params", "2B", "--max-params", "2000000000", "--format", "json")
    assert result.exit_code == 0


@pytest.mark.parametrize("value", ["similarity", "likes", "downloads", "trending", "updated", "LIKES"])
def test_sort_by_accepts_every_backend_value(stub: Stub, value: str) -> None:
    result = run("datasets", "q", "--sort-by", value, "--format", "json")
    assert result.exit_code == 0
    assert stub.calls_to("search")[-1][2]["sort_by"] == value.strip().lower()


def test_modified_since_accepts_iso_datetime_with_z(stub: Stub) -> None:
    result = run("datasets", "q", "--modified-since", "2026-01-01T12:30:00Z", "--format", "json")
    assert result.exit_code == 0
    assert stub.calls_to("search")[-1][2]["modified_after"] == "2026-01-01T12:30:00Z"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-01-01", "2026-01-01"),
        ("20260101", "2026-01-01"),
        ("2026-01-01T12:00:00", "2026-01-01T12:00:00Z"),
        ("2026-01-01T12:30:00Z", "2026-01-01T12:30:00Z"),
        ("2026-01-01T01:00:00+02:00", "2025-12-31T23:00:00Z"),
    ],
)
def test_modified_since_normalizes_to_canonical_utc_iso(stub: Stub, value: str, expected: str) -> None:
    result = run("datasets", "q", "--modified-since", value, "--format", "json")
    assert result.exit_code == 0
    assert stub.calls_to("search")[-1][2]["modified_after"] == expected


@pytest.mark.parametrize("value", ["2026-W01-1", "2026W011"])
def test_modified_since_rejects_week_dates(stub: Stub, value: str) -> None:
    result = run("datasets", "q", "--modified-since", value)
    assert result.exit_code == 1
    assert result.stdout == ""
    stderr = strip_ansi(result.stderr)
    assert f"Error: --modified-since: '{value}' is an ISO week date, which is not supported" in stderr
    assert "Hint: use a calendar date, e.g. --modified-since 2026-01-01" in stderr
    assert stub.calls == []


def test_similar_forwards_sort_and_floor_filters(stub: Stub) -> None:
    result = run(
        "similar",
        "org/base",
        "--type",
        "dataset",
        "--sort-by",
        "downloads",
        "--min-likes",
        "3",
        "--min-downloads",
        "50",
        "--task",
        "ocr",
        "--license",
        "MIT",
        "--language",
        "en",
        "--modified-since",
        "2026-01-01",
        "--format",
        "json",
    )
    assert result.exit_code == 0
    (_, args, kwargs) = stub.calls_to("similarity")[-1]
    assert args == ("datasets", "org/base")
    assert kwargs == {
        "k": 10,
        "sort_by": "downloads",
        "min_likes": 3,
        "min_downloads": 50,
        "task": "ocr",
        "license": "mit",
        "language": "en",
        "modified_after": "2026-01-01",
        "created_after": None,
    }


def test_trending_forwards_floors_and_aliases(stub: Stub) -> None:
    result = run("trending", "models", "-n", "4", "--min-likes", "5", "--min-downloads", "100", "--format", "json")
    assert result.exit_code == 0
    (_, args, kwargs) = stub.calls_to("trending")[-1]
    assert args == ("models",)
    assert kwargs == {"limit": 4, "min_likes": 5, "min_downloads": 100}


def test_trending_accepts_k_and_limit_aliases(stub: Stub) -> None:
    assert run("trending", "datasets", "-k", "3", "--format", "json").exit_code == 0
    assert stub.calls_to("trending")[-1][2]["limit"] == 3
    assert run("trending", "datasets", "--limit", "6", "--format", "json").exit_code == 0
    assert stub.calls_to("trending")[-1][2]["limit"] == 6


# --------------------------------------------------------------------------- #
# validation failures and remedies
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("args", "message", "remedy"),
    [
        (("datasets", "   "), "query is empty", "provide search text"),
        (("datasets", "q", "-k", "0"), "-k must be between 1 and 100 (got 0)", "pass a count in range, e.g. -k 10"),
        (("datasets", "q", "-k", "101"), "-k must be between 1 and 100 (got 101)", "pass a count in range, e.g. -k 10"),
        (
            ("datasets", "q", "--sort-by", "bogus"),
            "--sort-by: 'bogus' is not a supported sort",
            "use one of: similarity, likes, downloads, trending, updated",
        ),
        (
            ("similar", "org/base", "--type", "bogus"),
            "--type: 'bogus' is not a repo type",
            "use --type dataset or --type model",
        ),
        (("datasets", "q", "--min-likes", "-1"), "--min-likes must be >= 0 (got -1)", "pass a non-negative count"),
        (
            ("models", "q", "--min-downloads", "-2"),
            "--min-downloads must be >= 0 (got -2)",
            "pass a non-negative count",
        ),
        (("models", "q", "--min-params", "nope"), "--min-params: 'nope' is not a valid size", "use an int or a K/M/B"),
        (("models", "q", "--min-params", "-5"), "--min-params must be >= 0 (got -5)", "use a non-negative size"),
        (
            ("models", "q", "--min-params", "5B", "--max-params", "1B"),
            "--min-params (5B) is greater than --max-params (1B)",
            "swap the bounds or drop one",
        ),
        (
            ("datasets", "q", "--modified-since", "not-a-date"),
            "--modified-since: 'not-a-date' is not an ISO date",
            "use an ISO date, e.g. --modified-since 2026-01-01",
        ),
        (
            ("similar", "org/base", "--modified-since", "2026-13-40"),
            "--modified-since: '2026-13-40' is not an ISO date",
            "use an ISO date, e.g. --modified-since 2026-01-01",
        ),
        (
            ("trending", "bogus"),
            "unknown kind 'bogus'",
            "use 'datasets' or 'models': hf find trending datasets",
        ),
        (("trending", "datasets", "-k", "0"), "-k must be between 1 and 100 (got 0)", "pass a count in range"),
        (
            ("trending", "datasets", "--min-likes", "-1"),
            "--min-likes must be >= 0 (got -1)",
            "pass a non-negative count",
        ),
    ],
)
def test_invalid_input_fails_fast_with_remedy(stub: Stub, args: tuple[str, ...], message: str, remedy: str) -> None:
    result = run(*args)
    assert result.exit_code == 1
    assert result.stdout == ""
    stderr = strip_ansi(result.stderr)
    assert f"Error: {message}" in stderr
    assert f"Hint: {remedy}" in stderr
    # None of it may reach the backend.
    assert stub.calls == []


def test_negative_min_likes_also_rejected_on_similar(stub: Stub) -> None:
    result = run("similar", "org/base", "--type", "dataset", "--min-downloads", "-1")
    assert result.exit_code == 1
    assert "--min-downloads must be >= 0 (got -1)" in strip_ansi(result.stderr)
    assert stub.calls == []


def test_validation_errors_keep_json_and_quiet_stderr_hint_free(stub: Stub) -> None:
    for fmt in ("json", "quiet"):
        result = run("datasets", "q", "-k", "0", "--format", fmt)
        assert result.exit_code == 1
        stderr = strip_ansi(result.stderr)
        assert "Error: -k must be between 1 and 100 (got 0)" in stderr
        assert "Hint:" not in stderr


# --------------------------------------------------------------------------- #
# similar type resolution
# --------------------------------------------------------------------------- #
def test_similar_explicit_type_skips_lookup(stub: Stub) -> None:
    assert run("similar", "org/base", "--type", "dataset", "--format", "json").exit_code == 0
    assert stub.calls_to("lookup") == []
    assert stub.calls_to("similarity")[-1][1][0] == "datasets"

    assert run("similar", "org/base", "--type", " MODEL ", "--format", "json").exit_code == 0
    assert stub.calls_to("lookup") == []
    assert stub.calls_to("similarity")[-1][1][0] == "models"


def test_similar_autodetect_uses_lookup(stub: Stub) -> None:
    stub.lookup_result = "model"
    stub.similarity_items = list(MODEL_ITEMS)
    result = run("similar", "org/model-a", "--format", "json")
    assert result.exit_code == 0
    assert stub.calls_to("lookup")[-1][1] == ("org/model-a",)
    assert stub.calls_to("similarity")[-1][1][0] == "models"
    assert json.loads(result.stdout)["type"] == "models"


def test_similar_autodetect_dataset_via_lookup(stub: Stub) -> None:
    stub.lookup_result = "dataset"
    result = run("similar", "org/alpha", "--format", "json")
    assert result.exit_code == 0
    assert stub.calls_to("similarity")[-1][1][0] == "datasets"


def test_similar_falls_back_to_probe_when_lookup_returns_none(stub: Stub) -> None:
    # Older backend without /lookup: the datasets route 404s, models succeeds.
    stub.lookup_result = None
    stub.similarity_items = list(MODEL_ITEMS)
    stub.similarity_errors = {
        "datasets": SearchError("'org/m' not found in the index", None, not_found=True),
    }
    result = run("similar", "org/m", "--format", "json")
    assert result.exit_code == 0
    assert [call[1][0] for call in stub.calls_to("similarity")] == ["datasets", "models"]
    assert json.loads(result.stdout)["type"] == "models"


def test_similar_does_not_mask_non_404_error(stub: Stub) -> None:
    stub.similarity_error = SearchError(
        "backend returned HTTP 503: unavailable",
        "retry; if it persists, check the Space: hf find status",
    )
    result = run("similar", "org/base", "--format", "human")
    assert result.exit_code == 1
    assert len(stub.calls_to("similarity")) == 1  # never probes the second kind
    stderr = strip_ansi(result.stderr)
    assert "Error: backend returned HTTP 503: unavailable" in stderr
    assert "Hint: retry; if it persists, check the Space: hf find status" in stderr


def test_similar_not_found_in_both_indexes(stub: Stub) -> None:
    stub.lookup_result = None
    not_found = SearchError("'org/x' not found in the index", None, not_found=True)
    stub.similarity_errors = {"datasets": not_found, "models": not_found}
    result = run("similar", "org/x")
    assert result.exit_code == 1
    stderr = strip_ansi(result.stderr)
    assert "Error: 'org/x' not found as a dataset or model in the index" in stderr
    assert 'Hint: check the id, or search for it: hf find datasets "<name>"' in stderr


def test_similar_lookup_not_found_surfaces(stub: Stub) -> None:
    stub.lookup_error = SearchError("'org/x' not in the index", "check the id", not_found=True)
    result = run("similar", "org/x")
    assert result.exit_code == 1
    assert stub.calls_to("similarity") == []
    assert "Error: 'org/x' not in the index" in strip_ansi(result.stderr)


# --------------------------------------------------------------------------- #
# hints
# --------------------------------------------------------------------------- #
def test_narrow_hint_on_unfiltered_strong_search(stub: Stub) -> None:
    result = run("datasets", "medieval manuscripts", "-k", "2", "--format", "agent")
    stderr = strip_ansi(result.stderr)
    assert "Hint: narrow: --task image-segmentation --license apache-2.0 --min-downloads 100" in stderr


@pytest.mark.parametrize(
    "extra",
    [
        ("--task", "image-segmentation"),
        ("--license", "mit"),
        ("--min-likes", "1"),
        ("--min-downloads", "1"),
        ("--sort-by", "likes"),
        ("--language", "en"),
        ("--modified-since", "2026-01-01"),
    ],
)
def test_narrow_hint_suppressed_when_any_filter_used(stub: Stub, extra: tuple[str, ...]) -> None:
    result = run("datasets", "q", "-k", "2", *extra, "--format", "agent")
    assert result.exit_code == 0
    assert "narrow:" not in strip_ansi(result.stderr)


def test_low_similarity_warning_and_narrow_suppression(stub: Stub) -> None:
    stub.search_items = [dict(DATASET_ITEMS[0], similarity=0.65)]
    result = run("datasets", "iSAID aerial", "-k", "1", "--format", "agent")
    stderr = strip_ansi(result.stderr)
    assert "low similarity — nothing in the index closely matches" in stderr
    assert 'try: hf datasets ls --search "<name>"' in stderr
    assert "narrow:" not in stderr


def test_no_low_similarity_warning_when_a_later_result_matches(stub: Stub) -> None:
    # Re-ranking can put a lower-similarity hit first; the set still has a strong match.
    stub.search_items = [
        dict(DATASET_ITEMS[0], similarity=0.65),
        dict(DATASET_ITEMS[1], similarity=0.90),
    ]
    result = run("datasets", "q", "--sort-by", "likes", "-k", "2", "--format", "agent")
    assert result.exit_code == 0
    assert "low similarity" not in strip_ansi(result.stderr)


def test_low_similarity_threshold_is_strictly_below_070(stub: Stub) -> None:
    stub.search_items = [dict(DATASET_ITEMS[0], similarity=0.70)]
    assert "low similarity" not in strip_ansi(run("datasets", "q", "-k", "1", "--format", "agent").stderr)
    stub.search_items = [dict(DATASET_ITEMS[0], similarity=0.699)]
    assert "low similarity" in strip_ansi(run("datasets", "q", "-k", "1", "--format", "agent").stderr)


def test_short_result_set_warning(stub: Stub) -> None:
    result = run("datasets", "q", "-k", "5", "--format", "agent")
    stderr = strip_ansi(result.stderr)
    assert "returned 2 of 5" in stderr
    assert "widen the filters or raise -k" in stderr

    full = run("datasets", "q", "-k", "2", "--format", "agent")
    assert "returned 2 of" not in strip_ansi(full.stderr)


@pytest.mark.parametrize(
    ("similarity", "k", "expect_duckdb"),
    [(0.82, 5, False), (0.82, 20, False), (0.82, 50, True), (0.65, 5, True)],
)
def test_duckdb_escape_hatch_is_conditional(stub: Stub, similarity: float, k: int, expect_duckdb: bool) -> None:
    stub.search_items = [dict(DATASET_ITEMS[0], similarity=similarity)]
    result = run("datasets", "q", "-k", str(k), "--format", "agent")
    stderr = strip_ansi(result.stderr)
    assert ("hf://datasets/davanstrien/search-v3-embeddings" in stderr) is expect_duckdb
    if expect_duckdb:
        assert 'duckdb -c "SELECT ' in stderr


def test_model_recency_hint_fires_on_old_models_or_popularity_sort(stub: Stub) -> None:
    old_date = (datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=500)).isoformat()
    recent_date = (datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=10)).isoformat()

    # Recent models + default sort -> no recency hint
    stub.search_items = [
        dict(MODEL_ITEMS[0], created_at=f"{recent_date}T00:00:00Z", last_modified=f"{recent_date}T00:00:00Z")
    ]
    assert "recent models?" not in strip_ansi(run("models", "OCR", "-k", "1", "--format", "agent").stderr)

    # Recent models + --sort-by downloads -> hint fires (popularity sorts skew old)
    stderr_dl = strip_ansi(run("models", "OCR", "-k", "1", "--sort-by", "downloads", "--format", "agent").stderr)
    assert "recent models?" in stderr_dl
    assert "--created-since " in stderr_dl
    assert "(past year)" in stderr_dl
    assert "--sort-by trending" in stderr_dl

    # Old created_at even with recent last_modified (metadata-edited old model!) -> hint fires
    stub.search_items = [
        dict(MODEL_ITEMS[0], created_at=f"{old_date}T00:00:00Z", last_modified=f"{recent_date}T00:00:00Z")
    ]
    assert "recent models?" in strip_ansi(run("models", "OCR", "-k", "1", "--format", "agent").stderr)

    # Suppressed when caller already passed --created-since, --modified-since, or --sort-by trending/created/updated
    assert "recent models?" not in strip_ansi(
        run("models", "OCR", "-k", "1", "--created-since", "2026-01-01", "--format", "agent").stderr
    )
    assert "recent models?" not in strip_ansi(
        run("models", "OCR", "-k", "1", "--modified-since", "2026-01-01", "--format", "agent").stderr
    )
    for sort in ("trending", "created", "updated"):
        assert "recent models?" not in strip_ansi(
            run("models", "OCR", "-k", "1", "--sort-by", sort, "--format", "agent").stderr
        )

    # Suppressed on weak matches
    stub.search_items = [dict(MODEL_ITEMS[0], similarity=0.65, created_at=f"{old_date}T00:00:00Z")]
    assert "recent models?" not in strip_ansi(run("models", "OCR", "-k", "1", "--format", "agent").stderr)

    # Never fires on datasets, even when old or sorted by downloads
    stub.search_items = [dict(DATASET_ITEMS[0], created_at=f"{old_date}T00:00:00Z")]
    assert "recent models?" not in strip_ansi(
        run("datasets", "OCR", "-k", "1", "--sort-by", "downloads", "--format", "agent").stderr
    )

    # Stays off stderr in json/quiet
    stub.search_items = [dict(MODEL_ITEMS[0], created_at=f"{old_date}T00:00:00Z")]
    for fmt in ("json", "quiet"):
        assert run("models", "OCR", "-k", "1", "--format", fmt).stderr == ""


def test_created_since_flag_forwarded_and_validated(stub: Stub) -> None:
    res = run("models", "OCR", "--created-since", "20260115", "--sort-by", "created", "--format", "agent")
    assert res.exit_code == 0
    assert stub.calls[-1][2]["created_after"] == "2026-01-15"
    assert stub.calls[-1][2]["sort_by"] == "created"

    res_ds = run("datasets", "OCR", "--created-since", "2026-03-01", "--format", "agent")
    assert res_ds.exit_code == 0
    assert stub.calls[-1][2]["created_after"] == "2026-03-01"

    res_sim = run("similar", "org/base", "--type", "model", "--created-since", "2025-06-01", "--format", "agent")
    assert res_sim.exit_code == 0
    assert stub.calls[-1][2]["created_after"] == "2025-06-01"

    bad = run("models", "OCR", "--created-since", "not-a-date", "--format", "agent")
    assert bad.exit_code == 1
    assert "--created-since" in strip_ansi(bad.stderr)


def test_hints_stay_off_stderr_in_json_and_quiet(stub: Stub) -> None:
    stub.search_items = [dict(DATASET_ITEMS[0], similarity=0.5)]
    for fmt in ("json", "quiet"):
        result = run("datasets", "q", "-k", "20", "--format", fmt)
        assert result.exit_code == 0
        assert result.stderr == ""


def test_empty_search_results_hints_and_modes(stub: Stub) -> None:
    stub.search_items = []
    human = run("datasets", "q", "--format", "human")
    assert human.exit_code == 0
    assert human.stdout.strip() == "No results found."
    stderr = strip_ansi(human.stderr)
    assert "Hint: no matches" in stderr
    assert "hf://datasets/davanstrien/search-v3-embeddings" in stderr

    as_json = run("datasets", "q", "--format", "json")
    assert json.loads(as_json.stdout) == {"query": "q", "type": "datasets", "count": 0, "results": []}
    assert as_json.stderr == ""

    as_quiet = run("datasets", "q", "--format", "quiet")
    assert as_quiet.stdout == ""
    assert as_quiet.stderr == ""


def test_similar_hints(stub: Stub) -> None:
    result = run("similar", "org/base", "--type", "dataset", "--format", "agent")
    stderr = strip_ansi(result.stderr)
    assert 'Hint: search by text: hf find datasets "<terms>"' in stderr
    assert "Hint: view: hf datasets card org/alpha" in stderr


def test_similar_empty_results_emit_no_hints(stub: Stub) -> None:
    stub.similarity_items = []
    result = run("similar", "org/base", "--type", "dataset", "--format", "human")
    assert result.exit_code == 0
    assert result.stdout.strip() == "No results found."
    assert result.stderr == ""


def test_trending_hint_points_at_similar(stub: Stub) -> None:
    result = run("trending", "datasets", "--format", "agent")
    assert "Hint: explore: hf find similar org/alpha" in strip_ansi(result.stderr)


@pytest.mark.parametrize("kind", ["datasets", "models"])
def test_trending_empty_hints_point_at_status_and_live_hub(stub: Stub, kind: str) -> None:
    stub.trending_items = []
    result = run("trending", kind, "--format", "agent")
    assert result.exit_code == 0
    stderr = strip_ansi(result.stderr)
    assert "Hint: nothing trending in the index — it may be stale; check: hf find status" in stderr
    assert f"Hint: or see live Hub trending: hf {kind} ls --sort trending_score" in stderr


def test_trending_empty_keeps_machine_modes_silent(stub: Stub) -> None:
    stub.trending_items = []
    as_json = run("trending", "datasets", "--format", "json")
    assert json.loads(as_json.stdout) == {"type": "datasets", "count": 0, "results": []}
    assert as_json.stderr == ""


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #
def test_status_human_shows_counts_and_fresh_refresh_date(stub: Stub) -> None:
    today = utc_today().isoformat()
    stub.health_info = dict(FRESH_HEALTH, last_refresh_date=today)
    result = run("status", "--format", "human")
    assert result.exit_code == 0
    out = result.stdout
    assert f"backend: {BASE}  [ready]" in out
    assert "datasets indexed: 567.0k" in out
    assert "models indexed:   688.0k" in out
    assert "embedding model:  BAAI/bge-m3 (dim 1024)" in out
    assert "index revision:   abc123 @ 2026-12-18T10:00:00Z" in out
    assert f"last data refresh: {today}" in out
    assert "Hint:" not in result.stderr


def test_status_warns_when_refresh_date_is_stale(stub: Stub) -> None:
    old = utc_today() - datetime.timedelta(days=10)
    stub.health_info = dict(FRESH_HEALTH, last_refresh_date=old.isoformat())
    result = run("status", "--format", "agent")
    assert result.exit_code == 0
    stderr = strip_ansi(result.stderr)
    assert f"Hint: data is 10 days old (last refresh {old.isoformat()})" in stderr
    assert "the daily refresh may have stalled" in stderr


def test_status_falls_back_to_index_last_modified_when_refresh_date_absent(stub: Stub) -> None:
    old = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0) - datetime.timedelta(days=30)
    stub.health_info = dict(FRESH_HEALTH, index_last_modified=old.strftime("%Y-%m-%dT%H:%M:%SZ"))
    result = run("status", "--format", "human")
    assert result.exit_code == 0
    assert "last data refresh" not in result.stdout
    assert "Hint: data is 30 days old" in strip_ansi(result.stderr)


@pytest.mark.parametrize("date_value", [None, "", "not-a-date", 12345])
def test_status_handles_missing_or_unparseable_dates(stub: Stub, date_value: Any) -> None:
    stub.health_info = dict(FRESH_HEALTH, last_refresh_date=date_value, index_last_modified=date_value)
    result = run("status", "--format", "human")
    assert result.exit_code == 0
    assert "Hint:" not in strip_ansi(result.stderr)
    if date_value:
        # A value the backend sent is shown as-is; it just never produces a stale warning.
        assert f"last data refresh: {date_value}" in result.stdout
    else:
        assert "last data refresh" not in result.stdout


def test_status_not_ready_hint(stub: Stub) -> None:
    stub.health_info = dict(FRESH_HEALTH, ready=False, last_refresh_date=utc_today().isoformat())
    result = run("status", "--format", "human")
    assert result.exit_code == 0
    assert "[NOT ready]" in result.stdout
    assert "Hint: index not ready — the Space may be booting; retry in ~60s" in strip_ansi(result.stderr)


def test_status_json_and_quiet_modes(stub: Stub) -> None:
    stub.health_info = dict(FRESH_HEALTH, last_refresh_date="2020-01-01")
    as_json = run("status", "--format", "json")
    assert as_json.exit_code == 0
    assert as_json.stderr == ""
    payload = json.loads(as_json.stdout)
    assert payload["backend_url"] == BASE
    assert payload["ready"] is True
    assert payload["last_refresh_date"] == "2020-01-01"

    as_quiet = run("status", "--format", "quiet")
    assert as_quiet.exit_code == 0
    assert as_quiet.stdout == "ready\n"
    assert as_quiet.stderr == ""

    stub.health_info = dict(FRESH_HEALTH, ready=False)
    assert run("status", "--format", "quiet").stdout == "not-ready\n"


# --------------------------------------------------------------------------- #
# backend errors surface with remedy
# --------------------------------------------------------------------------- #
def test_client_error_renders_with_remedy_in_human_and_agent(stub: Stub) -> None:
    stub.search_error = SearchError(
        "backend timed out after 90s (https://backend.test)",
        "the Space is free-tier and may be cold-starting; retry once in ~60s, or check it: hf find status",
    )
    for fmt in ("human", "agent"):
        result = run("datasets", "q", "--format", fmt)
        assert result.exit_code == 1
        assert result.stdout == ""
        stderr = strip_ansi(result.stderr)
        assert "Error: backend timed out after 90s" in stderr
        assert "Hint: the Space is free-tier and may be cold-starting" in stderr


def test_client_error_hint_suppressed_in_machine_modes(stub: Stub) -> None:
    stub.trending_error = SearchError("backend returned HTTP 500: oops", "retry; if it persists, check the Space")
    for fmt in ("json", "quiet"):
        result = run("trending", "datasets", "--format", fmt)
        assert result.exit_code == 1
        stderr = strip_ansi(result.stderr)
        assert "Error: backend returned HTTP 500: oops" in stderr
        assert "Hint:" not in stderr


# --------------------------------------------------------------------------- #
# end-to-end stream ordering (real subprocess, localhost stub server)
# --------------------------------------------------------------------------- #
class _FixtureHandler(BaseHTTPRequestHandler):
    payload: bytes = b'{"results": []}'

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()
        self.wfile.write(self.payload)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        pass


@pytest.fixture
def local_backend():
    _FixtureHandler.payload = json.dumps({"results": DATASET_ITEMS}).encode()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FixtureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("fmt", ["agent", "human"])
def test_merged_streams_put_rows_before_hints(local_backend: str, fmt: str) -> None:
    env = {k: v for k, v in os.environ.items() if k not in _AGENT_ENV_VARS}
    env["HF_FIND_URL"] = local_backend
    proc = subprocess.run(
        [sys.executable, "-m", "hf_find.cli", "datasets", "medieval manuscripts", "-k", "2", "--format", fmt],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        cwd=Path(__file__).resolve().parents[1],
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout
    merged = strip_ansi(proc.stdout)
    lines = [line for line in merged.splitlines() if line.strip()]
    if fmt == "agent":
        assert lines[0].startswith("dataset_id\tsimilarity\tlikes\tdownloads\tlicense\ttask\tcreated_at\tsummary")
    else:
        assert lines[0].startswith("ID ")
        assert "LICENSE" in lines[0] and "TASK" in lines[0]
    hint_lines = [line for line in lines if line.startswith("Hint:")]
    assert hint_lines, "expected stderr hints in the merged capture"
    first_hint = next(i for i, line in enumerate(lines) if line.startswith("Hint:"))
    result_lines = [i for i, line in enumerate(lines) if line.startswith(("org/alpha", "org/beta"))]
    assert len(result_lines) == 2, "expected both result rows on stdout"
    assert max(result_lines) < first_hint
