"""Offline tests for ``eval/run_eval.py --verify`` error handling."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from hf_find import client
from hf_find.client import SearchError

EVAL_SCRIPT = Path(__file__).resolve().parents[1] / "eval" / "run_eval.py"


def load_run_eval() -> Any:
    spec = importlib.util.spec_from_file_location("run_eval", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run_eval() -> Any:
    return load_run_eval()


def test_verify_succeeds_when_every_expected_id_resolves(
    monkeypatch: pytest.MonkeyPatch, run_eval: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(client, "lookup", lambda repo_id: "dataset")
    assert run_eval.verify([]) == 0
    assert "All expected ids present in the index." in capsys.readouterr().out


def test_verify_fails_on_non_404_lookup_error(
    monkeypatch: pytest.MonkeyPatch, run_eval: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(repo_id: str) -> str | None:
        raise SearchError("backend returned HTTP 503: unavailable", "retry")

    monkeypatch.setattr(client, "lookup", boom)
    assert run_eval.verify([]) == 1
    out = capsys.readouterr().out
    assert "VERIFY FAILED" in out
    assert "backend returned HTTP 503: unavailable" in out


def test_verify_fails_when_lookup_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, run_eval: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(client, "lookup", lambda repo_id: None)
    assert run_eval.verify([]) == 1
    out = capsys.readouterr().out
    assert "VERIFY FAILED" in out
    assert "no /lookup route" in out


def test_verify_reports_missing_expected_ids(
    monkeypatch: pytest.MonkeyPatch, run_eval: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing(repo_id: str) -> str | None:
        raise SearchError(f"'{repo_id}' not found in either index", None, not_found=True)

    monkeypatch.setattr(client, "lookup", missing)
    assert run_eval.verify([]) == 1
    assert "EXPECTED IDS NOT IN INDEX" in capsys.readouterr().out
