"""Tests for scripts/docs_check_verdict.py, the step that passes or fails the Docs check."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from docs_check_verdict import judge  # noqa: E402

PAGE = {"page": "docs/app/agents/tests.mdx", "why": "It does not say tests can be renamed"}


def _v(needed=(), missing=()):
    return json.dumps({"pages_needed": list(needed), "missing_from_docs_pr": list(missing)})


def test_nothing_needed_passes():
    assert judge(_v(), "", False)[0]


def test_needed_without_a_docs_link_fails_and_lists_the_page():
    passed, message = judge(_v([PAGE]), "", False)
    assert not passed
    assert "docs/app/agents/tests.mdx: It does not say tests can be renamed" in message
    assert "Docs: https://github.com/ARTPARK-SAHAI-ORG/calibrate/pull/<number>" in message
    assert "docs-not-needed" in message


def test_linked_docs_that_cover_every_page_pass():
    assert judge(_v([PAGE]), "12", False)[0]


def test_linked_docs_with_missing_pages_fail():
    passed, message = judge(_v([PAGE], [PAGE]), "12", False)
    assert not passed
    assert "#12 does not cover" in message


def test_same_pull_request_passes_or_fails_on_missing_pages():
    assert judge(_v([PAGE]), "", True)[0]
    passed, message = judge(_v([PAGE], [PAGE]), "", True)
    assert not passed
    assert "Change them in this pull request." in message


def test_a_missing_or_broken_verdict_never_passes():
    for text in (None, "{not json", "[]", json.dumps({"pages_needed": []}), json.dumps({"pages_needed": [{"page": 1}], "missing_from_docs_pr": []})):
        passed, message = judge(text, "", False)
        assert not passed, text
        assert message.startswith("✗ The docs check could not finish")
