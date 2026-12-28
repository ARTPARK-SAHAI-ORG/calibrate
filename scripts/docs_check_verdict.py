"""Reads the verdict Claude wrote for the Docs check and passes or fails the check.

Usage: python docs_check_verdict.py <verdict.json> <docs pull request number or ""> <same_pr: true|false>
"""

from __future__ import annotations

import json
import sys

LABEL_LINE = "If no page needs to change, a maintainer can add the docs-not-needed label to this pull request."


def _pages(verdict: dict, key: str) -> list[dict]:
    pages = verdict[key]
    if not isinstance(pages, list) or not all(
        isinstance(p, dict) and isinstance(p.get("page"), str) and isinstance(p.get("why"), str) for p in pages
    ):
        raise ValueError(f"{key} is not a list of pages with a reason each")
    return pages


def _list(pages: list[dict]) -> list[str]:
    return [f"- {p['page']}: {p['why']}" for p in pages]


def judge(text: str | None, docs_pr: str, same_pr: bool) -> tuple[bool, str]:
    """Returns whether the check passes, and what to print."""
    try:
        if text is None:
            raise ValueError("Claude wrote no verdict")
        verdict = json.loads(text)
        needed = _pages(verdict, "pages_needed")
        missing = _pages(verdict, "missing_from_docs_pr")
    except (ValueError, KeyError, TypeError) as exc:
        return False, f"✗ The docs check could not finish: {exc}. Run the check again."

    if not needed:
        return True, "✓ No docs page needs to change."
    if same_pr:
        if not missing:
            return True, "✓ This pull request changes every docs page it needs to."
        return False, "\n".join(
            ["✗ This pull request changes calibrate_agent/. These docs pages need to change with it:", *_list(missing),
             "Change them in this pull request.", LABEL_LINE]
        )
    if not docs_pr:
        return False, "\n".join(
            ["✗ This change needs the docs to change too. These pages are wrong or missing something:", *_list(needed),
             "Open a pull request in ARTPARK-SAHAI-ORG/calibrate that changes them.",
             "Then add this line to the description of this pull request:",
             "Docs: https://github.com/ARTPARK-SAHAI-ORG/calibrate/pull/<number>", LABEL_LINE]
        )
    if not missing:
        return True, f"✓ Docs pull request #{docs_pr} changes every page this change needs."
    return False, "\n".join(
        [f"✗ Docs pull request #{docs_pr} does not cover everything this change needs:", *_list(missing),
         "Change these pages in that pull request, then run this check again.", LABEL_LINE]
    )


if __name__ == "__main__":
    path, docs_pr, same_pr = sys.argv[1:4]
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        text = None
    passed, message = judge(text, docs_pr, same_pr == "true")
    print(message)
    sys.exit(0 if passed else 1)
