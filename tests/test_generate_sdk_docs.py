"""Tests for the spec-examples section in scripts/generate_sdk_docs.py."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_sdk_docs import _examples_for_route, _split_description, render_method_page  # noqa: E402
from request_examples import NamedExample  # noqa: E402
from sdk_reference import SdkMethodDoc, SdkRoute  # noqa: E402

_ROUTE = SdkRoute(
    http="POST",
    path="/agents",
    sdk_group="agents",
    sdk_method="create",
    api_group="Agents",
    title="Create agent",
)
_DOC = SdkMethodDoc(
    sdk_group="agents",
    sdk_method="create",
    description="Create an agent.",
    usage_code="client.agents.create(name=\"Support Agent\")\n",
)


def _examples(n: int) -> list[NamedExample]:
    return [
        NamedExample(key=f"k{i}", summary=f"Variant {i}", description="", value={"name": f"a{i}"})
        for i in range(n)
    ]


def test_examples_section_renders_each_variant() -> None:
    page = render_method_page(_ROUTE, _DOC, _examples(2))
    assert "## Examples" in page
    assert "**Variant 0**" in page and "**Variant 1**" in page
    assert page.count("```python") == 3  # 1 Usage + 2 example snippets
    # Ordered: Usage before Examples before the API-endpoint callout.
    assert page.index("## Usage") < page.index("## Examples") < page.index("## API endpoint")


def test_single_example_suppresses_section() -> None:
    # One example is already the Usage block — no point repeating it.
    assert "## Examples" not in render_method_page(_ROUTE, _DOC, _examples(1))
    assert "## Examples" not in render_method_page(_ROUTE, _DOC, [])
    assert "## Examples" not in render_method_page(_ROUTE, _DOC, None)


def test_examples_for_route_reads_op() -> None:
    spec = {
        "paths": {
            "/agents": {
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "examples": {
                                    "a": {"summary": "A", "value": {"name": "x"}},
                                    "b": {"summary": "B", "value": {"name": "y"}},
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert [e.summary for e in _examples_for_route(_ROUTE, spec)] == ["A", "B"]
    # Unknown route → no examples, no crash.
    missing = SdkRoute("GET", "/nope", "x", "y", "X", "T")
    assert _examples_for_route(missing, spec) == []


def test_examples_section_includes_learn_more_link() -> None:
    from request_examples import NamedExample

    examples = [
        NamedExample(key="build", summary="Build", description="", value={"name": "a"}),
        NamedExample(key="connect", summary="Connect", description="", value={"name": "b"}),
    ]
    page = render_method_page(_ROUTE, _DOC, examples)
    assert "[Agent connections](/core-concepts/agent-connections)" in page


def test_hand_written_text_is_added_to_the_end_of_its_page(tmp_path, monkeypatch) -> None:
    import generate_sdk_docs as g

    monkeypatch.setattr(g, "SDK_ROOT", tmp_path / "sdk")
    monkeypatch.setattr(g, "SDK_TEMPLATES", tmp_path / "templates")
    (tmp_path / "templates" / "agents").mkdir(parents=True)
    (tmp_path / "templates" / "agents" / "create.mdx").write_text("\n## Extra\n\nHand-written.\n\n")
    other = SdkRoute("GET", "/agents", "agents", "list", "Agents", "List agents")

    g.write_sdk_pages([(_ROUTE, _DOC), (other, _DOC)], {})

    page = (tmp_path / "sdk" / "agents" / "create.mdx").read_text()
    assert page.endswith("tab.\n\n## Extra\n\nHand-written.\n")
    assert "Hand-written" not in (tmp_path / "sdk" / "agents" / "list.mdx").read_text()


def test_one_sentence_description_has_no_full_stop():
    assert _split_description("List the tests linked to an agent.\nMore.")[0] == "List the tests linked to an agent"
    two = "Link tests to an agent. Tests already linked are skipped."
    assert _split_description(two)[0] == two
