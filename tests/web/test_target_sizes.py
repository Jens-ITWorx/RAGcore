"""M10-05: interactive targets meet WCAG 2.2 2.5.8 (24 px) everywhere and the
documented 44 px control height on compact viewports.

The browser audit (docs/10_TESTING/UI_BROWSER_AUDIT.md) measures the rendered sizes;
these tests pin the stylesheet contract and the semantic hooks it relies on so
a later edit cannot silently drop them.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_RAW_CSS = (ROOT / "src/ragcore/static/admin.css").read_text(encoding="utf-8")
CSS = re.sub(r"/\*.*?\*/", "", _RAW_CSS, flags=re.S)  # comments would pollute selectors
TEMPLATES = ROOT / "src/ragcore/templates"


def _media_block(query: str) -> str:
    """Concatenate every `@media <query> { ... }` block (brace-balanced)."""

    blocks = []
    for match in re.finditer(re.escape(f"@media {query}") + r"\s*\{", CSS):
        depth, index = 1, match.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(CSS[index], 0)
            index += 1
        blocks.append(CSS[match.end() : index - 1])
    return "\n".join(blocks)


def _rule_for(selector: str, css: str) -> str:
    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
        selectors = [part.strip() for part in re.split(r",(?![^()]*\))", match.group(1))]
        if selector in selectors:
            return match.group(2)
    return ""


def test_detail_section_tabs_use_a_semantic_hook() -> None:
    for name in ("sources/detail.html", "documents/detail.html"):
        text = (TEMPLATES / name).read_text(encoding="utf-8")
        assert 'class="detail-tabs' in text, name


def test_small_inline_targets_meet_24px_at_every_size() -> None:
    for selector in (
        ".breadcrumbs a",
        ".operations-card__header > a",
        "button[data-copy-target]",
        "main a[href]:not(:is(p, .lab-facts, .answer-claims__text) a)",
    ):
        rule = _rule_for(selector, CSS)
        assert "min-height: 1.5rem" in rule, selector


def test_compact_viewports_give_controls_44px() -> None:
    mobile = _media_block("(max-width: 767px)")
    for selector in (
        ".page-action",
        ".breadcrumbs a",
        ".metric-card__link",
        ".operations-card__header > a",
        ".detail-tabs > a",
        "main .btn-primary",
        "main .btn-ghost",
        "[data-mobile-records] tbody a",
        "main a[href]:not(:is(p, .lab-facts, .answer-claims__text) a)",
        "main details > summary",
    ):
        rule = _rule_for(selector, mobile)
        assert "min-height: 2.75rem" in rule, selector


def test_control_plane_tables_become_labelled_records_on_mobile() -> None:
    for name in ("spaces.html", "applications.html", "grants.html", "policies.html"):
        text = (TEMPLATES / name).read_text(encoding="utf-8")
        assert "data-mobile-records=" in text, name
        body = text[text.index("<tbody") : text.index("</tbody>")]
        cells = re.findall(r"<(?:td|th scope=\"row\")(?=[\s>])[^>]*>", body)
        assert any(cell.startswith("<th") for cell in cells), name  # the row header too
        assert all("data-label=" in cell for cell in cells), name
        # Labels follow the column headers in order: the row header carries the first.
        headers = re.findall(r"<th scope=\"col\"[^>]*>(.*?)</th>", text, re.S)
        first_label = re.sub(r"<[^>]+>", "", headers[0]).strip()
        assert f'<th scope="row" data-label="{first_label}"' in body, name


def test_scroll_wrappers_contain_visually_hidden_descendants() -> None:
    # An absolutely positioned .sr-only header in the last column otherwise
    # escapes the horizontal scroll container and widens the whole page.
    for selector in (".overflow-x-auto", ".lab-section__body", ".answer-evidence"):
        assert "position: relative" in _rule_for(selector, CSS), selector


def test_brand_link_name_contains_its_visible_label() -> None:
    # WCAG 2.5.3 Label in Name: the accessible name must include the visible
    # "RAGCore Control plane" text, so no aria-label may replace it.
    base = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    lockup = base[
        base.index('class="product-lockup"') - 40 : base.index(
            "</a>", base.index('class="product-lockup"')
        )
    ]
    assert "aria-label" not in lockup
    assert '<span class="sr-only">' in lockup and "dashboard" in lockup
