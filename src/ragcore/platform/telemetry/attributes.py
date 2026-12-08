"""Privacy-safe span/metric attributes.

Reuses ``platform.logging``'s own ``SENSITIVE_KEY_PARTS`` key list rather
than inventing a second definition of "sensitive" -- traces and logs must
agree on what gets dropped, or one of them becomes the weaker link.
"""

from __future__ import annotations

from collections.abc import Mapping

from ragcore.platform.logging import SENSITIVE_KEY_PARTS

AttributeValue = str | int | float | bool


def safe_attributes(attributes: Mapping[str, object]) -> dict[str, AttributeValue]:
    """Drop any key naming a sensitive field; drop any value of an unsupported type.

    This is a key-based filter, matching ``platform.logging``'s own
    redaction strategy exactly: query/document/prompt/answer/excerpt text
    is never attached as a span or metric attribute in the first place,
    rather than attached and then scrubbed by value.
    """

    safe: dict[str, AttributeValue] = {}
    for key, value in attributes.items():
        if any(part in key.lower() for part in SENSITIVE_KEY_PARTS):
            continue
        if isinstance(value, bool | int | float | str):
            safe[key] = value
    return safe


__all__ = ["AttributeValue", "safe_attributes"]
