import re

_LINE_START = r"^[ \t]*(?:(?:[-*+]|\d+[.)])[ \t]*)?(?:[#>]+[ \t]*)*"

_NEXT_FIELD = r"(?=\n[ \t]*(?:[#>]+[ \t]*)?\*\*|\n[ \t]*#{1,6}[ \t]|\Z)"

_CLOSED_LABEL = (
    _LINE_START + r"(?:\*\*\s*{label}\s*:\s*\*\*|\*\*\s*{label}\s*\*\*\s*:|{label}\s*:)"
    r"\s*(.*?)" + _NEXT_FIELD
)
_OPEN_LABEL = _LINE_START + r"\*\*\s*{label}\s*:\s*(.*?)\*\*"


def _field(text: str, label: str) -> str | None:
    for template in (_CLOSED_LABEL, _OPEN_LABEL):
        pattern = template.replace("{label}", re.escape(label))
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE | re.MULTILINE)
        if match and (value := match.group(1).strip()):
            return value
    return None


def field_value(text: str, label: str) -> str | None:
    """Read one field of an LLM's schema-constrained answer.

    Args:
        text: The model's final message.
        label: The field label, without asterisks or colon.

    Returns:
        The field's value, or ``None`` when the field is absent, empty or the
        model explicitly answered ``N/A``.
    """
    value = _field(text=text, label=label)
    return None if not value or value.upper() == "N/A" else value


def numeric_field(text: str, label: str) -> int | None:
    """Read one field's integer rating.

    Args:
        text: The model's final message.
        label: The rating's field label, without asterisks or colon.

    Returns:
        The first integer in the field, or ``None`` when the field is absent or
        carries no number. Signs are kept, so ``-4`` parses as ``-4``.
    """
    value = field_value(text=text, label=label)
    if value is None:
        return None
    match = re.search(r"-?\d+", value)
    return int(match.group()) if match else None


def float_field(text: str, label: str) -> float | None:
    """Read one field's float rating.

    Args:
        text: The model's final message.
        label: The rating's field label, without asterisks or colon.

    Returns:
        The first float in the field, or ``None`` when the field is absent or
        carries no number. Signs are kept, so ``-4.5`` parses as ``-4.5``.
    """
    value = field_value(text=text, label=label)
    if value is None:
        return None
    match = re.search(r"-?\d+\.?\d*", value)
    return float(match.group()) if match else None


_CONFIDENCE_LEVELS = (
    ("very_high", r"very[\s_-]*high"),
    ("very_low", r"very[\s_-]*low"),
    ("high", r"high"),
    ("medium", r"medium"),
    ("low", r"low"),
)
_CONFIDENCE_PATTERN = re.compile(
    "|".join(f"(?P<{name}>{pattern})" for name, pattern in _CONFIDENCE_LEVELS),
    re.IGNORECASE,
)


def confidence_level(text: str, label: str = "Confidence") -> str | None:
    """Return the confidence level named in a field, as a ``ConfidenceLevel`` value.

    Args:
        text: The sub-agent's final answer.
        label: The confidence field's label.

    Returns:
        ``"very_low"``, ``"low"``, ``"medium"``, ``"high"`` or ``"very_high"``,
        or ``None`` when the field is missing or names no level.
    """
    value = field_value(text, label)
    if value is None:
        return None
    match = _CONFIDENCE_PATTERN.search(value)
    return match.lastgroup if match else None
