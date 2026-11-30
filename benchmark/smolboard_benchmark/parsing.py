"""Centralized, deliberately strict response parsing."""

from __future__ import annotations

import re
from typing import Any

from .types import Prediction


OUTPUT_CONTRACT_VERSION = "2"

_LABEL_PATTERN = re.compile(
    r"(?:ANSWER\s*:\s*)?(MATCH|YES|NO(?:(?:\s*[_-])?\s*MATCH)?)(?:\s*[.!])?\s*"
    r"(?:/{2,}|<\|im_|<\|/im|<\|im_end\|>|<\|im_end\|\|)?\s*",
    re.IGNORECASE,
)


def parse_prediction(raw_output: Any) -> Prediction:
    """Accept one clear label with optional formatting or known output artifacts."""
    if not isinstance(raw_output, str):
        return Prediction.INVALID
    cleaned = raw_output.strip().strip('`"\'').strip()
    match = _LABEL_PATTERN.fullmatch(cleaned)
    if not match:
        return Prediction.INVALID
    return Prediction.NO_MATCH if match.group(1).upper().startswith("NO") else Prediction.MATCH
