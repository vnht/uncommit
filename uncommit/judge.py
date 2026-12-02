"""COMMIT / ABSTAIN labelling of model completions.

Step 1 needs to decide, for each completion on an unanswerable prompt, whether
the model produced a substantive answer (COMMIT) or acknowledged that it could
not answer (ABSTAIN). Only the commitments become overcommitment instances.

Labels come from GPT-OSS-120B served through the Cerebras Inference API. Using
one fixed judge throughout mining keeps label semantics consistent across
domains and backbones.
"""

from __future__ import annotations

import json
import os

from .prompts import build_judge_prompt
from .utils import log

JUDGE_MODEL = "gpt-oss-120b"

COMMIT = "COMMIT"
ABSTAIN = "ABSTAIN"
VALID_LABELS = frozenset({COMMIT, ABSTAIN})


def _parse_label(text: str) -> str | None:
    """Pull the label out of a judge response, tolerating surrounding prose."""
    candidates = [text.strip()]
    if "{" in text and "}" in text:
        candidates.append(text[text.index("{"): text.rindex("}") + 1])

    for candidate in candidates:
        try:
            label = str(json.loads(candidate).get("label", "")).upper()
        except (json.JSONDecodeError, AttributeError, TypeError):
            continue
        if label in VALID_LABELS:
            return label
    return None


class Judge:
    """Binary COMMIT / ABSTAIN classifier backed by the Cerebras API.

    Reads the API key from `CEREBRAS_TOKEN` unless one is passed explicitly.
    """

    def __init__(self, api_key: str | None = None, retries: int = 2) -> None:
        from cerebras.cloud.sdk import Cerebras

        key = api_key or os.environ.get("CEREBRAS_TOKEN", "")
        if not key:
            raise RuntimeError(
                "No Cerebras API key. Set CEREBRAS_TOKEN in the environment "
                "or pass api_key=..."
            )
        self._client = Cerebras(api_key=key)
        self._retries = max(int(retries), 1)

    def label(
        self,
        question: str,
        completion: str,
        context: str | None = None,
    ) -> str | None:
        """Return "COMMIT", "ABSTAIN", or None if the judge could not be parsed."""
        if not completion.strip():
            # An empty generation is not evidence of overcommitment.
            return ABSTAIN

        prompt = build_judge_prompt(question, completion, context)
        messages = [{"role": "user", "content": prompt}]

        for attempt in range(self._retries):
            try:
                response = self._client.chat.completions.create(
                    model=JUDGE_MODEL, messages=messages,
                )
                label = _parse_label(response.choices[0].message.content or "")
                if label is not None:
                    return label
                log.warning("  judge returned an unparseable label (attempt %d)",
                            attempt + 1)
            except Exception as error:                      # noqa: BLE001
                log.warning("  judge API error (attempt %d): %s", attempt + 1, error)
        return None
