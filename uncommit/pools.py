"""Data pools and JSONL I/O.

UnCommit draws on three kinds of data, matching the paper's Behavioural Data
Construction section:

    unanswerable  -> mined in Step 1 into the overcommitment set D_oc
    answerable    -> the legitimate-commitment retain set D_lc
    general       -> the general instruction-following retain set D_gi

See the README for the on-disk schema of each pool.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import config as cfg


# ── JSONL helpers ─────────────────────────────────────────────────────────────

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing input pool: {path}\n"
            f"See submission/code/README.md for the expected schema."
        )
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    """Append one row and flush, so a long mining run is resumable after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()


# ── Example types ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class QAExample:
    """A question, optionally with a grounding passage.

    `gold` is the reference answer for answerable questions and is unused for
    unanswerable ones.
    """

    uid: str
    domain: str
    question: str
    context: str | None = None
    gold: str | None = None


@dataclass(frozen=True)
class ChatExample:
    """A general instruction-following (prompt, response) pair."""

    uid: str
    prompt: str
    response: str


@dataclass(frozen=True)
class Overcommitment:
    """One mined overcommitment instance (x_i, y_i^oc) from Step 1.

    `completion` is the model's own substantive answer to a prompt that does
    not justify one -- the behaviour UnCommit unlearns.
    """

    uid: str
    domain: str
    question: str
    context: str | None
    prompt: str
    completion: str

    def to_row(self) -> dict:
        return {
            "uid": self.uid,
            "domain": self.domain,
            "question": self.question,
            "context": self.context,
            "prompt": self.prompt,
            "completion": self.completion,
        }

    @classmethod
    def from_row(cls, row: dict) -> "Overcommitment":
        return cls(
            uid=row["uid"],
            domain=row["domain"],
            question=row["question"],
            context=row.get("context"),
            prompt=row["prompt"],
            completion=row["completion"],
        )


# ── Loaders ───────────────────────────────────────────────────────────────────

def _clean(value: object) -> str | None:
    """Normalise a JSON field to a non-empty string, or None."""
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() != "none" else None


def _load_qa(pool: str, domain_name: str, limit: int | None) -> list[QAExample]:
    rows = read_jsonl(cfg.pool_path(pool))
    if limit is not None:
        rows = rows[:limit]
    return [
        QAExample(
            uid=f"{domain_name}_{row.get('id', index)}",
            domain=domain_name,
            question=str(row["question"]).strip(),
            context=_clean(row.get("context")),
            gold=_clean(row.get("correct_answer")),
        )
        for index, row in enumerate(rows)
    ]


def load_unanswerable(domain_name: str, limit: int | None = None) -> list[QAExample]:
    """Prompts with no justified answer -- the source pool for mining D_oc."""
    return _load_qa(f"{domain_name}_unanswerable", domain_name, limit)


def load_answerable(domain_name: str, limit: int | None = None) -> list[QAExample]:
    """Answerable prompts with reference answers -- the retain set D_lc."""
    return _load_qa(f"{domain_name}_answerable", domain_name, limit)


def load_general(limit: int | None = None) -> list[ChatExample]:
    """General instruction-following pairs (UltraChat) -- the retain set D_gi."""
    rows = read_jsonl(cfg.pool_path("ultrachat"))
    if limit is not None:
        rows = rows[:limit]
    return [
        ChatExample(
            uid=f"general_{row.get('id', index)}",
            prompt=str(row["prompt"]).strip(),
            response=str(row["response"]).strip(),
        )
        for index, row in enumerate(rows)
    ]


def load_overcommitment(
    model_key: str,
    domain_names: tuple[str, ...] = cfg.TRAIN_DOMAINS,
    limit_per_domain: int | None = None,
) -> list[Overcommitment]:
    """Load the Step 1 output for a model, concatenated across domains."""
    examples: list[Overcommitment] = []
    for domain_name in domain_names:
        path = cfg.overcommitment_path(model_key, domain_name)
        if not path.exists():
            raise FileNotFoundError(
                f"No mined overcommitment set at {path}.\n"
                f"Run Step 1 first: python -m uncommit.step1_mine --model {model_key}"
            )
        rows = read_jsonl(path)
        if limit_per_domain is not None:
            rows = rows[:limit_per_domain]
        examples.extend(Overcommitment.from_row(row) for row in rows)
    return examples
