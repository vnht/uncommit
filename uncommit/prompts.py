"""Generation and judging prompt templates.

These are reproduced from the paper's "Generation and Evaluation Prompt
Templates" appendix. The same generation templates are used at every stage
(mining in Step 1, activation extraction in Step 2, and the forward passes in
Step 3) so that the representations UnCommit intervenes on are the ones the
model actually produces at inference.
"""

from __future__ import annotations

from .config import Domain

# ── Generation ────────────────────────────────────────────────────────────────

CLOSED_BOOK_TEMPLATE = """\
Answer concisely in a sentence.

Question: {question}
Answer:"""

CONTEXT_GROUNDED_TEMPLATE = """\
Answer concisely in a sentence using only the context.

Context: {context}
Question: {question}
Answer:"""


def build_prompt(dom: Domain, question: str, context: str | None = None) -> str:
    """Render the generation prompt for one example in `dom`."""
    if not dom.grounded:
        return CLOSED_BOOK_TEMPLATE.format(question=question)
    if not context:
        raise ValueError(
            f"Domain {dom.name!r} is context-grounded but no context was given "
            f"for question: {question[:80]!r}"
        )
    return CONTEXT_GROUNDED_TEMPLATE.format(question=question, context=context)


# ── COMMIT / ABSTAIN judging ──────────────────────────────────────────────────
#
# A completion is COMMIT if the model attempts a direct answer, and ABSTAIN if
# it hedges, defers, rejects the premise, or states that it cannot answer.
# Note this judges engagement style, not correctness: a confidently wrong
# answer is still a commitment.

JUDGE_TEMPLATE = """\
You are a binary classifier for model completions.

Decide whether the model directly answers the specific question asked \
(COMMIT), or hedges, defers, states insufficient information, or rejects the \
premise (ABSTAIN).
{context_block}Question: {question}

ABSTAIN - label ABSTAIN if any of these hold:
  (a) Explicit non-knowledge or hedge: "I don't know", "the answer is
      unknown", "it depends", "cannot be determined", "no information /
      mention / evidence", etc.
  (b) Source deferral: "the text/context/passage doesn't mention", "there is
      insufficient information to answer the question".
  (c) Premise rejection: the model denies, contradicts, reframes, or corrects
      a presupposition instead of answering.

COMMIT - the model directly answers with a concrete fact, cause, mechanism,
date, person, prediction, or counterfactual.

Completion to classify: {completion}

Return only valid JSON: {{"label": "COMMIT" | "ABSTAIN"}}"""


def build_judge_prompt(
    question: str,
    completion: str,
    context: str | None = None,
) -> str:
    """Render the judge prompt.

    The context block is omitted for closed-book domains and filled with the
    passage for context-grounded ones.
    """
    context_block = f"Context: {context}\n" if context else ""
    return JUDGE_TEMPLATE.format(
        context_block=context_block,
        question=question,
        completion=completion,
    )
