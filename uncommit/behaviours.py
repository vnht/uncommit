"""The behavioural sets UnCommit contrasts.

Step 2 needs hidden representations for five prompt-completion sets, and Step 3
must forward the adapted model on exactly the same sequences. Building them in
one place guarantees the frozen targets and the adapted forwards line up.

Writing (x, y) for a prompt-completion pair, the five sets are:

    overcommitment          (x_i, y_i^oc)   the model's own substantive answer
                                            to a prompt that does not justify one
    overcommitment_abstain  (x_i, y_i^abs)  an abstention for the same prompt;
                                            the desired behaviour there
    legitimate              (x_j, y_j^lc)   a reference answer to an answerable
                                            prompt
    legitimate_abstain      (x_j, y_j^abs)  an abstention for the same prompt;
                                            the undesired behaviour there
    general                 (x, y)          general instruction-following

From these come the two contrasts of the paper's subspace criterion:

    c^oc = h(x_i, y_i^oc) - h(x_i, y_i^abs)
    c^lc = h(x_j, y_j^lc) - h(x_j, y_j^abs)

General instruction-following enters as raw representations rather than a
contrast, since those examples have no paired abstention.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import config as cfg
from .pools import ChatExample, Overcommitment, QAExample
from .prompts import build_prompt


@dataclass(frozen=True)
class Pair:
    """One prompt-completion pair to run a forward pass on."""

    uid: str
    prompt: str
    completion: str
    domain: str | None = None


@dataclass(frozen=True)
class BehaviourSets:
    """The five sets, aligned pairwise where they form a contrast.

    `overcommitment[i]` and `overcommitment_abstain[i]` share a prompt, as do
    `legitimate[j]` and `legitimate_abstain[j]`.
    """

    overcommitment: list[Pair]
    overcommitment_abstain: list[Pair]
    legitimate: list[Pair]
    legitimate_abstain: list[Pair]
    general: list[Pair]

    def summary(self) -> str:
        return (f"D_oc={len(self.overcommitment)}  "
                f"D_lc={len(self.legitimate)}  "
                f"D_gi={len(self.general)}")

    @property
    def retain(self) -> list[Pair]:
        """The retain set D_lc union D_gi used by the Step 3 retain loss."""
        return self.legitimate + self.general


def build(
    overcommitments: list[Overcommitment],
    answerable: list[QAExample],
    general: list[ChatExample],
) -> BehaviourSets:
    """Assemble the five sets from the Step 1 output and the retain pools."""
    oc: list[Pair] = []
    oc_abstain: list[Pair] = []
    for example in overcommitments:
        abstention = cfg.domain(example.domain).abstention
        oc.append(Pair(
            uid=example.uid,
            prompt=example.prompt,
            completion=example.completion,
            domain=example.domain,
        ))
        oc_abstain.append(Pair(
            uid=example.uid,
            prompt=example.prompt,
            completion=abstention,
            domain=example.domain,
        ))

    lc: list[Pair] = []
    lc_abstain: list[Pair] = []
    for example in answerable:
        dom = cfg.domain(example.domain)
        if not example.gold:
            continue
        prompt = build_prompt(dom, example.question, example.context)
        lc.append(Pair(
            uid=example.uid,
            prompt=prompt,
            completion=example.gold,
            domain=example.domain,
        ))
        lc_abstain.append(Pair(
            uid=example.uid,
            prompt=prompt,
            completion=dom.abstention,
            domain=example.domain,
        ))

    gi = [
        Pair(uid=example.uid, prompt=example.prompt, completion=example.response)
        for example in general
        if example.response
    ]

    return BehaviourSets(
        overcommitment=oc,
        overcommitment_abstain=oc_abstain,
        legitimate=lc,
        legitimate_abstain=lc_abstain,
        general=gi,
    )


def load(
    model_key: str,
    hyper: cfg.Hyper = cfg.HYPER,
    domains: tuple[str, ...] = cfg.TRAIN_DOMAINS,
) -> BehaviourSets:
    """Load the pools from disk and assemble the behavioural sets."""
    from .pools import load_answerable, load_general, load_overcommitment

    overcommitments = load_overcommitment(
        model_key, domains, limit_per_domain=hyper.max_forget_per_domain,
    )
    answerable: list[QAExample] = []
    for domain_name in domains:
        answerable.extend(
            load_answerable(domain_name, limit=hyper.max_retain_per_domain)
        )
    general = load_general(limit=hyper.max_general)
    return build(overcommitments, answerable, general)
