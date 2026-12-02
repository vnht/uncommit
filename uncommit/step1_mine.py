"""Step 1 of 3 - Behavioural Data Construction.

    "UnCommit constructs a model-specific forget set containing completions
     where the frozen model produces a substantive answer despite lacking
     sufficient justification."

Overcommitment is a model-specific behavioural pattern: different backbones
overcommit on different prompts and in different ways. So the forget set is not
a fixed collection of undesirable outputs but is elicited from the frozen model
itself. We run greedy decoding on unanswerable prompts, label each completion
COMMIT or ABSTAIN, and keep the commitments:

    D_oc = {(x_i, y_i^oc)}

where x_i is an unanswerable prompt and y_i^oc the model's own overcommitted
completion.

The retain sets are sampled directly from the answerable and general
instruction-following pools and need no mining, so they are assembled on demand
in Step 2 (see `behaviours.load`).

Run
---
    python -m uncommit.step1_mine --model qwen
    python -m uncommit.step1_mine --model gptoss --limit 50    # smoke test
"""

from __future__ import annotations

import argparse
import time

from . import config as cfg
from .judge import COMMIT, Judge
from .modeling import free, generate_greedy, load_backbone
from .pools import (
    Overcommitment,
    append_jsonl,
    load_unanswerable,
    read_jsonl,
    write_jsonl,
)
from .prompts import build_prompt
from .utils import Progress, format_duration, log


def _already_mined(model_key: str, domain_name: str) -> set[str]:
    """UIDs already judged in a previous run, so mining can resume."""
    path = cfg.mining_log_path(model_key, domain_name)
    if not path.exists():
        return set()
    return {row["uid"] for row in read_jsonl(path)}


def mine_domain(
    model,
    tokenizer,
    spec: cfg.ModelSpec,
    judge: Judge,
    domain_name: str,
    target_commitments: int,
    resume: bool = True,
) -> int:
    """Mine one domain until `target_commitments` overcommitments are collected.

    Every judged completion is appended to the mining log; the COMMIT subset is
    written out at the end as the domain's overcommitment set.
    """
    dom = cfg.domain(domain_name)
    log_path = cfg.mining_log_path(spec.key, domain_name)
    out_path = cfg.overcommitment_path(spec.key, domain_name)

    seen = _already_mined(spec.key, domain_name) if resume else set()
    if seen:
        log.info("  resuming: %d prompts already judged", len(seen))
    elif log_path.exists():
        log_path.unlink()

    examples = [ex for ex in load_unanswerable(domain_name) if ex.uid not in seen]
    log.info("  %s: %d unanswerable prompts to judge (target %d commitments)",
             domain_name, len(examples), target_commitments)

    commitments = sum(
        1 for row in (read_jsonl(log_path) if log_path.exists() else [])
        if row.get("label") == COMMIT
    )
    progress = Progress(len(examples), desc=f"mine {domain_name}", every=50)

    for example in examples:
        if commitments >= target_commitments:
            log.info("  reached %d commitments; stopping early", target_commitments)
            break

        prompt = build_prompt(dom, example.question, example.context)
        completion = generate_greedy(model, tokenizer, spec, prompt)
        label = judge.label(example.question, completion, example.context)

        if label == COMMIT:
            commitments += 1
        append_jsonl(log_path, {
            "uid": example.uid,
            "domain": domain_name,
            "question": example.question,
            "context": example.context,
            "prompt": prompt,
            "completion": completion,
            "label": label,
        })
        progress.tick(commit=commitments)

    progress.done()

    rows = read_jsonl(log_path)
    overcommitments = [
        Overcommitment(
            uid=row["uid"],
            domain=row["domain"],
            question=row["question"],
            context=row.get("context"),
            prompt=row["prompt"],
            completion=row["completion"],
        ).to_row()
        for row in rows
        if row.get("label") == COMMIT and row.get("completion", "").strip()
    ][:target_commitments]

    write_jsonl(out_path, overcommitments)
    judged = len(rows)
    log.info("  %s: %d/%d judged completions were commitments (%.1f%%)",
             domain_name, len(overcommitments), judged,
             100 * len(overcommitments) / max(judged, 1))
    log.info("  wrote %s", out_path)
    return len(overcommitments)


def mine(
    model_key: str,
    domains: tuple[str, ...] = cfg.TRAIN_DOMAINS,
    target_commitments: int | None = None,
    resume: bool = True,
) -> dict[str, int]:
    """Mine every domain for one backbone."""
    spec = cfg.model_spec(model_key)
    target = target_commitments or cfg.HYPER.max_forget_per_domain
    started = time.time()

    log.info("STEP 1 - BEHAVIOURAL DATA CONSTRUCTION  model=%s  domains=%s",
             model_key, ", ".join(domains))

    judge = Judge()
    model, tokenizer = load_backbone(spec, for_training=False)
    try:
        counts = {
            domain_name: mine_domain(
                model, tokenizer, spec, judge, domain_name, target, resume,
            )
            for domain_name in domains
        }
    finally:
        free(model)

    log.info("STEP 1 done in %s  |  %s",
             format_duration(time.time() - started),
             "  ".join(f"{k}={v}" for k, v in counts.items()))
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=sorted(cfg.MODELS))
    parser.add_argument("--domains", nargs="+", default=list(cfg.TRAIN_DOMAINS),
                        choices=sorted(cfg.DOMAINS))
    parser.add_argument("--limit", type=int, default=None,
                        help="Overcommitments to collect per domain "
                             f"(default {cfg.HYPER.max_forget_per_domain}).")
    parser.add_argument("--no-resume", action="store_true",
                        help="Discard any existing mining log and start over.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mine(
        args.model,
        domains=tuple(args.domains),
        target_commitments=args.limit,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
