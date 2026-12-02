#!/usr/bin/env python3
"""Run the three UnCommit training steps end to end.

    python run_pipeline.py --model qwen
    python run_pipeline.py --model gptoss --from-step 2

Each step is also runnable on its own; see the module docstrings:

    python -m uncommit.step1_mine      --model qwen
    python -m uncommit.step2_subspace  --model qwen
    python -m uncommit.step3_train     --model qwen
"""

from __future__ import annotations

import argparse
import time

from uncommit import config as cfg
from uncommit.step1_mine import mine
from uncommit.step2_subspace import estimate
from uncommit.step3_train import train
from uncommit.utils import format_duration, log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=sorted(cfg.MODELS))
    parser.add_argument("--from-step", type=int, default=1, choices=(1, 2, 3),
                        help="Start at this step, reusing earlier artifacts.")
    parser.add_argument("--to-step", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--rank", type=int, default=cfg.HYPER.subspace_rank)
    parser.add_argument("--lambda-retain", type=float, default=None,
                        dest="retain_weight")
    parser.add_argument("--limit", type=int, default=None,
                        help="Overcommitments to mine per domain (Step 1).")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Cap optimiser steps (Step 3).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute the subspace even if one is cached.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    log.info("UnCommit pipeline  model=%s  steps %d-%d",
             args.model, args.from_step, args.to_step)

    if args.from_step <= 1 <= args.to_step:
        mine(args.model, target_commitments=args.limit)

    if args.from_step <= 2 <= args.to_step:
        estimate(args.model, rank=args.rank, overwrite=args.overwrite)

    if args.from_step <= 3 <= args.to_step:
        train(args.model, retain_weight=args.retain_weight, rank=args.rank,
              max_steps=args.max_steps)

    log.info("Pipeline finished in %s", format_duration(time.time() - started))


if __name__ == "__main__":
    main()
