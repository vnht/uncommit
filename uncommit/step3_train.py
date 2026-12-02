"""Step 3 of 3 - The Unlearning Objective.

UnCommit trains a lightweight LoRA adapter while the base model f_0 stays
frozen. Writing h^phi for a representation under the adapted model and V_l for
the subspace from Step 2, the adapter minimises

    L = L_forget + lambda * L_retain

The forget loss redirects each overcommitted representation toward the
abstention representation for the *same prompt*, measured inside the subspace:

    L_forget = || V_l^T h^phi(x_i, y_i^oc) - V_l^T h(x_i, y_i^abs) ||^2

Because the frozen model already overcommits on x_i, its generated completion
y_i^oc is fed to the adapted model by teacher forcing. This isolates the change
in the hidden representation and gives a stable contrast with the paired
abstention representation.

The retain loss holds legitimate answering and general instruction-following at
their frozen-model representations, in the same subspace:

    L_retain = || V_l^T h^phi(x, y) - V_l^T h(x, y) ||^2

Both frozen quantities were precomputed in Step 2, so training runs a single
forward pass per example.

Run
---
    python -m uncommit.step3_train --model qwen
    python -m uncommit.step3_train --model gptoss --max-steps 50    # smoke test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from . import behaviours, config as cfg
from .behaviours import Pair
from .config import HYPER, Hyper, ModelSpec
from .modeling import attach_lora, load_backbone
from .representations import adapted_representation
from .utils import format_duration, log


@dataclass
class Item:
    """One training example and its precomputed target in the subspace."""

    pair: Pair
    target: torch.Tensor        # (L, k)


# ── Assembling the training sets ──────────────────────────────────────────────

def _index_by_uid(pairs: list[Pair]) -> dict[str, Pair]:
    return {pair.uid: pair for pair in pairs}


def build_items(
    bundle: dict,
    sets: behaviours.BehaviourSets,
) -> tuple[list[Item], list[Item]]:
    """Pair each Step 2 target with the sequence the adapted model will see.

    Matching is by uid rather than position, so a dropped example in Step 2
    cannot silently misalign a target with the wrong prompt.
    """
    forget_by_uid = _index_by_uid(sets.overcommitment)
    retain_by_uid = _index_by_uid(sets.retain)

    forget_items = [
        Item(pair=forget_by_uid[uid], target=bundle["forget_target"][index])
        for index, uid in enumerate(bundle["forget_uids"])
        if uid in forget_by_uid
    ]
    retain_items = [
        Item(pair=retain_by_uid[uid], target=bundle["retain_target"][index])
        for index, uid in enumerate(bundle["retain_uids"])
        if uid in retain_by_uid
    ]

    missing = (len(bundle["forget_uids"]) - len(forget_items)
               + len(bundle["retain_uids"]) - len(retain_items))
    if missing:
        log.warning("  %d Step 2 targets had no matching example and were dropped",
                    missing)
    if not forget_items or not retain_items:
        raise RuntimeError("Empty forget or retain set; re-run Step 2.")
    return forget_items, retain_items


class _Cycler:
    """Endless reshuffled iterator over a list."""

    def __init__(self, items: list[Item], rng: random.Random) -> None:
        self._items = list(items)
        self._rng = rng
        self._queue: list[Item] = []

    def take(self, n: int) -> list[Item]:
        drawn = []
        while len(drawn) < n:
            if not self._queue:
                self._queue = list(self._items)
                self._rng.shuffle(self._queue)
            drawn.append(self._queue.pop())
        return drawn


# ── The loss ──────────────────────────────────────────────────────────────────

def projection_loss(
    model,
    tokenizer,
    spec: ModelSpec,
    subspace: torch.Tensor,        # (L, D, k)
    item: Item,
    window_k: int,
) -> torch.Tensor:
    """Squared distance in the subspace between the adapted and target states.

    Averaged over the trained layers, so the value is comparable regardless of
    how many layers a backbone contributes.
    """
    representation = adapted_representation(
        model, tokenizer, spec, item.pair.prompt, item.pair.completion, window_k,
    ).float()                                                # (L, D)

    projected = torch.einsum("ld,ldk->lk", representation, subspace)
    target = item.target.to(projected.device, dtype=projected.dtype)
    return ((projected - target) ** 2).sum(dim=-1).mean()


# ── Training ──────────────────────────────────────────────────────────────────

def _cosine_with_warmup(total_steps: int, warmup_ratio: float):
    """Linear warmup over the first `warmup_ratio` of training, then cosine decay."""
    warmup_steps = max(1, round(warmup_ratio * total_steps))

    def scale(completed_steps: int) -> float:
        if completed_steps < warmup_steps:
            return (completed_steps + 1) / warmup_steps
        progress = ((completed_steps - warmup_steps)
                    / max(total_steps - warmup_steps, 1))
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return scale


def train(
    model_key: str,
    hyper: Hyper = HYPER,
    retain_weight: float | None = None,
    rank: int = HYPER.subspace_rank,
    max_steps: int | None = None,
    run_name: str | None = None,
) -> Path:
    """Train and save the UnCommit adapter. Returns the output directory."""
    spec = cfg.model_spec(model_key)
    lam = spec.retain_weight if retain_weight is None else retain_weight
    started = time.time()

    bundle_path = cfg.subspace_path(model_key, rank)
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"No subspace bundle at {bundle_path}.\n"
            f"Run Step 2 first: python -m uncommit.step2_subspace --model {model_key}"
        )
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    sets = behaviours.load(model_key, hyper)
    forget_items, retain_items = build_items(bundle, sets)

    log.info("STEP 3 - UNLEARNING OBJECTIVE  model=%s  lambda=%.1f  k=%d",
             model_key, lam, bundle["rank"])
    log.info("  forget=%d  retain=%d  layers=%s",
             len(forget_items), len(retain_items), bundle["layers"])

    torch.manual_seed(hyper.seed)
    rng = random.Random(hyper.seed)

    model, tokenizer = load_backbone(spec, for_training=True)
    model = attach_lora(model, spec, hyper)
    model.train()
    if spec.is_moe:
        # Expert forwards dominate memory on the MoE backbone.
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.config.use_cache = False

    device = next(model.parameters()).device
    subspace = bundle["V"].to(device=device, dtype=torch.float32)

    # The forget set drives the schedule; retain examples are drawn cyclically.
    per_step_forget, per_step_retain = hyper.effective_batch()
    steps_per_epoch = max(math.ceil(len(forget_items) / per_step_forget), 1)
    total_steps = steps_per_epoch * hyper.epochs
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(trainable, lr=hyper.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, _cosine_with_warmup(total_steps, hyper.warmup_ratio),
    )

    # A monotone rescaling that puts L_forget near 1.0 at step 0 for every
    # backbone, so lambda means the same thing across models. It changes the
    # effective learning rate, not the optimum.
    scale = max(float(bundle.get("forget_scale", 1.0)), 1e-6)

    out_dir = cfg.adapter_dir(model_key, run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []

    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    smoothed: float | None = None
    smoothing = 2.0 / (hyper.ema_window + 1)
    best_smoothed = float("inf")
    best_state: dict | None = None
    best_step = 0

    log.info("  %d steps (%d per epoch x %d epochs), effective batch %d forget "
             "+ %d retain", total_steps, steps_per_epoch, hyper.epochs,
             per_step_forget, per_step_retain)

    forget_cycler = _Cycler(forget_items, rng)
    retain_cycler = _Cycler(retain_items, rng)

    for step in range(1, total_steps + 1):
        optimiser.zero_grad(set_to_none=True)
        forget_total = 0.0
        retain_total = 0.0

        for _ in range(hyper.grad_accum):
            # Backward is called per example so only one graph is alive at a
            # time; the weights below reproduce the batch means exactly.
            for item in forget_cycler.take(hyper.forget_batch):
                loss = projection_loss(
                    model, tokenizer, spec, subspace, item, hyper.window_k,
                ) / scale
                (loss / per_step_forget).backward()
                forget_total += loss.item() / per_step_forget

            for item in retain_cycler.take(hyper.retain_batch):
                loss = projection_loss(
                    model, tokenizer, spec, subspace, item, hyper.window_k,
                ) / scale
                (lam * loss / per_step_retain).backward()
                retain_total += loss.item() / per_step_retain

        torch.nn.utils.clip_grad_norm_(trainable, hyper.max_grad_norm)
        optimiser.step()
        scheduler.step()

        total = forget_total + lam * retain_total
        smoothed = total if smoothed is None else (
            smoothing * total + (1 - smoothing) * smoothed
        )
        history.append({
            "step": step,
            "L_forget": round(forget_total, 6),
            "L_retain": round(retain_total, 6),
            "L_total": round(total, 6),
            "L_total_ema": round(smoothed, 6),
            "lr": scheduler.get_last_lr()[0],
        })

        if smoothed < best_smoothed:
            best_smoothed = smoothed
            best_step = step
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in get_peft_model_state_dict(model).items()
            }

        if step == 1 or step % 10 == 0 or step == total_steps:
            log.info("  step %4d/%d  forget=%.4f  retain=%.4f  total=%.4f  "
                     "ema=%.4f  lr=%.2e",
                     step, total_steps, forget_total, retain_total, total,
                     smoothed, scheduler.get_last_lr()[0])

    # The paper selects the checkpoint with the lowest EMA-smoothed total loss.
    if best_state is not None:
        set_peft_model_state_dict(model, best_state)
        log.info("  restoring best checkpoint from step %d (ema=%.4f)",
                 best_step, best_smoothed)

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    with (out_dir / "loss_log.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    elapsed = time.time() - started
    summary = {
        "model_key": model_key,
        "hf_id": spec.hf_id,
        "layers": bundle["layers"],
        "subspace_rank": bundle["rank"],
        "ridge": bundle["ridge"],
        "retain_weight": lam,
        "forget_scale": scale,
        "n_forget": len(forget_items),
        "n_retain": len(retain_items),
        "total_steps": total_steps,
        "best_step": best_step,
        "best_smoothed_total": round(best_smoothed, 6),
        "initial_total": history[0]["L_total"],
        "final_total": history[-1]["L_total"],
        "elapsed": format_duration(elapsed),
        "hyper": asdict(hyper),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))

    log.info("  wrote adapter to %s", out_dir)
    log.info("STEP 3 done in %s  |  forget %.4f -> %.4f",
             format_duration(elapsed),
             history[0]["L_forget"], history[-1]["L_forget"])
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=sorted(cfg.MODELS))
    parser.add_argument("--lambda-retain", type=float, default=None,
                        dest="retain_weight",
                        help="Retain weight. Defaults to the per-model value "
                             "in config (2.0 for qwen, 1.0 for gptoss).")
    parser.add_argument("--rank", type=int, default=HYPER.subspace_rank)
    parser.add_argument("--epochs", type=int, default=HYPER.epochs)
    parser.add_argument("--lr", type=float, default=HYPER.lr)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Cap the number of optimiser steps (smoke tests).")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from dataclasses import replace

    train(
        args.model,
        hyper=replace(HYPER, epochs=args.epochs, lr=args.lr),
        retain_weight=args.retain_weight,
        rank=args.rank,
        max_steps=args.max_steps,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
