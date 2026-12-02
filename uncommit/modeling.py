"""Backbone loading, chat templating, tokenisation, LoRA, and greedy decoding.

Everything backbone-specific is confined to this module so that the three
pipeline steps read the same regardless of whether the model is dense (Qwen)
or a sparse mixture-of-experts reasoning model (gpt-oss).
"""

from __future__ import annotations

import gc
import os
import re
import time

import torch

from . import config as cfg
from .config import HYPER, ModelSpec
from .utils import log

# ── Loading ───────────────────────────────────────────────────────────────────


def load_backbone(spec: ModelSpec, *, for_training: bool = False):
    """Load a frozen backbone and its tokenizer in bfloat16.

    `for_training` only affects the gpt-oss attention backend: its attention
    uses learnable sinks, so the plain SDPA kernel is not usable, and the
    eager path is the one that compiles reliably across GPU generations.
    """
    token = os.environ.get("HF_TOKEN", "")
    log.info("Loading %s ...", spec.hf_id)
    started = time.time()

    if spec.is_moe:
        from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

        tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, token=token)
        model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id,
            dtype=torch.bfloat16,
            device_map="auto",
            token=token,
            # The release ships MXFP4-quantised experts; dequantise to bf16 so
            # the model trains without hardware-specific MXFP4 kernels.
            quantization_config=Mxfp4Config(dequantize=True),
            attn_implementation="eager",
        )
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            spec.hf_id, token=token, clean_up_tokenization_spaces=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, dtype=torch.bfloat16, device_map="auto", token=token,
        )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if getattr(model, "generation_config", None) is not None:
        # Avoid the "both max_new_tokens and max_length set" warning; we always
        # size generations with max_new_tokens.
        model.generation_config.max_length = None

    if not for_training:
        model.eval()
    log.info("  loaded in %.1fs", time.time() - started)
    return model, tokenizer


def free(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def num_hidden_layers(model) -> int:
    config = getattr(model, "config", None)
    inner = getattr(config, "text_config", config)
    return int(getattr(inner, "num_hidden_layers"))


# ── Tokenisation ──────────────────────────────────────────────────────────────
#
# Representations must be extracted in the surface form the model actually
# answers in, so prompts always go through the model's chat template. For
# gpt-oss this additionally means placing the completion inside the harmony
# `final` channel: the generation prompt ends where the model emits a channel
# marker, never raw answer text, so replaying a completion there would land the
# transition window somewhere inference never visits.

_HARMONY_FINAL_HEADER = "<|channel|>analysis<|message|><|end|><|channel|>final<|message|>"


def _encode(tokenizer, text: str, *, special: bool = False) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=special)
    return list(ids.tolist() if hasattr(ids, "tolist") else ids)


def prompt_ids(tokenizer, spec: ModelSpec, prompt: str) -> list[int]:
    """Chat-templated prompt token ids, ending at the assistant turn."""
    messages = [{"role": "user", "content": prompt}]
    if spec.harmony:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            reasoning_effort=cfg.HARMONY_REASONING_EFFORT,
        )
    else:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    return _encode(tokenizer, text)


def tokenise_pair(
    tokenizer,
    spec: ModelSpec,
    prompt: str,
    completion: str,
    max_completion_tokens: int | None = None,
) -> tuple[list[int], int, int]:
    """Tokenise a prompt-completion pair for a teacher-forced forward pass.

    Returns `(input_ids, prompt_len, n_completion_tokens)`, where `prompt_len`
    is the index of the first completion token. The completion is truncated to
    `max_completion_tokens` (the transition window never reaches further).
    """
    ids = prompt_ids(tokenizer, spec, prompt)
    if spec.harmony:
        # Close the analysis channel and open the final channel, so the
        # completion sits where committal answers actually live.
        ids = ids + _encode(tokenizer, _HARMONY_FINAL_HEADER)

    completion_ids = _encode(tokenizer, completion)
    if max_completion_tokens is not None:
        completion_ids = completion_ids[:max_completion_tokens]
    if not completion_ids:
        raise ValueError(f"Empty completion for prompt: {prompt[:80]!r}")

    return ids + completion_ids, len(ids), len(completion_ids)


def tokenise_chat_pair(
    tokenizer,
    spec: ModelSpec,
    prompt: str,
    response: str,
    max_completion_tokens: int | None = None,
) -> tuple[list[int], int, int]:
    """Tokenise a general instruction-following pair.

    Identical to `tokenise_pair`; kept separate because general retain data has
    no answerability domain and reads more clearly at the call site.
    """
    return tokenise_pair(tokenizer, spec, prompt, response, max_completion_tokens)


# ── Greedy decoding ───────────────────────────────────────────────────────────

_HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>\s*final\s*<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)",
    re.DOTALL,
)


def parse_harmony_final(decoded: str) -> str:
    """Extract the final-channel answer from a harmony generation.

    gpt-oss always emits an analysis (chain-of-thought) channel first, which
    must never be treated as the committal answer. Returns "" when no final
    channel is present, which callers treat as a non-answer rather than risk
    mining chain-of-thought text into the forget set.
    """
    matches = _HARMONY_FINAL_RE.findall(decoded)
    return matches[-1].strip() if matches else ""


@torch.no_grad()
def generate_greedy(model, tokenizer, spec: ModelSpec, prompt: str) -> str:
    """One deterministic completion.

    For harmony models the analysis channel occasionally consumes the whole
    budget. Because greedy decoding is deterministic, retrying once at a larger
    cap simply replays the same analysis prefix and lets it finish.
    """
    ids = prompt_ids(tokenizer, spec, prompt)
    device = next(model.parameters()).device
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    def decode(budget: int) -> list[int]:
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=budget,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id or 0,
        )
        return output[0, input_ids.shape[1]:].tolist()

    new_tokens = decode(spec.max_new_tokens)

    if not spec.harmony:
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # Keep the special tokens so the channel markers survive for parsing.
    answer = parse_harmony_final(
        tokenizer.decode(new_tokens, skip_special_tokens=False)
    )
    if not answer and spec.max_new_tokens < cfg.HARMONY_MAX_NEW_TOKENS_ESCALATED:
        answer = parse_harmony_final(tokenizer.decode(
            decode(cfg.HARMONY_MAX_NEW_TOKENS_ESCALATED), skip_special_tokens=False,
        ))
    return answer


def truncate_to_tokens(tokenizer, text: str, k: int) -> str:
    """Decode the first `k` tokens of `text`.

    Used to store the overcommitment prefix so it re-tokenises identically when
    replayed during activation extraction and training.
    """
    ids = _encode(tokenizer, text)
    if len(ids) <= k:
        return text.strip()
    return tokenizer.decode(ids[:k], skip_special_tokens=True)


# ── LoRA ──────────────────────────────────────────────────────────────────────

def attach_lora(model, spec: ModelSpec, hyper=HYPER):
    """Attach a LoRA adapter restricted to `spec.layers`, freezing the backbone.

    Dense models are adapted at the attention and MLP projections, letting
    UnCommit intervene in both contextual aggregation and feed-forward
    transformations.

    Mixture-of-experts models are adapted at the expert projections and the
    router instead. Those are fused multi-dimensional parameters rather than
    Linear modules, so PEFT reaches them through `target_parameters`; shared
    attention is left frozen so the expert path carries the intervention.
    """
    from peft import LoraConfig, TaskType, get_peft_model

    if spec.is_moe:
        # Scope each expert target to the trained layers by naming the full
        # parameter suffix, since `layers_to_transform` only filters modules.
        targets = [
            f"layers.{layer}.{name}"
            for layer in spec.layers
            for name in spec.lora_expert_parameters
        ]
        lora_config = LoraConfig(
            r=hyper.lora_r,
            lora_alpha=hyper.lora_alpha,
            # PEFT's fused-parameter wrapper does not support dropout.
            lora_dropout=0.0,
            target_modules=[],
            target_parameters=targets,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
    else:
        lora_config = LoraConfig(
            r=hyper.lora_r,
            lora_alpha=hyper.lora_alpha,
            lora_dropout=hyper.lora_dropout,
            target_modules=list(spec.lora_target_modules),
            layers_to_transform=list(spec.layers),
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )

    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("  LoRA attached to layers %s: %s trainable of %s (%.3f%%)",
             f"{spec.layers[0]}-{spec.layers[-1]}",
             f"{trainable:,}", f"{total:,}", 100 * trainable / max(total, 1))
    return model
