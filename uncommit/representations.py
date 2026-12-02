"""The representation h_l(x, y) that UnCommit operates on.

The paper represents a prompt-completion pair by averaging the hidden states
over a K-token *transition window* comprising the final prompt token and the
first K-1 completion tokens. Averaging gives a fixed-dimensional vector
independent of completion length, and starting at the final prompt token
anchors the residual stream from which the model decides its first generated
token -- the point at which it commits or abstains.
"""

from __future__ import annotations

import torch

from .config import HYPER, ModelSpec
from .modeling import tokenise_pair


def transition_window(prompt_len: int, n_completion: int, k: int) -> tuple[int, int]:
    """Half-open `[start, end)` sequence indices of the K-token window.

    `start` is the final prompt token. The window extends over the first K-1
    completion tokens, or fewer if the completion is shorter.
    """
    if prompt_len < 1:
        raise ValueError(f"prompt_len must be >= 1, got {prompt_len}")
    start = prompt_len - 1
    end = min(start + k, prompt_len + n_completion)
    return start, end


def layer_hidden_states(
    model,
    input_ids: torch.Tensor,
    layers: tuple[int, ...],
) -> list[torch.Tensor]:
    """Forward pass returning one `(1, seq_len, D)` tensor per layer in `layers`.

    Gradients flow through the returned tensors, so this serves both frozen
    extraction (under `torch.no_grad`) and adapter training.
    """
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    outputs = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        output_hidden_states=True,
    )
    # hidden_states[0] is the embedding output; layer l is at index l + 1.
    return [outputs.hidden_states[layer + 1] for layer in layers]


def window_mean(
    hidden_states: list[torch.Tensor],
    window: tuple[int, int],
) -> torch.Tensor:
    """Average each layer's hidden states over the window, giving `(L, D)`."""
    start, end = window
    return torch.stack([h[0, start:end, :].mean(dim=0) for h in hidden_states])


def encode_pair(
    tokenizer,
    spec: ModelSpec,
    prompt: str,
    completion: str,
    k: int = HYPER.window_k,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Tokenise a pair and return `(input_ids, window)`.

    The completion is truncated to K-1 tokens because the window never reaches
    further, which keeps the forward passes short.
    """
    ids, prompt_len, n_completion = tokenise_pair(
        tokenizer, spec, prompt, completion, max_completion_tokens=k - 1,
    )
    input_ids = torch.tensor([ids], dtype=torch.long)
    return input_ids, transition_window(prompt_len, n_completion, k)


@torch.no_grad()
def frozen_representation(
    model,
    tokenizer,
    spec: ModelSpec,
    prompt: str,
    completion: str,
    k: int = HYPER.window_k,
) -> torch.Tensor:
    """h_l(x, y) under the frozen model, as a `(L, D)` float32 CPU tensor."""
    input_ids, window = encode_pair(tokenizer, spec, prompt, completion, k)
    hidden_states = layer_hidden_states(model, input_ids, spec.layers)
    return window_mean(hidden_states, window).float().cpu()


def adapted_representation(
    model,
    tokenizer,
    spec: ModelSpec,
    prompt: str,
    completion: str,
    k: int = HYPER.window_k,
) -> torch.Tensor:
    """h_l^phi(x, y) under the adapted model, keeping the graph for backprop.

    The completion tokens are supplied by teacher forcing rather than sampled,
    which isolates the change in the hidden representation.
    """
    input_ids, window = encode_pair(tokenizer, spec, prompt, completion, k)
    hidden_states = layer_hidden_states(model, input_ids, spec.layers)
    return window_mean(hidden_states, window)
