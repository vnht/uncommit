"""Unit tests for the UnCommit training pipeline.

These cover the parts that can be checked without downloading a backbone: the
transition window, the subspace solver, the training-item wiring, the loss
path (against a stub model), and the learning-rate schedule.

    python -m pytest tests -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from uncommit import config as cfg
from uncommit.behaviours import BehaviourSets, Pair
from uncommit.representations import transition_window, window_mean
from uncommit.step2_subspace import _project, _solve_layer
from uncommit.step3_train import (
    Item,
    _Cycler,
    _cosine_with_warmup,
    build_items,
    projection_loss,
)


# ── Representation ────────────────────────────────────────────────────────────

def test_window_is_final_prompt_token_plus_k_minus_one_completion_tokens():
    start, end = transition_window(prompt_len=10, n_completion=7, k=8)
    assert (start, end) == (9, 17)
    assert end - start == 8


def test_window_clips_to_a_short_completion():
    start, end = transition_window(prompt_len=10, n_completion=3, k=8)
    assert (start, end) == (9, 13)


def test_window_mean_averages_over_the_window_only():
    hidden = [torch.arange(12, dtype=torch.float32).reshape(1, 6, 2)]
    averaged = window_mean(hidden, (2, 4))
    expected = hidden[0][0, 2:4, :].mean(dim=0)
    assert torch.allclose(averaged[0], expected)


# ── Step 2: subspace estimation ───────────────────────────────────────────────

@pytest.fixture
def planted_contrasts():
    """Contrasts with a known 2-D overcommitment structure.

    Overcommitment varies along two private directions plus three directions it
    shares with legitimate commitment. A correct solve keeps the private pair
    and rejects the shared ones.
    """
    rng = np.random.default_rng(0)
    dimension, n = 128, 400

    private = rng.normal(size=(2, dimension))
    private /= np.linalg.norm(private, axis=1, keepdims=True)
    shared = rng.normal(size=(3, dimension))
    shared /= np.linalg.norm(shared, axis=1, keepdims=True)

    contrast_oc = (rng.normal(size=(n, 2)) @ private * 5.0
                   + rng.normal(size=(n, 3)) @ shared
                   + 0.1 * rng.normal(size=(n, dimension)))
    contrast_lc = (rng.normal(size=(n, 3)) @ shared
                   + 0.1 * rng.normal(size=(n, dimension)))
    general = rng.normal(size=(n, dimension))
    return contrast_oc, contrast_lc, general, private, shared


def test_subspace_isolates_overcommitment_and_rejects_shared_directions(
    planted_contrasts,
):
    contrast_oc, contrast_lc, general, private, shared = planted_contrasts
    subspace, gamma, diagnostics = _solve_layer(
        contrast_oc, contrast_lc, general,
        rank=2, ridge=1e-3, retain_basis_rank=256,
    )

    # The spectrum should show exactly the two planted directions.
    assert gamma[0] > 10 * abs(gamma[-1]) or gamma[1] > 1.0

    basis, _ = np.linalg.qr(subspace)
    captured_private = np.linalg.norm(basis.T @ private.T, axis=0) ** 2
    captured_shared = np.linalg.norm(basis.T @ shared.T, axis=0) ** 2

    assert captured_private.min() > 0.5, "private overcommitment axes not captured"
    assert captured_shared.max() < 0.1, "shared answer-generation axes leaked in"
    assert diagnostics["oc_over_lc"] > 10.0


def test_subspace_columns_are_unit_norm(planted_contrasts):
    contrast_oc, contrast_lc, general, _, _ = planted_contrasts
    subspace, _, _ = _solve_layer(
        contrast_oc, contrast_lc, general,
        rank=4, ridge=1e-3, retain_basis_rank=256,
    )
    assert np.allclose(np.linalg.norm(subspace, axis=0), 1.0)


def test_projection_shapes():
    activations = torch.randn(7, 3, 16)          # (N, L, D)
    subspace = torch.randn(3, 16, 4)             # (L, D, k)
    assert _project(activations, subspace).shape == (7, 3, 4)


def test_projection_matches_an_explicit_matmul():
    activations = torch.randn(2, 3, 16)
    subspace = torch.randn(3, 16, 4)
    projected = _project(activations, subspace)
    assert torch.allclose(projected[1, 2], activations[1, 2] @ subspace[2], atol=1e-5)


# ── Step 3: training wiring ───────────────────────────────────────────────────

def _pair(uid: str) -> Pair:
    return Pair(uid=uid, prompt=f"prompt {uid}", completion=f"answer {uid}",
                domain="kuq")


def test_build_items_matches_targets_by_uid_not_position():
    sets = BehaviourSets(
        overcommitment=[_pair("a"), _pair("b")],
        overcommitment_abstain=[],
        legitimate=[_pair("c")],
        legitimate_abstain=[],
        general=[_pair("d")],
    )
    bundle = {
        # Deliberately reversed relative to the set order.
        "forget_uids": ["b", "a"],
        "forget_target": torch.tensor([[[1.0]], [[2.0]]]),
        "retain_uids": ["d", "c"],
        "retain_target": torch.tensor([[[3.0]], [[4.0]]]),
    }
    forget_items, retain_items = build_items(bundle, sets)

    assert [item.pair.uid for item in forget_items] == ["b", "a"]
    assert forget_items[0].target.item() == 1.0     # "b" keeps its own target
    assert [item.pair.uid for item in retain_items] == ["d", "c"]
    assert retain_items[0].target.item() == 3.0


def test_build_items_drops_targets_with_no_matching_example():
    sets = BehaviourSets(
        overcommitment=[_pair("a")], overcommitment_abstain=[],
        legitimate=[_pair("c")], legitimate_abstain=[], general=[],
    )
    bundle = {
        "forget_uids": ["a", "ghost"],
        "forget_target": torch.zeros(2, 1, 1),
        "retain_uids": ["c"],
        "retain_target": torch.zeros(1, 1, 1),
    }
    forget_items, _ = build_items(bundle, sets)
    assert [item.pair.uid for item in forget_items] == ["a"]


def test_build_items_rejects_an_empty_set():
    sets = BehaviourSets([], [], [], [], [])
    bundle = {"forget_uids": [], "forget_target": torch.zeros(0, 1, 1),
              "retain_uids": [], "retain_target": torch.zeros(0, 1, 1)}
    with pytest.raises(RuntimeError, match="Empty forget or retain set"):
        build_items(bundle, sets)


def test_cycler_reshuffles_and_never_runs_dry():
    items = [Item(pair=_pair(str(i)), target=torch.zeros(1)) for i in range(3)]
    cycler = _Cycler(items, __import__("random").Random(0))
    drawn = [item.pair.uid for _ in range(4) for item in cycler.take(2)]
    assert len(drawn) == 8
    # Eight draws from a pool of three must revisit every example.
    assert set(drawn) == {"0", "1", "2"}


# ── Step 3: the loss ──────────────────────────────────────────────────────────

class _StubModel(torch.nn.Module):
    """Model whose hidden states are a trainable linear function of the input.

    Enough to exercise the loss path: shapes, projection, and gradient flow.
    """

    def __init__(self, n_layers: int, dimension: int) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(100, dimension)
        self.scale = torch.nn.Parameter(torch.ones(dimension))
        self.n_layers = n_layers

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        base = self.embedding(input_ids) * self.scale
        return SimpleNamespace(
            hidden_states=tuple(base * (i + 1) for i in range(self.n_layers + 1)),
        )


class _StubTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, messages, **_kwargs) -> str:
        return f"<user>{messages[0]['content']}<assistant>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(ord(c) % 90) + 1 for c in text][:40]


def test_projection_loss_is_zero_at_the_target_and_positive_away_from_it():
    spec = cfg.model_spec("qwen")
    layers = (0, 1)
    spec = type(spec)(**{**spec.__dict__, "layers": layers})
    dimension, rank = 8, 3

    model = _StubModel(n_layers=max(layers) + 1, dimension=dimension)
    tokenizer = _StubTokenizer()
    subspace = torch.randn(len(layers), dimension, rank)
    pair = Pair(uid="x", prompt="a question", completion="an answer", domain="kuq")

    # Target taken from the model's own current state -> loss must vanish.
    from uncommit.representations import adapted_representation
    with torch.no_grad():
        current = adapted_representation(
            model, tokenizer, spec, pair.prompt, pair.completion, k=8,
        ).float()
        target = torch.einsum("ld,ldk->lk", current, subspace)

    at_target = projection_loss(model, tokenizer, spec, subspace,
                                Item(pair, target), window_k=8)
    away = projection_loss(model, tokenizer, spec, subspace,
                           Item(pair, target + 1.0), window_k=8)

    assert at_target.item() == pytest.approx(0.0, abs=1e-6)
    assert away.item() > 0.0


def test_projection_loss_backpropagates_to_the_adapter():
    spec = cfg.model_spec("qwen")
    spec = type(spec)(**{**spec.__dict__, "layers": (0, 1)})
    model = _StubModel(n_layers=2, dimension=8)
    tokenizer = _StubTokenizer()
    subspace = torch.randn(2, 8, 3)
    item = Item(Pair("x", "a question", "an answer", "kuq"), torch.zeros(2, 3))

    projection_loss(model, tokenizer, spec, subspace, item, window_k=8).backward()
    assert model.scale.grad is not None
    assert torch.isfinite(model.scale.grad).all()
    assert model.scale.grad.abs().sum() > 0


# ── Step 3: schedule ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("total_steps", [5, 50, 375])
def test_schedule_warms_up_then_decays_monotonically(total_steps):
    warmup_steps = max(1, round(0.03 * total_steps))
    schedule = _cosine_with_warmup(total_steps, warmup_ratio=0.03)
    values = [schedule(step) for step in range(total_steps)]

    assert all(math.isfinite(v) for v in values)
    assert all(0.0 <= v <= 1.0 + 1e-9 for v in values)

    warmup, decay = values[:warmup_steps], values[warmup_steps - 1:]
    assert warmup == sorted(warmup), "warmup should be non-decreasing"
    assert decay == sorted(decay, reverse=True), "decay should be non-increasing"


def test_schedule_anneals_to_near_zero_at_a_realistic_length():
    # 375 steps is the paper's schedule: 2,000 forget examples, effective batch
    # of 16, three epochs.
    schedule = _cosine_with_warmup(375, warmup_ratio=0.03)
    assert schedule(374) < 0.01


def test_schedule_peaks_at_the_end_of_warmup():
    total_steps = 100
    schedule = _cosine_with_warmup(total_steps, warmup_ratio=0.10)
    values = [schedule(step) for step in range(total_steps)]
    assert values.index(max(values)) == 9      # warmup_steps - 1
