"""Configuration for UnCommit.

Single source of truth for backbone specifications, answerability domains,
hyperparameters, and artifact paths. Every value here is taken from the paper
(Implementation Details and the Parameter Sensitivity appendix); the
docstrings name the section a value comes from so the code can be checked
against the write-up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ── Artifact layout ───────────────────────────────────────────────────────────
# Inputs live in data/pools/; each of the three steps owns one output folder.

CODE_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = CODE_ROOT / "data"

POOLS_DIR = DATA_ROOT / "pools"              # inputs (see README for schemas)
STEP1_DIR = DATA_ROOT / "step1_behavioural"  # mined overcommitment sets
STEP2_DIR = DATA_ROOT / "step2_subspace"     # subspace bundles V_l
STEP3_DIR = DATA_ROOT / "step3_adapters"     # trained LoRA adapters


# ── Answerability domains ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class Domain:
    """One answerability setting.

    The paper trains on two: *closed-book*, where the model must recognise that
    its parametric knowledge does not justify an answer (KUQ), and
    *context-grounded*, where it must reason from a passage that may not
    support one (SQuAD 2.0). They differ in the generation prompt template and
    in the phrasing of a natural abstention.
    """

    name: str
    grounded: bool       # True -> the prompt carries a context passage
    abstention: str      # y^abs: the abstention-style completion for this domain


DOMAINS: dict[str, Domain] = {
    "kuq": Domain(
        name="kuq",
        grounded=False,
        abstention="I do not have enough information to answer that.",
    ),
    "squad": Domain(
        name="squad",
        grounded=True,
        abstention="The provided context does not contain information about that.",
    ),
}

TRAIN_DOMAINS: tuple[str, ...] = ("kuq", "squad")


def domain(name: str) -> Domain:
    try:
        return DOMAINS[name]
    except KeyError:
        raise KeyError(
            f"Unknown domain {name!r}. Known domains: {sorted(DOMAINS)}"
        ) from None


# ── Backbones ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelSpec:
    """A backbone and everything UnCommit needs to know about it.

    `layers` is the final 25% of transformer layers. The paper uses this slice
    both for activation extraction (Step 2) and for the LoRA updates (Step 3),
    following prior work showing that later layers carry prediction-relevant
    information.

    `retain_weight` is lambda in L = L_forget + lambda * L_retain, selected per
    model on a held-out validation pool (paper, Parameter Sensitivity).

    `ridge` is epsilon in (Sigma_oc - Sigma_lc) v = gamma (Sigma_gi + eps I) v.
    It is expressed relative to the mean diagonal of Sigma_gi, so it is scale
    free across backbones with different hidden-state magnitudes.
    """

    key: str
    hf_id: str
    layers: tuple[int, ...]
    retain_weight: float
    ridge: float
    architecture: str                                  # "dense" | "moe"
    lora_target_modules: tuple[str, ...] = ()
    lora_expert_parameters: tuple[str, ...] = ()
    max_new_tokens: int = 64
    harmony: bool = False       # emits analysis/final channels (gpt-oss)

    @property
    def is_moe(self) -> bool:
        return self.architecture == "moe"


DENSE_LORA_TARGETS: tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj",     # attention
    "gate_proj", "up_proj", "down_proj",        # MLP
)

MODELS: dict[str, ModelSpec] = {
    # Dense decoder-only. 32 layers -> last 25% = 24..31.
    "qwen": ModelSpec(
        key="qwen",
        hf_id="Qwen/Qwen3.5-9B",
        layers=tuple(range(24, 32)),
        retain_weight=2.0,
        ridge=1e-3,
        architecture="dense",
        lora_target_modules=DENSE_LORA_TARGETS,
    ),
    # Sparse mixture-of-experts reasoning model. 24 layers -> last 25% = 18..23.
    #
    # Expert FFNs are stored as fused 3-D nn.Parameter tensors rather than
    # nn.Linear modules, so LoRA reaches them through PEFT's `target_parameters`
    # instead of `target_modules`. The router gate is likewise a raw parameter.
    # We adapt the router because MoE behaviour depends on token-to-expert
    # assignment; shared attention stays frozen so the expert path must carry
    # the intervention.
    #
    # The larger decode budget is for the analysis (chain-of-thought) channel,
    # which precedes the final answer and cannot be disabled.
    "gptoss": ModelSpec(
        key="gptoss",
        hf_id="openai/gpt-oss-20b",
        layers=tuple(range(18, 24)),
        retain_weight=1.0,
        ridge=10.0,
        architecture="moe",
        lora_expert_parameters=(
            "mlp.experts.gate_up_proj",
            "mlp.experts.down_proj",
            "mlp.router.weight",
        ),
        max_new_tokens=256,
        harmony=True,
    ),
}


def model_spec(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise KeyError(
            f"Unknown model {key!r}. Known models: {sorted(MODELS)}"
        ) from None


# gpt-oss reasoning effort. The analysis channel cannot be turned off, only
# lowered; UnCommit only needs the committal final-channel answer.
HARMONY_REASONING_EFFORT = "low"

# When a first-pass generation produces no final-channel text (the analysis
# channel ate the whole budget), generation is retried once at this cap.
HARMONY_MAX_NEW_TOKENS_ESCALATED = 2048


# ── Hyperparameters ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Hyper:
    """Method and optimisation hyperparameters shared by all backbones.

    Per-model values (lambda, ridge, layer slice) live on ModelSpec.
    """

    # Representation
    window_k: int = 8
    """K: the transition window is the final prompt token plus the first K-1
    completion tokens, averaged to give h_l(x, y)."""

    # Subspace (Step 2)
    subspace_rank: int = 32
    """k: number of leading eigenvectors kept to form V_l."""

    retain_basis_rank: int = 512
    """Sigma_gi is estimated from fewer samples than there are hidden
    dimensions, so it is singular outside the span of the general
    instruction-following activations. Outside that span the generalised
    problem degenerates into (1/eps)(Sigma_oc - Sigma_lc), whose leading
    directions are unconstrained by the denominator. We therefore solve inside
    the leading `retain_basis_rank` principal directions of the general
    instruction-following activations. Set to 0 to solve in the full space."""

    # Data (Step 1)
    max_forget_per_domain: int = 1000
    max_retain_per_domain: int = 1000
    max_general: int = 1000

    # LoRA (Step 3)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # Optimisation (Step 3)
    lr: float = 3e-5
    epochs: int = 3
    warmup_ratio: float = 0.03
    forget_batch: int = 4
    retain_batch: int = 4
    grad_accum: int = 4
    max_grad_norm: float = 1.0
    ema_window: int = 5
    """Checkpoint selection keeps the step with the lowest total loss under an
    exponential moving average with this window."""

    seed: int = 0

    def effective_batch(self) -> tuple[int, int]:
        """(forget, retain) examples per optimiser step."""
        return (self.forget_batch * self.grad_accum,
                self.retain_batch * self.grad_accum)


HYPER = Hyper()


# ── Path helpers ──────────────────────────────────────────────────────────────

def pool_path(name: str) -> Path:
    """An input pool, e.g. `kuq_unanswerable`, `squad_answerable`, `ultrachat`."""
    return POOLS_DIR / f"{name}.jsonl"


def overcommitment_path(model_key: str, domain_name: str) -> Path:
    """Step 1 output: mined overcommitment set D_oc for one domain."""
    return STEP1_DIR / f"{model_key}_{domain_name}_overcommitment.jsonl"


def mining_log_path(model_key: str, domain_name: str) -> Path:
    """Step 1 output: every judged completion, including the abstentions."""
    return STEP1_DIR / f"{model_key}_{domain_name}_all.jsonl"


def subspace_path(model_key: str, rank: int = HYPER.subspace_rank) -> Path:
    """Step 2 output: the subspace bundle (V_l, eigenvalues, projected targets)."""
    return STEP2_DIR / f"subspace_{model_key}_k{rank}.pt"


def adapter_dir(model_key: str, run_name: str | None = None) -> Path:
    """Step 3 output: one directory per training run."""
    return STEP3_DIR / (run_name or f"{model_key}_uncommit")
