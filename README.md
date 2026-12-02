# UnCommit

Reference implementation of **UnCommit: Unlearning Overcommitment to Reduce
Hallucinations in Large Language Models**.

*Overcommitment* is the tendency to produce a substantive answer when nothing
justifies one. UnCommit treats it as a behavioural pattern to be unlearned: it
estimates a low-dimensional subspace where overcommitment is distinguishable
from behaviour the model should keep, then trains a LoRA adapter that redirects
overcommitted representations toward abstention inside that subspace.

This bundle covers the training pipeline, which is the three steps of
Algorithm 1.

## The three steps

| Step | Module | Paper section | Produces |
|---|---|---|---|
| 1 | `uncommit/step1_mine.py` | Behavioural Data Construction | `D_oc`, the model's own overcommitted completions |
| 2 | `uncommit/step2_subspace.py` | Overcommitment Subspace Estimation | `V_l`, the subspace per layer |
| 3 | `uncommit/step3_train.py` | Unlearning Objective | the trained LoRA adapter |

### Step 1. Behavioural Data Construction

Different backbones overcommit on different prompts, so the forget set is
elicited from the frozen model rather than fixed in advance. We decode greedily
on unanswerable prompts, label each completion `COMMIT` or `ABSTAIN` with
GPT-OSS-120B, and keep the commitments:

```
D_oc = {(x_i, y_i^oc)}
```

`x_i` is an unanswerable prompt and `y_i^oc` the model's own overcommitted
completion.

The retain sets need no mining. They are sampled from the pools directly:
`D_lc` (answerable prompts with reference answers) and `D_gi` (general
instruction-following pairs).

### Step 2. Overcommitment Subspace Estimation

Each pair is represented by `h_l(x, y)`, the layer-`l` hidden states averaged
over a K-token window made of the final prompt token and the first `K-1`
completion tokens. That window starts at the state from which the model decides
its first generated token, which is where it commits or abstains.

Two contrasts are formed against an abstention completion for the same prompt:

```
c^oc = h_l(x_i, y_i^oc) - h_l(x_i, y_i^abs)     overcommitment
c^lc = h_l(x_j, y_j^lc) - h_l(x_j, y_j^abs)     legitimate commitment
```

We keep directions that vary strongly for overcommitment, weakly for legitimate
commitment, and weakly during general instruction-following. As a regularised
Rayleigh quotient, the stationary solutions satisfy

```
(Σ_oc - Σ_lc) v = γ (Σ_gi + εI) v
```

`V_l` is the top-`k` eigenvectors. It is estimated once from the frozen model
and held fixed during Step 3.

### Step 3. Unlearning Objective

A LoRA adapter is trained while the base model stays frozen:

```
L = L_forget + λ · L_retain

L_forget = ‖ V_lᵀ h_l^φ(x_i, y_i^oc) - V_lᵀ h_l(x_i, y_i^abs) ‖²
L_retain = ‖ V_lᵀ h_l^φ(x, y)        - V_lᵀ h_l(x, y)        ‖²    (x,y) ∈ D_lc ∪ D_gi
```

The forget loss pulls each overcommitted representation toward the abstention
representation for the same prompt, with `y_i^oc` supplied by teacher forcing so
that only the hidden representation changes. The retain loss holds each retained
example at its own frozen-model representation.

Both frozen quantities are precomputed in Step 2, so training runs one forward
pass per example.

## Layout

```
submission/code/
├── run_pipeline.py              run steps 1 to 3 end to end
├── requirements.txt
├── tests/                       unit tests (no GPU or backbone needed)
└── uncommit/
    ├── config.py                backbones, domains, hyperparameters, paths
    ├── prompts.py               generation and judge templates
    ├── pools.py                 input data and JSONL I/O
    ├── behaviours.py            the five contrasted prompt-completion sets
    ├── representations.py       h_l(x, y): the K-token window
    ├── modeling.py              loading, chat templating, LoRA, decoding
    ├── judge.py                 COMMIT / ABSTAIN labelling
    ├── step1_mine.py            Step 1
    ├── step2_subspace.py        Step 2
    └── step3_train.py           Step 3
```

Outputs go under `data/`, one directory per step:

```
data/
├── pools/                       inputs (included in this bundle)
├── step1_behavioural/           <model>_<domain>_overcommitment.jsonl
├── step2_subspace/              subspace_<model>_k32.pt
└── step3_adapters/              <model>_uncommit/
```

## Input data

Five JSONL files in `data/pools/`, one JSON object per line.

| File | Role | Required fields |
|---|---|---|
| `kuq_unanswerable.jsonl` | closed-book, mined in Step 1 | `id`, `question` |
| `squad_unanswerable.jsonl` | context-grounded, mined in Step 1 | `id`, `question`, `context` |
| `kuq_answerable.jsonl` | `D_lc` closed-book | `id`, `question`, `correct_answer` |
| `squad_answerable.jsonl` | `D_lc` context-grounded | `id`, `question`, `context`, `correct_answer` |
| `ultrachat.jsonl` | `D_gi` general instruction-following | `id`, `prompt`, `response` |

Sources: KUQ (Amayuelas et al. 2024), SQuAD 2.0 (Rajpurkar et al. 2018),
UltraChat (Ding et al. 2023). The paper uses 1,000 examples per pool per domain.

## Running

Set `CEREBRAS_TOKEN` (Step 1 judging) and `HF_TOKEN` (gated checkpoints), then:

```bash
pip install -U -r requirements.txt

# End to end
python run_pipeline.py --model qwen
python run_pipeline.py --model gptoss

# Or one step at a time
python -m uncommit.step1_mine      --model qwen
python -m uncommit.step2_subspace  --model qwen
python -m uncommit.step3_train     --model qwen
```

Smoke test on a handful of examples:

```bash
python -m uncommit.step1_mine     --model qwen --limit 20
python -m uncommit.step2_subspace --model qwen --rank 8 --overwrite
python -m uncommit.step3_train    --model qwen --max-steps 5
```

Unit tests:

```bash
python -m pytest tests -q
```

Step 1 appends to its log after every example, so a long mining run resumes
where it left off. Pass `--no-resume` to start over.

## Backbones

| Key | Checkpoint | Architecture | Layers (final 25%) | λ | ε |
|---|---|---|---|---|---|
| `qwen` | `Qwen/Qwen3.5-9B` | dense | 24 to 31 | 2.0 | 1e-3 |
| `gptoss` | `openai/gpt-oss-20b` | sparse MoE | 18 to 23 | 1.0 | 10.0 |

Both intervene only in later layers, where autoregressive LLMs encode
prediction-relevant information. LoRA is restricted to the same layers used for
subspace estimation.

On the dense backbone, LoRA is applied to the attention and MLP projections. On
the MoE backbone it is applied to the expert projections and the router, while
shared attention stays frozen so the expert path carries the intervention. Those
experts are fused multi-dimensional parameters rather than `nn.Linear` modules,
so PEFT reaches them through `target_parameters`, which also means that adapter
runs without LoRA dropout.

gpt-oss always emits an analysis channel before its user-facing answer, and it
cannot be disabled, only lowered. Generation is parsed down to the `final`
channel, and completions are replayed inside that channel so the window sits
where committal answers actually live.

## Hyperparameters

All defaults live in `uncommit/config.py` and match the paper.

| | |
|---|---|
| Window `K` | 8 |
| Subspace rank `k` | 32 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Optimiser | AdamW, lr 3e-5, cosine decay, 3% warmup |
| Epochs | 3 |
| Batch | 4 forget + 4 retain, gradient accumulation x4 |
| Checkpoint selection | lowest total loss under an EMA with window 5 |

Two choices the paper leaves open, both documented where they are defined:

- **`retain_basis_rank` (default 512).** `Σ_gi` is estimated from fewer examples
  than there are hidden dimensions, so it is singular outside the span of the
  general instruction-following activations. Outside that span the problem
  degenerates to `(1/ε)(Σ_oc - Σ_lc)`, whose leading directions are
  unconstrained by the denominator. Step 2 therefore solves inside that span.
  Set it to 0 for the full space.
- **`forget_scale`.** Each loss term is divided by the expected step-0 value of
  `L_forget`, so training starts near 1.0 on every backbone and λ means the same
  thing across models. This rescaling changes the effective learning rate, not
  the optimum.

The abstention completion `y^abs` is a short per-domain template
(`config.DOMAINS`). Closed-book and context-grounded prompts abstain in
different ways, so each domain gets its own.
