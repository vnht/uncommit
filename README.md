# UnCommit

Reference implementation of **UnCommit: Unlearning Overcommitment to Reduce
Hallucinations in Large Language Models**.

Full paper: https://arxiv.org/abs/2612.03002

*Overcommitment* is the tendency to produce a substantive answer when nothing
justifies one. UnCommit treats it as a behavioural pattern to be unlearned: it
estimates a low-dimensional subspace where overcommitment is distinguishable
from behaviour the model should keep, then trains a LoRA adapter that redirects
overcommitted representations toward abstention inside that subspace.

This bundle covers the training pipeline, which is the three steps of
Algorithm 1. The equations are in the paper; each module's docstring names the
one it implements.

## The three steps

| Step | Module | Paper section | Produces |
|---|---|---|---|
| 1 | `uncommit/step1_mine.py` | Behavioural Data Construction | the model's own overcommitted completions |
| 2 | `uncommit/step2_subspace.py` | Overcommitment Subspace Estimation | the overcommitment subspace, per layer |
| 3 | `uncommit/step3_train.py` | Unlearning Objective | the trained LoRA adapter |

### Step 1. Behavioural Data Construction

Different backbones overcommit on different prompts, so the forget set is
elicited from the frozen model rather than fixed in advance. We decode greedily
on unanswerable prompts, label each completion `COMMIT` or `ABSTAIN` with
GPT-OSS-120B, and keep the commitments. Each one pairs an unanswerable prompt
with the substantive answer the model gave anyway.

The retain sets need no mining. They are sampled from the pools directly:
answerable prompts with their reference answers, and general
instruction-following pairs.

### Step 2. Overcommitment Subspace Estimation

A prompt and completion are represented by their hidden states at one layer,
averaged over a K-token window made of the final prompt token and the first
`K-1` completion tokens. The window starts at the state from which the model
decides its first generated token, which is where it commits or abstains.

Two contrasts are then formed. For each overcommitted completion we subtract
the representation of an abstention for the same prompt, and for each
legitimate answer we subtract the representation of an abstention for its
prompt. Pairing on the prompt means the difference reflects the behaviour
rather than the question.

From these we keep directions that vary strongly across the overcommitment
contrasts, weakly across the legitimate-commitment contrasts, and weakly during
general instruction-following. Written as a regularised Rayleigh quotient, the
stationary solutions of that criterion are a generalised eigenvalue problem;
the subspace is its leading eigenvectors. It is estimated once from the frozen
model and held fixed during Step 3.

### Step 3. Unlearning Objective

A LoRA adapter is trained while the base model stays frozen, against two terms
balanced by a retain weight.

The forget term pulls each overcommitted representation toward the abstention
representation for the same prompt, measured inside the subspace. Since the
frozen model already overcommits on that prompt, its own completion is supplied
by teacher forcing, so only the hidden representation changes.

The retain term holds every legitimate answer and general instruction-following
example at its own frozen-model representation, in the same subspace.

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
    ├── representations.py       the K-token window representation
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
| `kuq_answerable.jsonl` | closed-book retain | `id`, `question`, `correct_answer` |
| `squad_answerable.jsonl` | context-grounded retain | `id`, `question`, `context`, `correct_answer` |
| `ultrachat.jsonl` | general instruction-following retain | `id`, `prompt`, `response` |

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

| Key | Checkpoint | Architecture | Layers (final 25%) | Retain weight | Ridge |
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
| Window size | 8 tokens |
| Subspace rank | 32 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Optimiser | AdamW, lr 3e-5, cosine decay, 3% warmup |
| Epochs | 3 |
| Batch | 4 forget + 4 retain, gradient accumulation x4 |
| Checkpoint selection | lowest total loss under an EMA with window 5 |

Two choices the paper leaves open, both documented where they are defined:

- **`retain_basis_rank` (default 512).** The general instruction-following
  covariance is estimated from fewer examples than there are hidden dimensions,
  so it is singular outside the span of those activations. Outside that span it
  stops constraining the solution, and the leading directions would be selected
  for reasons unrelated to the criterion. Step 2 therefore solves inside that
  span. Set it to 0 for the full space.
- **`forget_scale`.** Each loss term is divided by the expected value of the
  forget loss at step 0, so training starts near 1.0 on every backbone and the
  retain weight means the same thing across models. This rescaling changes the
  effective learning rate, not the optimum.

The abstention completion used in the contrasts is a short per-domain template
(`config.DOMAINS`). Closed-book and context-grounded prompts abstain in
different ways, so each domain gets its own.
