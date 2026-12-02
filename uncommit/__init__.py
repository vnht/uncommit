"""UnCommit: Unlearning Overcommitment to Reduce Hallucinations in LLMs.

The training pipeline is the three steps of Algorithm 1 in the paper, one
module each:

    step1_mine       Behavioural Data Construction
                     Elicit the frozen model's own overcommitted completions on
                     unanswerable prompts to form D_oc.

    step2_subspace   Overcommitment Subspace Estimation
                     Solve (Sigma_oc - Sigma_lc) v = gamma (Sigma_gi + eps I) v
                     per layer and keep the top-k directions as V_l.

    step3_train      Unlearning Objective
                     Train a LoRA adapter with L = L_forget + lambda L_retain,
                     redirecting overcommitted representations toward
                     abstention inside V_l while holding legitimate answering
                     and general instruction-following in place.

Supporting modules: `config` (backbones and hyperparameters), `pools` (input
data), `behaviours` (the five contrasted sets), `representations` (h_l(x, y)),
`modeling` (backbone, LoRA, decoding), `prompts`, `judge`, `utils`.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["step1_mine", "step2_subspace", "step3_train"]
