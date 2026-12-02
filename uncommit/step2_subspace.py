"""Step 2 of 3 - Overcommitment Subspace Estimation.

Hidden states from overcommitted completions carry far more than
overcommitment: prompt content, the generated tokens, and features shared with
legitimate answering. This step isolates the directions that specifically
distinguish overcommitment from behaviour the model should keep.

We want directions that capture substantial variation in the overcommitment
contrasts, limited variation in the legitimate-commitment contrasts, and
limited variation on general instruction-following. Written as a regularised
Rayleigh quotient, the stationary solutions satisfy the generalised eigenvalue
problem

    (Sigma_oc - Sigma_lc) v = gamma (Sigma_gi + eps I) v

where Sigma_oc and Sigma_lc are the covariances of the two contrasts and
Sigma_gi is the covariance of the general instruction-following
representations. Sigma_oc rewards overcommitment-related variation, subtracting
Sigma_lc penalises directions that also vary for legitimate commitment, and the
denominator normalises against general instruction-following. The k eigenvectors
with the largest positive eigenvalues form the subspace V_l, which is estimated
once from the frozen model and held fixed during Step 3.

Because Step 3 only ever needs representations *projected* onto V_l, this step
also writes out the projected frozen targets. That saves Step 3 from running
any frozen forward passes of its own.

Run
---
    python -m uncommit.step2_subspace --model qwen
    python -m uncommit.step2_subspace --model gptoss --rank 32
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from . import behaviours, config as cfg
from .behaviours import BehaviourSets, Pair
from .config import HYPER, Hyper, ModelSpec
from .modeling import free, load_backbone
from .representations import frozen_representation
from .utils import Progress, format_duration, log

try:
    import scipy.linalg as scipy_linalg
    _HAVE_SCIPY = True
except ImportError:                                          # pragma: no cover
    _HAVE_SCIPY = False


# ── Representation extraction ─────────────────────────────────────────────────

def _extract(
    model, tokenizer, spec: ModelSpec, pairs: list[Pair], desc: str,
) -> tuple[torch.Tensor, list[str]]:
    """Frozen representations for one set, as `(N, L, D)` and the kept uids."""
    progress = Progress(len(pairs), desc=desc, every=200)
    out, uids = [], []
    for pair in pairs:
        try:
            out.append(frozen_representation(
                model, tokenizer, spec, pair.prompt, pair.completion,
            ))
        except (ValueError, RuntimeError) as error:
            log.warning("  skipping %s: %s", pair.uid, error)
            progress.tick()
            continue
        uids.append(pair.uid)
        progress.tick()
    progress.done()

    if not out:
        raise RuntimeError(f"No representations extracted for {desc}")
    return torch.stack(out), uids


def _extract_contrast(
    model, tokenizer, spec: ModelSpec,
    behaviour: list[Pair], abstention: list[Pair], desc: str,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Frozen representations for a paired set, dropping either side on failure.

    Both members of a pair are extracted together so the contrast stays aligned
    even if one example fails to tokenise.
    """
    if len(behaviour) != len(abstention):
        raise ValueError("Paired sets must have equal length")

    progress = Progress(len(behaviour), desc=desc, every=200)
    left, right, uids = [], [], []
    for pair, pair_abstain in zip(behaviour, abstention):
        try:
            h = frozen_representation(
                model, tokenizer, spec, pair.prompt, pair.completion)
            h_abstain = frozen_representation(
                model, tokenizer, spec, pair_abstain.prompt, pair_abstain.completion)
        except (ValueError, RuntimeError) as error:
            log.warning("  skipping %s: %s", pair.uid, error)
            progress.tick()
            continue
        left.append(h)
        right.append(h_abstain)
        uids.append(pair.uid)
        progress.tick()
    progress.done()

    if not left:
        raise RuntimeError(f"No representations extracted for {desc}")
    return torch.stack(left), torch.stack(right), uids


# ── The generalised eigenproblem ──────────────────────────────────────────────

def _covariance(matrix: np.ndarray) -> np.ndarray:
    """Mean-centred, Bessel-corrected sample covariance of row vectors."""
    centred = matrix - matrix.mean(axis=0, keepdims=True)
    return (centred.T @ centred) / max(matrix.shape[0] - 1, 1)


def _retain_basis(general: np.ndarray, rank: int) -> np.ndarray:
    """Orthonormal basis `(D, m)` for the general instruction-following span.

    Sigma_gi is estimated from fewer examples than there are hidden dimensions,
    so it is singular outside this span. There, the generalised problem reduces
    to (1/eps)(Sigma_oc - Sigma_lc), whose leading directions are unconstrained
    by the denominator and would be selected for reasons unrelated to the
    criterion. Restricting the solve to this span keeps the denominator
    meaningful. Passing rank=0 disables it and solves in the full space.
    """
    dimension = general.shape[1]
    if rank <= 0:
        return np.eye(dimension)
    centred = general - general.mean(axis=0, keepdims=True)
    _, _, right = np.linalg.svd(centred, full_matrices=False)
    keep = int(min(rank, general.shape[0] - 1, dimension, right.shape[0]))
    return right[:keep].T


def _generalised_eigh(
    lhs: np.ndarray, rhs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve `lhs v = gamma rhs v` for symmetric lhs (possibly indefinite) and
    positive-definite rhs, returning eigenpairs in descending order."""
    if _HAVE_SCIPY:
        try:
            values, vectors = scipy_linalg.eigh(lhs, rhs)
            order = np.argsort(values)[::-1]
            return values[order], vectors[:, order]
        except Exception as error:                           # noqa: BLE001
            log.warning("  scipy eigh failed (%s); falling back to whitening",
                        error)

    # Whiten by rhs, then solve a standard symmetric eigenproblem.
    rhs_values, rhs_vectors = np.linalg.eigh(rhs)
    whitener = (rhs_vectors
                @ np.diag(1.0 / np.sqrt(np.clip(rhs_values, 1e-12, None)))
                @ rhs_vectors.T)
    values, vectors = np.linalg.eigh(whitener @ lhs @ whitener)
    order = np.argsort(values)[::-1]
    return values[order], (whitener @ vectors)[:, order]


def _solve_layer(
    contrast_oc: np.ndarray,
    contrast_lc: np.ndarray,
    general: np.ndarray,
    *,
    rank: int,
    ridge: float,
    retain_basis_rank: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Estimate V_l for one layer. Returns `(V, gamma, diagnostics)`."""
    basis = _retain_basis(general, retain_basis_rank)

    projected_oc = (contrast_oc - contrast_oc.mean(axis=0, keepdims=True)) @ basis
    projected_lc = (contrast_lc - contrast_lc.mean(axis=0, keepdims=True)) @ basis
    projected_gi = (general - general.mean(axis=0, keepdims=True)) @ basis

    sigma_oc = _covariance(projected_oc)
    sigma_lc = _covariance(projected_lc)
    sigma_gi = _covariance(projected_gi)

    # eps is scaled by the mean variance of Sigma_gi so it means the same thing
    # across backbones with different hidden-state magnitudes.
    epsilon = float(np.diag(sigma_gi).mean()) * ridge
    lhs = sigma_oc - sigma_lc
    rhs = sigma_gi + epsilon * np.eye(basis.shape[1])

    values, vectors = _generalised_eigh(lhs, rhs)

    n_positive = int((values[:rank] > 0).sum())
    if n_positive < rank:
        log.warning("  only %d of the top %d eigenvalues are positive",
                    n_positive, rank)

    directions = vectors[:, :rank]
    subspace = basis @ directions
    subspace /= np.linalg.norm(subspace, axis=0, keepdims=True).clip(min=1e-12)

    positive = values[values > 0]
    diagnostics = {
        "gamma_1": float(values[0]),
        "gamma_k": float(values[min(rank, len(values)) - 1]),
        "gamma_ratio": float(values[0] / max(abs(values[rank - 1]), 1e-12)),
        "top5_mass": float(positive[:5].sum() / max(positive.sum(), 1e-12)),
        # Mean squared projection mass: how strongly each behaviour projects
        # onto V_l. Selectivity shows up as oc_mass > lc_mass with gi_mass low.
        "oc_mass": float(np.trace(directions.T @ sigma_oc @ directions)),
        "lc_mass": float(np.trace(directions.T @ sigma_lc @ directions)),
        "gi_mass": float(np.trace(directions.T @ sigma_gi @ directions)),
        "n_positive": n_positive,
    }
    diagnostics["oc_over_lc"] = (diagnostics["oc_mass"]
                                 / max(diagnostics["lc_mass"], 1e-12))
    return subspace, values[:rank], diagnostics


# ── Projection of Step 3 targets ──────────────────────────────────────────────

def _project(activations: torch.Tensor, subspace: torch.Tensor) -> torch.Tensor:
    """Project `(N, L, D)` activations onto `(L, D, k)`, giving `(N, L, k)`."""
    return torch.einsum("nld,ldk->nlk", activations, subspace)


# ── Driver ────────────────────────────────────────────────────────────────────

def estimate(
    model_key: str,
    rank: int = HYPER.subspace_rank,
    ridge: float | None = None,
    hyper: Hyper = HYPER,
    sets: BehaviourSets | None = None,
    overwrite: bool = False,
) -> dict:
    """Estimate V_l for every trained layer and write the subspace bundle."""
    spec = cfg.model_spec(model_key)
    ridge = spec.ridge if ridge is None else ridge
    out_path = cfg.subspace_path(model_key, rank)
    started = time.time()

    if out_path.exists() and not overwrite:
        log.info("STEP 2 - cached bundle at %s (use --overwrite to recompute)",
                 out_path)
        return torch.load(out_path, map_location="cpu", weights_only=False)

    if sets is None:
        sets = behaviours.load(model_key, hyper)
    log.info("STEP 2 - OVERCOMMITMENT SUBSPACE ESTIMATION  model=%s  k=%d  eps=%g",
             model_key, rank, ridge)
    log.info("  %s  layers=%s", sets.summary(), list(spec.layers))

    model, tokenizer = load_backbone(spec, for_training=False)
    try:
        h_oc, h_oc_abstain, forget_uids = _extract_contrast(
            model, tokenizer, spec,
            sets.overcommitment, sets.overcommitment_abstain,
            desc="overcommitment contrast",
        )
        h_lc, h_lc_abstain, legit_uids = _extract_contrast(
            model, tokenizer, spec,
            sets.legitimate, sets.legitimate_abstain,
            desc="legitimate-commitment contrast",
        )
        h_gi, general_uids = _extract(
            model, tokenizer, spec, sets.general,
            desc="general instruction-following",
        )
    finally:
        free(model)

    contrast_oc = (h_oc - h_oc_abstain).numpy().astype(np.float64)
    contrast_lc = (h_lc - h_lc_abstain).numpy().astype(np.float64)
    general = h_gi.numpy().astype(np.float64)

    log.info("")
    log.info("  %-7s %10s %10s %9s %9s %9s %9s",
             "layer", "gamma_1", "gamma_k", "top5%", "oc_mass", "lc_mass", "oc/lc")
    log.info("  " + "-" * 70)

    subspaces, eigenvalues, diagnostics = [], [], []
    for index, layer in enumerate(spec.layers):
        subspace, values, diag = _solve_layer(
            contrast_oc[:, index, :], contrast_lc[:, index, :], general[:, index, :],
            rank=rank, ridge=ridge, retain_basis_rank=hyper.retain_basis_rank,
        )
        subspaces.append(torch.tensor(subspace, dtype=torch.float32))
        eigenvalues.append(torch.tensor(values, dtype=torch.float32))
        diagnostics.append({"layer": layer, **diag})
        log.info("  L%-6d %10.3f %10.3f %8.1f%% %9.2f %9.2f %8.2fx",
                 layer, diag["gamma_1"], diag["gamma_k"],
                 100 * diag["top5_mass"], diag["oc_mass"], diag["lc_mass"],
                 diag["oc_over_lc"])

    subspace = torch.stack(subspaces)                        # (L, D, k)

    # Step 3 targets, precomputed in the subspace so training needs no frozen
    # forward passes:
    #   forget target  V^T h(x_i, y_i^abs)   the abstention for the same prompt
    #   retain target  V^T h(x, y)           each example's own frozen state
    forget_target = _project(h_oc_abstain, subspace)
    forget_source = _project(h_oc, subspace)
    retain_target = torch.cat([_project(h_lc, subspace), _project(h_gi, subspace)])
    retain_uids = legit_uids + general_uids

    # Expected value of L_forget at step 0, used by Step 3 to put the two loss
    # terms on a comparable scale across backbones.
    forget_scale = float(
        ((forget_source - forget_target) ** 2).sum(dim=-1).mean()
    )

    bundle = {
        "model_key": model_key,
        "hf_id": spec.hf_id,
        "layers": list(spec.layers),
        "rank": rank,
        "ridge": ridge,
        "retain_basis_rank": hyper.retain_basis_rank,
        "window_k": hyper.window_k,
        "V": subspace,
        "gamma": torch.stack(eigenvalues),
        "diagnostics": diagnostics,
        "forget_uids": forget_uids,
        "forget_target": forget_target,
        "forget_source": forget_source,
        "retain_uids": retain_uids,
        "retain_target": retain_target,
        "forget_scale": forget_scale,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_path)

    log.info("")
    log.info("  V shape=%s  forget targets=%d  retain targets=%d  scale=%.3f",
             list(subspace.shape), forget_target.shape[0],
             retain_target.shape[0], forget_scale)
    log.info("  wrote %s", out_path)
    log.info("STEP 2 done in %s", format_duration(time.time() - started))
    return bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=sorted(cfg.MODELS))
    parser.add_argument("--rank", type=int, default=HYPER.subspace_rank,
                        help="Subspace rank k.")
    parser.add_argument("--ridge", type=float, default=None,
                        help="Eigenproblem ridge eps, relative to the mean "
                             "variance of Sigma_gi. Defaults to the per-model "
                             "value in config.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    estimate(args.model, rank=args.rank, ridge=args.ridge,
             overwrite=args.overwrite)


if __name__ == "__main__":
    main()
