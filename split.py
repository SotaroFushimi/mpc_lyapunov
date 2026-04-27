"""Slim port of ``CT-BaB/split.py`` — input-domain branch-and-bound.

Functions
---------
* ``bf_split``           — brute-force enumerate all single-axis 50/50 splits
                           (used to score axes when picking a branching axis).
* ``split_with_decision`` — actually do the chosen-axis split.
* ``get_branching_decision`` — pick the best axis on each domain by lowest
                           CROWN loss (or sum of violations).
* ``get_branching_decision_naive`` — fallback: split the widest axis.
* ``input_split``        — high-level entry point used by the trainer:
                           given the dataset and a "unsafe" mask, queue the
                           splits for the next ``dataset.commit_split`` call.

Differences from upstream
-------------------------
* No reliance on ``args`` namespace: knobs are explicit kwargs
  (``split_max_bf_domains``, ``split_loss``, ``split_batch_size``,
  ``bound_method``).
* ``get_verified_result`` lives in this package's ``bound_utils``.
"""
from typing import Optional

import torch
import torch.nn.functional as F

from bound_utils import get_verified_result


# --------------------------------------------------------------------- #
# Pure tensor helpers                                                   #
# --------------------------------------------------------------------- #
def bf_split(x_L: torch.Tensor, x_U: torch.Tensor, ratio: float = 0.5,
             flat: bool = False, three_branch: bool = False):
    """For each input axis, build the two (or three) child boxes that result
    from splitting that axis at fraction ``ratio``.

    Returns ``(new_x_L, new_x_U)`` of shape
    ``(num_branches, x_dim, batch, x_dim)`` (or flattened to
    ``(num_branches*x_dim*batch, x_dim)`` when ``flat=True``).
    """
    input_dim = x_L.shape[-1]
    num_branches = 3 if three_branch else 2
    new_x_L = x_L.expand(num_branches, input_dim, -1, -1).clone()
    new_x_U = x_U.expand(num_branches, input_dim, -1, -1).clone()
    if three_branch:
        x_M1 = x_L * (1 - ratio) + x_U * ratio
        x_M2 = x_L * ratio + x_U * (1 - ratio)
        for i in range(input_dim):
            new_x_U[0, i, :, i] = x_M1[:, i]
            new_x_L[1, i, :, i] = x_M1[:, i]
            new_x_U[1, i, :, i] = x_M2[:, i]
            new_x_L[2, i, :, i] = x_M2[:, i]
    else:
        x_M = x_L * (1 - ratio) + x_U * ratio
        for i in range(input_dim):
            new_x_U[0, i, :, i] = x_M[:, i]
            new_x_L[1, i, :, i] = x_M[:, i]
    if flat:
        new_x_L = new_x_L.view(-1, input_dim)
        new_x_U = new_x_U.view(-1, input_dim)
    return new_x_L, new_x_U


def split_with_decision(x_L: torch.Tensor, x_U: torch.Tensor,
                        decision: torch.Tensor):
    """Apply per-row axis decisions: split each row's chosen axis at midpoint.

    Returns ``(x_L_right, x_U_left)``: the two children share the original
    ``(x_L, x_U)`` along all but the chosen axis. ``x_L_right`` retains the
    upper half (right child); ``x_U_left`` retains the lower half (left
    child). The caller (``InputDomainDataset.commit_split``) overwrites
    the original row's upper bound with ``x_U_left`` and appends
    ``(x_L_right, x_U_original)`` as a new row.
    """
    if decision.ndim == 1:
        decision = decision.unsqueeze(-1)

    x_M = (x_L + x_U) / 2
    x_M = torch.gather(x_M, dim=-1, index=decision)

    x_U_left = x_U.clone()
    x_L_right = x_L.clone()
    x_U_left.scatter_(dim=-1, index=decision, src=x_M)
    x_L_right.scatter_(dim=-1, index=decision, src=x_M)
    return x_L_right, x_U_left


# --------------------------------------------------------------------- #
# Branching decisions                                                   #
# --------------------------------------------------------------------- #
def get_branching_decision_naive(x_L: torch.Tensor, x_U: torch.Tensor,
                                 hint: bool = True) -> torch.Tensor:
    """Pick the widest axis (``hint=True`` boosts axes that straddle 0)."""
    if hint:
        return (x_U - x_L + 10000 * ((x_L < 0) & (x_U > 0))).argmax(dim=-1)
    return (x_U - x_L).argmax(dim=-1)


def get_branching_decision(x_L: torch.Tensor, x_U: torch.Tensor, *,
                           model, loss_func,
                           split_max_bf_domains: int = 256,
                           split_loss: str = "loss",
                           split_batch_size: Optional[int] = None,
                           batch_size: int = 256,
                           bound_method: str = "CROWN",
                           return_all_results: bool = False):
    """Pick the best axis to split each domain on.

    Strategy (CT-BaB):
      1. If the pool has more than ``split_max_bf_domains`` rows, fall back
         to the cheap "split widest axis" rule.
      2. Otherwise, for every axis ``i``, build the two children and run
         CROWN on each. Score each axis by the sum of children's CROWN
         losses (or sum of violations when ``split_loss == "violation"``)
         and pick the axis with the **smallest** score (= the split that
         reduces the violation most).

    Returns ``decision: (B,)`` (with ``return_all_results=True`` also
    returns the per-axis violation sums).
    """
    if x_L.shape[0] > split_max_bf_domains:
        return get_branching_decision_naive(x_L, x_U)

    input_dim = x_L.shape[-1]
    new_x_L = x_L.expand(2, input_dim, -1, -1).clone()
    new_x_U = x_U.expand(2, input_dim, -1, -1).clone()
    x_M = (x_L + x_U) / 2
    for i in range(input_dim):
        new_x_U[0, i, :, i] = x_M[:, i]
        new_x_L[1, i, :, i] = x_M[:, i]
    new_x_L = new_x_L.view(-1, new_x_L.shape[-1])
    new_x_U = new_x_U.view(-1, new_x_U.shape[-1])

    loss = []
    use_violation = split_loss == "violation" or return_all_results
    violation_sum = [] if use_violation else None
    if split_batch_size is None:
        split_batch_size = batch_size

    for i in range((new_x_L.shape[0] + split_batch_size - 1)
                   // split_batch_size):
        new_x_L_ = new_x_L[i*split_batch_size:(i+1)*split_batch_size]
        new_x_U_ = new_x_U[i*split_batch_size:(i+1)*split_batch_size]
        ret_branched = get_verified_result(
            x_L=new_x_L_, x_U=new_x_U_,
            model=model, loss_func=loss_func, bound_method=bound_method,
        )
        loss.append(ret_branched["loss"])
        if use_violation:
            ub = ret_branched["ub"]
            lyapunov_x = -ub[:, 0]
            violation = ub[:, 1:]
            inside = lyapunov_x <= loss_func.rho
            viol_sum = inside * F.relu(violation).sum(dim=-1)
            violation_sum.append(viol_sum)

    loss = torch.concat(loss, dim=0).reshape(2, input_dim, -1)

    if use_violation:
        violation_sum_tensor = torch.concat(violation_sum, dim=0).reshape(
            2, input_dim, -1,
        )
        score = violation_sum_tensor.sum(dim=0)
    else:
        score = loss.sum(dim=0)

    decision = score.argmin(dim=0)

    if return_all_results:
        return decision, violation_sum_tensor
    return decision


@torch.no_grad()
def input_split(dataset, x_L: torch.Tensor, x_U: torch.Tensor,
                idx: torch.Tensor, *,
                model=None, loss_func=None,
                unsafe: Optional[torch.Tensor] = None,
                decision: Optional[torch.Tensor] = None,
                split_max_bf_domains: int = 256,
                split_loss: str = "loss",
                split_batch_size: Optional[int] = None,
                batch_size: int = 256,
                bound_method: str = "CROWN") -> None:
    """Queue splits for the unsafe rows of a batch.

    Mirrors ``CT-BaB/split.py:input_split``. Caller must invoke
    ``dataset.commit_split`` (or ``dataset.commit``) afterwards to realise
    the queued splits.
    """
    if unsafe is not None:
        x_L, x_U, idx = x_L[unsafe], x_U[unsafe], idx[unsafe]

    if decision is None:
        decision = get_branching_decision(
            x_L, x_U,
            model=model, loss_func=loss_func,
            split_max_bf_domains=split_max_bf_domains,
            split_loss=split_loss,
            split_batch_size=split_batch_size,
            batch_size=batch_size,
            bound_method=bound_method,
        )

    x_L_right, x_U_left = split_with_decision(x_L, x_U, decision)
    dataset.add_split(idx.cpu(), x_L_right.cpu(), x_U_left.cpu())
