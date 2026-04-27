"""Input-domain dataset for training-time BaB.

Slim port of ``CT-BaB/dataset.py``. The training pool is a managed list of
``(x_L, x_U)`` input boxes covering the ROI, grown during training as
``input_split`` (see ``split.py``) selects unsafe sub-boxes for refinement.

Differences from upstream
-------------------------
* Drops ``InputDomainDatasetEval`` — mpc_lyapunov has its own ROA grid
  exporter and never needs the read-only evaluation dataset.
* ``prepare_dataset`` accepts explicit kwargs instead of an argparse
  namespace, so `mpc_lyapunov/config.py` (a dataclass) does not need to
  carry argparse-style attribute names.
* ``utils.logger`` (CT-BaB) becomes a module-local ``logging.getLogger``.

The class behaviour itself (`InputDomainDataset.append/__getitem__/...`)
is identical to upstream so any code that touched the dataset in CT-BaB's
training loop ports cleanly.
"""
from __future__ import annotations

import logging
import math
from typing import List, Optional, Sequence

import torch

from tensor_storage import TensorStorage


logger = logging.getLogger(__name__)


class InputDomainDataset(torch.utils.data.Dataset):
    """Mutable pool of (x_L, x_U) input boxes covering the ROI.

    Parameters
    ----------
    lower_limit, upper_limit:
        ROI bounds (length x_dim). Multiplied by ``scale_input``.
    hole_lower, hole_upper:
        Optional sub-box that should be excluded from the pool (e.g. the
        eps-ball around the equilibrium). When omitted, ``hole_size`` is
        applied symmetrically as a fraction of the ROI.
    hole_size:
        Symmetric hole as a fraction of the ROI (used only when
        ``hole_lower``/``hole_upper`` are not given).
    max_init_size:
        Maximum width of an initial box per axis (scalar or per-axis list).
        Each axis is split into ``ceil(width / max_init_size)`` boxes;
        when an axis straddles 0, the count is rounded up to even so the
        origin sits on a split boundary.
    scale_input:
        Pre-scaling applied to every dimension (CT-BaB compatibility).
    """

    def __init__(self,
                 lower_limit: Sequence[float],
                 upper_limit: Sequence[float],
                 hole_lower: Optional[Sequence[float]] = None,
                 hole_upper: Optional[Sequence[float]] = None,
                 hole_size: float = 0.0,
                 max_init_size: float | Sequence[float] = 1.0,
                 scale_input: float = 1.0):
        self.lower_limit = torch.tensor(list(lower_limit)) * scale_input
        self.upper_limit = torch.tensor(list(upper_limit)) * scale_input
        self.box_size = self.upper_limit - self.lower_limit
        self.hole_size = hole_size
        if hole_lower is not None:
            self.hole_lower = torch.tensor(list(hole_lower))
            self.hole_upper = torch.tensor(list(hole_upper))
        else:
            self.hole_lower = self.lower_limit * hole_size
            self.hole_upper = self.upper_limit * hole_size

        self.x_dim = self.lower_limit.shape[0]
        if isinstance(max_init_size, (int, float)):
            max_init_size = [max_init_size]
        if len(max_init_size) == 1:
            self.max_init_size = [max_init_size[0] * scale_input] * self.x_dim
        else:
            self.max_init_size = [s * scale_input for s in max_init_size]

        self.dm_lb = TensorStorage((1, self.x_dim))
        self.dm_ub = TensorStorage((1, self.x_dim))
        self.splits: List = []
        self.pops: List[int] = []
        self.pending_domains = 0

        self.seed_x_L: List = []
        self.seed_x_U: List = []
        self._construct_initial_domains()
        self.seed_x_L = torch.concat(self.seed_x_L).view(-1, self.x_dim)
        self.seed_x_U = torch.concat(self.seed_x_U).view(-1, self.x_dim)

        self.initial_x_L = self.dm_lb._storage[:self.dm_lb.num_used].clone()
        self.initial_x_U = self.dm_ub._storage[:self.dm_ub.num_used].clone()

    def __repr__(self):
        return (
            'InputDomainDataset(\n'
            f'  lower_limit={self.lower_limit},\n'
            f'  upper_limit={self.upper_limit},\n'
            f'  hole_lower={self.hole_lower},\n'
            f'  hole_upper={self.hole_upper}\n'
            f'  length={len(self)}'
            ')'
        )

    # ----- initial tessellation --------------------------------------------- #
    def _construct_initial_domains(self):
        self._construct_subboxes(
            self.lower_limit, self.upper_limit,
            self.hole_lower, self.hole_upper,
        )

    def _construct_subboxes(self, lower_limit, upper_limit,
                            hole_lower, hole_upper, use_max_init_size=True):
        if (hole_lower == 0).all() and (hole_upper == 0).all():
            self._construct_init_splits(
                lower_limit, upper_limit,
                use_max_init_size=use_max_init_size,
            )
            return

        lower_cur = lower_limit.clone()
        upper_cur = upper_limit.clone()

        for i in range(self.x_dim):
            lower = lower_cur.clone()
            upper = upper_cur.clone()
            lower[i] = hole_upper[i]
            self._construct_init_splits(
                lower, upper, use_max_init_size=use_max_init_size,
            )

            lower = lower_cur.clone()
            upper = upper_cur.clone()
            upper[i] = hole_lower[i]
            self._construct_init_splits(
                lower, upper, use_max_init_size=use_max_init_size,
            )

            lower_cur[i] = hole_lower[i]
            upper_cur[i] = hole_upper[i]

    def _construct_init_splits(self, lower, upper, verbose=True,
                               use_max_init_size=True):
        self.seed_x_L.append(lower)
        self.seed_x_U.append(upper)
        meshgrid = []
        box_size = []
        for i in range(self.x_dim):
            size_full = upper[i] - lower[i]
            if use_max_init_size:
                num_splits = math.ceil(size_full / self.max_init_size[i] - 1e-6)
            else:
                num_splits = 1
            if lower[i] < 0 and upper[i] > 0:
                if num_splits % 2:
                    num_splits += 1
            if verbose:
                logger.debug(
                    f'Input dimension {i}: size={size_full:.5f}, '
                    f'lower={lower[i]:.5f}, upper={upper[i]:.5f}, '
                    f'num_splits={num_splits}'
                )
            ratios = torch.arange(0, num_splits, 1)
            meshgrid.append(ratios)
            box_size.append(size_full / num_splits)
        box_size = torch.tensor(box_size)
        meshgrid = torch.meshgrid(*meshgrid)
        lb = torch.concat(
            [torch.tensor(item.reshape(-1)) for item in meshgrid]
        ).reshape(self.x_dim, -1).t() * box_size + lower
        ub = lb + box_size
        if verbose:
            logger.debug(f'Adding {lb.shape[0]} examples to the initial dataset.')
        self.append(lb, ub)

    # ----- pool management -------------------------------------------------- #
    def append(self, lb, ub):
        self.dm_lb.append(lb)
        self.dm_ub.append(ub)

    def __getitem__(self, index):
        return (self.dm_lb._storage[index],
                self.dm_ub._storage[index],
                index)

    def __len__(self):
        return self.dm_lb.num_used

    def add_split(self, idx, x_L_right, x_U_left):
        """Queue a domain split. Realised on ``commit_split``.

        After this call, ``len(self)`` does NOT change yet — the original
        ``idx`` row keeps its old (x_L, x_U) until ``commit_split`` rewrites
        the upper bound to ``x_U_left`` and appends ``(x_L_right, x_U)``
        as a new row.
        """
        self.splits.append((idx, x_L_right, x_U_left))
        self.pending_domains += x_L_right.shape[0]

    def commit_split(self):
        for idx, x_L_right, x_U_left in self.splits:
            x_U = self.dm_ub._storage[idx]
            self.append(x_L_right, x_U)
            self.dm_ub._storage[idx] = x_U_left
        self.splits = []
        self.pending_domains = 0

    def add_pop(self, idx):
        self.pops.extend(
            idx.tolist() if isinstance(idx, torch.Tensor) else [idx]
        )

    def commit_pop(self):
        if not self.pops:
            return
        pops_set = set(self.pops)
        keep_indices = [
            i for i in range(self.dm_lb.num_used) if i not in pops_set
        ]
        keep_indices = torch.tensor(keep_indices, dtype=torch.long)

        num_kept = len(keep_indices)
        old_num_used = self.dm_lb.num_used

        lb_kept = self.dm_lb._storage[keep_indices]
        ub_kept = self.dm_ub._storage[keep_indices]

        if num_kept < old_num_used:
            extra = old_num_used - num_kept
            self.dm_lb.pop(extra)
            self.dm_ub.pop(extra)

        self.dm_lb._storage[:num_kept] = lb_kept
        self.dm_ub._storage[:num_kept] = ub_kept

        if num_kept > old_num_used:
            self.dm_lb.append(lb_kept[old_num_used:])
            self.dm_ub.append(ub_kept[old_num_used:])

        self.pops = []

    def commit(self):
        """Realise queued splits and pops, in that order."""
        self.commit_split()
        self.commit_pop()

    def update_data(self, idx, lb, ub):
        self.dm_lb._storage[idx.cpu()] = lb.cpu()
        self.dm_ub._storage[idx.cpu()] = ub.cpu()

    # ----- checkpoint i/o --------------------------------------------------- #
    def save(self, path):
        domains = (
            self.dm_lb._storage[:self.dm_lb.num_used],
            self.dm_ub._storage[:self.dm_ub.num_used],
        )
        torch.save(domains, path)

    def clear(self):
        self.dm_lb.pop(self.dm_lb.num_used)
        self.dm_ub.pop(self.dm_ub.num_used)
        self.splits = []
        self.pending_domains = 0

    def load_checkpoint(self, path):
        self.clear()
        data = torch.load(path)
        if len(data) == 3:
            dm_lb, dm_ub, _ = data                  # legacy 3-tuple format
        else:
            dm_lb, dm_ub = data
        self.dm_lb.append(dm_lb)
        self.dm_ub.append(dm_ub)
        logger.info(f'{dm_lb.shape[0]} domains loaded from {path}')


def get_data_loader(dataset, batch_size, shuffle=True, num_workers=0):
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False,
        pin_memory=True, num_workers=num_workers,
    )


def prepare_dataset(*,
                    lower_limit: Sequence[float],
                    upper_limit: Sequence[float],
                    hole_lower: Optional[Sequence[float]] = None,
                    hole_upper: Optional[Sequence[float]] = None,
                    hole_size: float = 0.0,
                    max_init_size: float | Sequence[float] = 1.0,
                    scale_input: float = 1.0) -> InputDomainDataset:
    """Factory: build the input-domain pool.

    Keyword-only so the caller doesn't accidentally swap two ROI bounds.
    """
    return InputDomainDataset(
        lower_limit=lower_limit, upper_limit=upper_limit,
        hole_lower=hole_lower, hole_upper=hole_upper,
        hole_size=hole_size, max_init_size=max_init_size,
        scale_input=scale_input,
    )
