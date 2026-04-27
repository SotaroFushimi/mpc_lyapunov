"""Smoke tests for ported tensor_storage / dataset / split modules.

Stdlib-only harness (env GenLyap_CROWN does not have pytest).
Run via:
    python mpc_lyapunov/tests/test_dataset_split.py
"""
import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))                                   # mpc_lyapunov/
sys.path.insert(0, str(_HERE.parent.parent.parent / "alpha-beta-CROWN" / "auto_LiRPA"))

import torch

from tensor_storage import TensorStorage
from dataset import InputDomainDataset, prepare_dataset, get_data_loader
from split import (
    bf_split, split_with_decision,
    get_branching_decision_naive,
)


# --------------------------------------------------------------------- #
# tensor_storage                                                        #
# --------------------------------------------------------------------- #
def test_tensor_storage_append_and_index():
    s = TensorStorage((1, 3))                                                  # batch x feat=3
    s.append(torch.tensor([[1., 2., 3.]]))
    s.append(torch.tensor([[4., 5., 6.], [7., 8., 9.]]))
    assert len(s) == 3
    # __getitem__ via tensor() proxy
    assert torch.equal(s[0], torch.tensor([1., 2., 3.]))
    assert torch.equal(s[2], torch.tensor([7., 8., 9.]))


def test_tensor_storage_pop_returns_tail_and_shrinks():
    s = TensorStorage((1, 2))
    s.append(torch.tensor([[1., 1.]]))
    s.append(torch.tensor([[2., 2.]]))
    s.append(torch.tensor([[3., 3.]]))
    tail = s.pop(2)
    assert tail.shape == (2, 2)
    assert torch.equal(tail, torch.tensor([[2., 2.], [3., 3.]]))
    assert len(s) == 1


def test_tensor_storage_grows_through_switching_size():
    s = TensorStorage((1, 1), initial_size=4, switching_size=8)
    for i in range(20):
        s.append(torch.tensor([[float(i)]]))
    assert len(s) == 20
    assert s.tensor().sum().item() == sum(range(20))


# --------------------------------------------------------------------- #
# dataset                                                               #
# --------------------------------------------------------------------- #
def test_dataset_initial_tessellation_no_hole():
    """ROI [-12,12]^2 with max_init_size=12 should produce 4 boxes."""
    ds = InputDomainDataset(
        lower_limit=[-12.0, -12.0], upper_limit=[12.0, 12.0],
        hole_size=0.0, max_init_size=12.0,
    )
    # Each axis has width 24 / 12 = 2 boxes; in 2D = 4 boxes. The "axis
    # straddles 0 so num_splits even" rule keeps it at 2.
    assert len(ds) == 4
    # Boxes must tile the ROI.
    lb = ds.dm_lb._storage[:len(ds)]
    ub = ds.dm_ub._storage[:len(ds)]
    assert torch.allclose(lb.min(dim=0).values, torch.tensor([-12., -12.]))
    assert torch.allclose(ub.max(dim=0).values, torch.tensor([12., 12.]))


def test_dataset_dataloader_yields_batches_and_idx():
    ds = InputDomainDataset(
        lower_limit=[-12.0, -12.0], upper_limit=[12.0, 12.0],
        hole_size=0.0, max_init_size=12.0,
    )
    loader = get_data_loader(ds, batch_size=2, shuffle=False, num_workers=0)
    seen = []
    for x_L, x_U, idx in loader:
        assert x_L.shape == x_U.shape
        assert x_L.shape[-1] == 2
        assert idx.shape[0] == x_L.shape[0]
        seen.append(idx)
    seen = torch.cat(seen)
    assert sorted(seen.tolist()) == list(range(len(ds)))


def test_dataset_split_commit_grows_pool_and_shrinks_box():
    # Use a non-zero-straddling ROI so the initial dataset has a single
    # 2x2 box (no straddling-0 even-bump). Splitting axis 0 at midpoint
    # gives a clean assertion at 1.0.
    ds = InputDomainDataset(
        lower_limit=[0.0, 0.0], upper_limit=[2.0, 2.0],
        hole_size=0.0, max_init_size=3.0,
    )
    assert len(ds) == 1
    n0 = len(ds)
    # Split row 0 along axis 0 at midpoint = 1.0.
    idx = torch.tensor([0])
    x_L = ds.dm_lb._storage[:1].clone()
    x_U = ds.dm_ub._storage[:1].clone()
    decision = torch.tensor([[0]])                                              # axis 0
    x_L_right, x_U_left = split_with_decision(x_L, x_U, decision)
    ds.add_split(idx, x_L_right, x_U_left)
    assert ds.pending_domains == 1
    ds.commit_split()
    assert len(ds) == n0 + 1
    # Original row 0: upper bound on axis 0 set to 1.0 (=x_U_left).
    assert ds.dm_ub._storage[0, 0].item() == 1.0
    # New row at end: lower bound on axis 0 set to 1.0 (=x_L_right).
    assert ds.dm_lb._storage[len(ds)-1, 0].item() == 1.0
    # New row preserved original upper [2.0, 2.0].
    assert ds.dm_ub._storage[len(ds)-1, 0].item() == 2.0


# --------------------------------------------------------------------- #
# split                                                                 #
# --------------------------------------------------------------------- #
def test_bf_split_two_branches_per_axis():
    x_L = torch.tensor([[-1.0, -1.0]])
    x_U = torch.tensor([[ 1.0,  1.0]])
    new_L, new_U = bf_split(x_L, x_U, ratio=0.5, three_branch=False)
    assert new_L.shape == (2, 2, 1, 2)                                          # branches, axes, batch, dim
    # Axis 0: branch 0 keeps lower half (x_U[0,0] == 0)
    assert new_U[0, 0, 0, 0].item() == 0.0
    # Axis 0: branch 1 keeps upper half (x_L[0,0] == 0)
    assert new_L[1, 0, 0, 0].item() == 0.0
    # Other axis untouched in branch 0/axis 0 split
    assert new_L[0, 0, 0, 1].item() == -1.0
    assert new_U[0, 0, 0, 1].item() ==  1.0


def test_split_with_decision_per_row():
    x_L = torch.tensor([[-1.0, -1.0], [-2.0, -2.0]])
    x_U = torch.tensor([[ 1.0,  1.0], [ 2.0,  2.0]])
    decision = torch.tensor([0, 1])                                             # row0: axis 0; row1: axis 1
    x_L_right, x_U_left = split_with_decision(x_L, x_U, decision)
    # Row 0, axis 0 split at 0.0
    assert x_L_right[0, 0].item() == 0.0
    assert x_U_left [0, 0].item() == 0.0
    # Row 1, axis 1 split at 0.0
    assert x_L_right[1, 1].item() == 0.0
    assert x_U_left [1, 1].item() == 0.0
    # Other axes preserved
    assert x_L_right[0, 1].item() == -1.0
    assert x_U_left [1, 0].item() ==  2.0


def test_naive_branching_picks_widest_axis():
    x_L = torch.tensor([[ 0.0,  0.0]])                                          # box [0,1] x [0,5]
    x_U = torch.tensor([[ 1.0,  5.0]])
    decision = get_branching_decision_naive(x_L, x_U, hint=False)
    assert decision.item() == 1                                                 # axis 1 wider


def test_naive_branching_hint_prefers_zero_straddle():
    x_L = torch.tensor([[-0.4,  3.0]])                                          # axis 0 straddles 0; axis 1 wider
    x_U = torch.tensor([[ 0.4,  9.0]])                                          # axis 1 width 6 > axis 0 width 0.8
    decision_hint = get_branching_decision_naive(x_L, x_U, hint=True)
    assert decision_hint.item() == 0                                            # hint promotes axis 0


def test_prepare_dataset_kwargs_only():
    ds = prepare_dataset(
        lower_limit=[-1.0, -1.0], upper_limit=[1.0, 1.0],
        hole_size=0.0, max_init_size=2.0,
    )
    assert isinstance(ds, InputDomainDataset)
    assert len(ds) > 0


def _run():
    tests = [
        test_tensor_storage_append_and_index,
        test_tensor_storage_pop_returns_tail_and_shrinks,
        test_tensor_storage_grows_through_switching_size,
        test_dataset_initial_tessellation_no_hole,
        test_dataset_dataloader_yields_batches_and_idx,
        test_dataset_split_commit_grows_pool_and_shrinks_box,
        test_bf_split_two_branches_per_axis,
        test_split_with_decision_per_row,
        test_naive_branching_picks_widest_axis,
        test_naive_branching_hint_prefers_zero_straddle,
        test_prepare_dataset_kwargs_only,
    ]
    n_pass = n_fail = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            n_pass += 1
        except Exception:
            print(f"FAIL  {t.__name__}")
            traceback.print_exc()
            n_fail += 1
    print(f"\n{n_pass} passed, {n_fail} failed")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    _run()
