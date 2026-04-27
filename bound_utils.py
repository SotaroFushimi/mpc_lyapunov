"""Slim port of ``CT-BaB/bound_utils.py``.

Two helpers used during training-time BaB:

* ``get_bounds(model, ...)``: invokes auto_LiRPA's ``compute_bounds`` with
  the same per-method tweaks CT-BaB uses (in particular the CROWN branch
  marks Linear/Add → ReLU/LeakyReLU/Sigmoid hubs as IBP-only nodes for
  speed, and pins ``/x_next`` Linear inputs to the bounded path).

* ``get_verified_result(x_L, x_U, model, loss_func, ...)``: full
  per-batch pipeline (BoundedTensor at midpoint → forward at midpoint →
  CROWN ub → ``loss_func("verified")``).

Differences from upstream
-------------------------
* No reliance on ``args``: pass ``bound_method`` directly. Default
  ``"CROWN"`` matches CT-BaB's pendulum_small_torque settings.
* The ``AUTOLIRPA_DEBUG`` breakpoint hook is removed (debug aid only).
* ``constraints=`` keyword forwarded to ``PerturbationLpNorm`` only when
  given (CT-BaB always passes None for our pendulum config).
"""
from collections import defaultdict
from typing import Optional

import torch
from auto_LiRPA import BoundedTensor, PerturbationLpNorm
from auto_LiRPA.bound_ops import (
    BoundAdd, BoundLeakyRelu, BoundLinear, BoundRelu, BoundSigmoid,
)


def get_bounds(model, bound_method: str = "CROWN", x=None,
               x_L: Optional[torch.Tensor] = None,
               x_U: Optional[torch.Tensor] = None,
               C=None, return_A: bool = False, constraints=None):
    """Compute upper bounds (and optionally back-substituted ``A``) on
    ``model(x)`` over an L_inf input box.
    """
    if x_L is not None and x_U is not None:
        x = BoundedTensor(
            x_L,
            PerturbationLpNorm(x_L=x_L, x_U=x_U, constraints=constraints),
        )
    if isinstance(x, torch.Tensor):
        x = (x,)
    if return_A:
        needed_A_dict = defaultdict(set)
        needed_A_dict[model.output_name[0]].add(model.input_name[0])
    else:
        needed_A_dict = None

    kwargs = {
        "C": C,
        "bound_lower": False,
        "return_A": return_A,
        "needed_A_dict": needed_A_dict,
    }

    if bound_method in (
        "IBP", "CROWN-IBP", "forward", "forward+backward", "alpha-CROWN",
    ):
        ret = model.compute_bounds(x=x, method=bound_method, **kwargs)
    elif bound_method == "full-CROWN":
        ret = model.compute_bounds(x=x, method="CROWN", **kwargs)
    elif bound_method == "CROWN":
        # Mark Linear/Add hubs whose only consumers are activations as IBP
        # nodes. Same trick as CT-BaB: avoids redundant CROWN passes through
        # purely activation-bounded sub-graphs.
        def is_activation(node):
            return isinstance(
                node, (BoundRelu, BoundLeakyRelu, BoundSigmoid),
            )

        ibp_nodes = []
        for node in model.nodes():
            if (isinstance(node, (BoundLinear, BoundAdd))
                    and len(node.output_name) > 0):
                relu_only_in_out = True
                for out_name in node.output_name:
                    if not is_activation(model[out_name]):
                        relu_only_in_out = False
                        break
                if relu_only_in_out:
                    ibp_nodes.append(node.name)

        for node in model.nodes():
            if (isinstance(node, BoundLinear)
                    and node.inputs[0].name == "/x_next"):
                node.requires_input_bounds = [0]

        ret = model.compute_bounds(
            x=x, method="crown", ibp_nodes=ibp_nodes, **kwargs,
        )
    else:
        raise NotImplementedError(bound_method)

    if len(ret) == 2:
        ub = ret[1]
        uA = None
    else:
        ub, A = ret[1:]
        uA = A[model.output_name[0]][model.input_name[0]]["uA"]

    if return_A:
        return ub, uA
    return ub


def get_verified_result(x_L: torch.Tensor, x_U: torch.Tensor, *,
                        model, loss_func, bound_method: str = "CROWN",
                        normalize: bool = True) -> dict:
    """Full per-batch verified-loss pipeline.

    Returns the dict ``loss_func("verified", ...)`` augmented with the
    raw CROWN upper bound under the key ``"ub"``.
    """
    x_M = (x_L + x_U) / 2
    ptb = PerturbationLpNorm(x_L=x_L, x_U=x_U)
    x = BoundedTensor(x_M, ptb)
    output_M = model(x)

    ub = get_bounds(model, bound_method=bound_method)
    ret = loss_func(
        loss_term="verified", y=ub, y_M=output_M, normalize=normalize,
    )
    ret["ub"] = ub
    return ret
