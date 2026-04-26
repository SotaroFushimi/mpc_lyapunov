"""Base feedforward network, compatible with auto_LiRPA tracing.

Width can be a single int (uniform hidden width) or a list of ints
(per-hidden-layer widths). The list convention matches CT-BaB's
`models/nn.py:FFNet`: with depth=D and width=[w_0, ..., w_{D-2}], the
network is Linear(in, w_0) -> act -> Linear(w_0, w_1) -> act -> ... ->
Linear(w_{D-2}, out). depth=1 collapses to a single Linear(in, out).
"""

from typing import List, Union

import torch.nn as nn


class FFNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, depth: int,
                 width: Union[int, List[int]], activation: str = "relu"):
        super().__init__()
        assert depth >= 1
        act = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "tanh": nn.Tanh}[activation]

        if isinstance(width, int):
            width = [width]
        if len(width) == 1:
            width = width * (depth - 1)
        if depth > 1:
            assert len(width) == depth - 1, (
                f"width list length {len(width)} must equal depth-1 ({depth-1})"
            )
        self.width = width

        if depth == 1:
            layers = [nn.Linear(in_dim, out_dim)]
        else:
            layers = [nn.Linear(in_dim, width[0]), act()]
            for i in range(depth - 2):
                layers.append(nn.Linear(width[i], width[i + 1]))
                layers.append(act())
            layers.append(nn.Linear(width[-1], out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
