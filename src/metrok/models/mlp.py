import itertools
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ForwardCache:
    """acts[0] é a entrada; acts[l] é a ativação da camada escondida l; zs[l-1] é a
    pré-ativação da camada l (a última é o logit)."""

    acts: list[torch.Tensor]
    zs: list[torch.Tensor]

    @property
    def logits(self) -> torch.Tensor:
        return self.zs[-1]


ACTIVATIONS = {
    "tanh": (torch.tanh, lambda z, a: 1 - a * a),
    "relu": (torch.relu, lambda z, a: (z > 0).to(z.dtype)),
}


class MLP(nn.Module):
    def __init__(self, sizes: list[int], activation: str = "tanh"):
        super().__init__()
        self.sizes = list(sizes)
        self.activation = activation
        self.act_fn, self.act_deriv = ACTIVATIONS[activation]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in itertools.pairwise(sizes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_cache(x).logits

    def forward_cache(self, x: torch.Tensor) -> ForwardCache:
        acts, zs = [x], []
        h = x
        for i, layer in enumerate(self.layers):
            z = layer(h)
            zs.append(z)
            if i < len(self.layers) - 1:
                h = self.act_fn(z)
                acts.append(h)
        return ForwardCache(acts=acts, zs=zs)

    def derivative(self, layer_idx: int, cache: ForwardCache) -> torch.Tensor:
        """f'(z) da camada escondida `layer_idx` (1-based, como em acts)."""
        return self.act_deriv(cache.zs[layer_idx - 1], cache.acts[layer_idx])
