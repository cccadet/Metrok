"""Redes em camadas (Linear ou Conv2d com ativação entre elas) e as operações locais que as
regras usam: forward sem bias, transposta (VJP em relação à entrada) e gradiente dos pesos a
partir de um sinal na saída da camada. Assim as regras não precisam saber se a camada é densa
ou convolucional.
"""

import itertools
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import grad as nn_grad


@dataclass
class ForwardCache:
    """acts[0] é a entrada; acts[l] é a ativação da camada escondida l; zs[l-1] é a
    pré-ativação da camada l (a última é o logit). Convoluções mantêm a forma (B, C, H, W)."""

    acts: list[torch.Tensor]
    zs: list[torch.Tensor]

    @property
    def logits(self) -> torch.Tensor:
        return self.zs[-1]


ACTIVATIONS = {
    "tanh": (torch.tanh, lambda z, a: 1 - a * a),
    "relu": (torch.relu, lambda z, a: (z > 0).to(z.dtype)),
}


class LayerNet(nn.Module):
    input_shape: tuple[int, ...]

    def __init__(self, layers: list[nn.Module], activation: str = "tanh"):
        super().__init__()
        self.activation = activation
        self.act_fn, self.act_deriv = ACTIVATIONS[activation]
        self.layers = nn.ModuleList(layers)

    @staticmethod
    def _input_for(layer: nn.Module, h: torch.Tensor) -> torch.Tensor:
        return h.flatten(1) if isinstance(layer, nn.Linear) and h.dim() > 2 else h

    def apply_layer(self, i: int, h: torch.Tensor) -> torch.Tensor:
        layer = self.layers[i]
        return layer(self._input_for(layer, h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_cache(x).logits

    def forward_cache(self, x: torch.Tensor) -> ForwardCache:
        acts, zs = [x], []
        h = x
        for i in range(len(self.layers)):
            z = self.apply_layer(i, h)
            zs.append(z)
            if i < len(self.layers) - 1:
                h = self.act_fn(z)
                acts.append(h)
        return ForwardCache(acts=acts, zs=zs)

    def derivative(self, layer_idx: int, cache: ForwardCache) -> torch.Tensor:
        """f'(z) da camada escondida `layer_idx` (1-based, como em acts)."""
        return self.act_deriv(cache.zs[layer_idx - 1], cache.acts[layer_idx])

    @property
    def n_classes(self) -> int:
        return self.layers[-1].out_features

    @torch.no_grad()
    def hidden_shapes(self) -> list[tuple[int, ...]]:
        """Forma (sem o lote) de cada camada escondida."""
        p = next(self.parameters())
        x = torch.zeros(1, *self.input_shape, device=p.device, dtype=p.dtype)
        return [tuple(a.shape[1:]) for a in self.forward_cache(x).acts[1:]]

    # --- Operações locais (i é o índice 0-based em self.layers) ---------------------------

    def forward_nobias(
        self, i: int, h: torch.Tensor, weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        """W·h sem bias (acoplamento vindo da camada de baixo)."""
        layer = self.layers[i]
        w = layer.weight if weight is None else weight
        w = w.to(h.dtype)
        if isinstance(layer, nn.Linear):
            return self._input_for(layer, h) @ w.T
        return F.conv2d(h, w, None, layer.stride, layer.padding, layer.dilation, layer.groups)

    def transpose(
        self, i: int, g: torch.Tensor, in_shape: torch.Size, weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Wᵀ·g: leva um sinal da saída da camada i para a forma da entrada (`in_shape`).
        `weight` troca W por outra matriz de mesma forma (V2)."""
        layer = self.layers[i]
        w = (layer.weight if weight is None else weight).to(g.dtype)
        if isinstance(layer, nn.Linear):
            return (g @ w).reshape(in_shape)
        return nn_grad.conv2d_input(
            in_shape, w, g, layer.stride, layer.padding, layer.dilation, layer.groups
        )

    def set_param_grads(self, i: int, a_in: torch.Tensor, s: torch.Tensor) -> None:
        """Pseudo-gradiente da camada i a partir do sinal s (forma da saída) e da entrada
        a_in, com média no lote: o mesmo que o backprop faria com ∂L/∂z = s / B."""
        layer = self.layers[i]
        n = s.shape[0]
        if isinstance(layer, nn.Linear):
            layer.weight.grad = s.T @ self._input_for(layer, a_in) / n
            layer.bias.grad = s.mean(0)
        else:
            layer.weight.grad = (
                nn_grad.conv2d_weight(
                    a_in,
                    layer.weight.shape,
                    s,
                    layer.stride,
                    layer.padding,
                    layer.dilation,
                    layer.groups,
                )
                / n
            )
            layer.bias.grad = s.sum((0, 2, 3)) / n


class MLP(LayerNet):
    def __init__(self, sizes: list[int], activation: str = "tanh"):
        super().__init__([nn.Linear(a, b) for a, b in itertools.pairwise(sizes)], activation)
        self.sizes = list(sizes)
        self.input_shape = (sizes[0],)
