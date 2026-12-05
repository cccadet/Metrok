"""Volta em blocos: a camada de baixo recebe o erro só do seu bloco de cima.

Os canais de cada camada são divididos em G grupos; o grupo i de cima liga só ao grupo i de baixo.
A volta vira G convoluções comuns com C/G canais cada (custo C²/G).
"""

import torch
from torch.nn import grad as nn_grad


def diag_blocks(w: torch.Tensor, G: int) -> torch.Tensor:
    """Os blocos da diagonal de W (C_cima, C_baixo, k, k) em G grupos, na forma de pesos de uma
    convolução em grupos: (C_cima, C_baixo/G, k, k). O grupo g de cima liga só ao grupo g de baixo."""
    c_up, c_low = w.shape[:2]
    blocks = w.view(G, c_up // G, G, c_low // G, *w.shape[2:])
    return torch.cat([blocks[i, :, i] for i in range(G)])


def grouped_input(shape, w, g, layer, G: int, impl: str = "split") -> torch.Tensor:
    """Volta da escuta em G grupos: o grupo i de cima chega só ao grupo i de baixo.

    impl "grouped": uma convolução em grupos do cudnn (algoritmos mal otimizados, custo instável).
    impl "split": G convoluções comuns, uma por grupo, com C/G canais cada (custo C²/G estável)."""
    if impl == "grouped":
        return nn_grad.conv2d_input(shape, w, g, layer.stride, layer.padding, layer.dilation, G)
    c_low = shape[1] // G
    sub = torch.Size((shape[0], c_low, *shape[2:]))
    parts = [
        nn_grad.conv2d_input(sub, wi, gi.contiguous(), layer.stride, layer.padding, layer.dilation)
        for wi, gi in zip(w.chunk(G), g.chunk(G, 1))
    ]
    return torch.cat(parts, 1)


def grouped_weight(x, wshape, dz, layer, G: int, impl: str = "split") -> torch.Tensor:
    """Correlação ⟨Δz ⊗ ξ⟩ só dentro de cada grupo (forma da escuta em grupos)."""
    if impl == "grouped":
        return nn_grad.conv2d_weight(x, wshape, dz, layer.stride, layer.padding, layer.dilation, G)
    sub = (wshape[0] // G, *wshape[1:])
    parts = [
        nn_grad.conv2d_weight(
            xi.contiguous(), sub, di.contiguous(), layer.stride, layer.padding, layer.dilation
        )
        for xi, di in zip(x.chunk(G, 1), dz.chunk(G, 1))
    ]
    return torch.cat(parts)
