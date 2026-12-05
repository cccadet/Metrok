"""ResNet-18 de CIFAR (3×3 na entrada, sem maxpool) com ida e volta manuais, sem grafo.

`model(x)` é a ida normal do PyTorch (para o backprop por autograd e para a avaliação).
`forward_cache` e `backward_manual` fazem a mesma conta à mão em `torch.no_grad()`, guardando só
o que a volta precisa: a entrada de cada convolução (para ΔW) e a entrada, a média e 1/σ de cada
BatchNorm. As máscaras da ReLU vêm das próprias saídas guardadas (a > 0), sem tensor extra.
BatchNorm, ReLU e convolução usam os mesmos kernels fundidos que o autograd usa.

A volta só difere entre as regras em como o erro atravessa cada convolução para a camada de baixo:
`conv_back(name, conv, grad_out, input_shape) -> grad_input` (None = Wᵀ completo). Todo o resto (BatchNorm, ReLU,
atalhos, média global, densa) é a conta exata e local.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = None
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.shortcut is None else self.shortcut(x)))


@dataclass
class BNCache:
    z: torch.Tensor  # entrada do BatchNorm (saída da convolução)
    mean: torch.Tensor
    invstd: torch.Tensor


@dataclass
class ResNetCache:
    x: torch.Tensor
    stem_bn: BNCache = None
    stem_out: torch.Tensor = None
    blocks: list = field(default_factory=list)  # por bloco: dict com os tensores guardados
    pooled: torch.Tensor = None
    logits: torch.Tensor = None


def _bn_forward(bn: nn.BatchNorm2d, z: torch.Tensor) -> tuple[torch.Tensor, BNCache]:
    """BatchNorm em modo de treino (kernel fundido do PyTorch; atualiza as médias móveis)."""
    out, mean, invstd = torch.ops.aten.native_batch_norm(
        z, bn.weight, bn.bias, bn.running_mean, bn.running_var, True, bn.momentum, bn.eps
    )
    bn.num_batches_tracked += 1
    return out, BNCache(z, mean, invstd)


def _bn_backward(bn: nn.BatchNorm2d, c: BNCache, dy: torch.Tensor) -> torch.Tensor:
    """Volta exata do BatchNorm; local por canal. Escreve .grad de γ e β."""
    dx, bn.weight.grad, bn.bias.grad = torch.ops.aten.native_batch_norm_backward(
        dy,
        c.z,
        bn.weight,
        bn.running_mean,
        bn.running_var,
        c.mean,
        c.invstd,
        True,
        bn.eps,
        [True, True, True],
    )
    return dx


def _relu_backward(g: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    return torch.ops.aten.threshold_backward(g, out, 0)


def _conv_backward(conv: nn.Conv2d, x, dz, name, conv_back):
    """Escreve .grad de W (erro × entrada, local) e devolve o erro para a camada de baixo.

    conv_back None = Wᵀ completo (backprop), numa só chamada fundida; senão
    conv_back(name, conv, dz, input_shape) decide a volta e W.grad sai à parte."""
    need_input = name is not None
    mask = [need_input and conv_back is None, True, False]
    gi, conv.weight.grad, _ = torch.ops.aten.convolution_backward(
        dz, x, conv.weight, None, conv.stride, conv.padding, conv.dilation,
        False, [0, 0], conv.groups, mask,
    )  # fmt: skip
    if need_input and conv_back is not None:
        gi = conv_back(name, conv, dz, x.shape)
    return gi


class ResNet18(nn.Module):
    def __init__(self, n_classes: int = 10, widths=(64, 128, 256, 512)):
        super().__init__()
        self.conv1 = nn.Conv2d(3, widths[0], 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(widths[0])
        blocks, c_in = [], widths[0]
        for i, w in enumerate(widths):
            for j in range(2):
                stride = 2 if (i > 0 and j == 0) else 1
                blocks.append(BasicBlock(c_in, w, stride))
                c_in = w
        self.blocks = nn.ModuleList(blocks)
        self.fc = nn.Linear(c_in, n_classes)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        for b in self.blocks:
            out = b(out)
        return self.fc(out.mean((2, 3)))

    def named_convs(self):
        """Convoluções que mandam erro para baixo (todas menos a da entrada)."""
        for i, b in enumerate(self.blocks):
            yield f"blocks.{i}.conv1", b.conv1
            yield f"blocks.{i}.conv2", b.conv2
            if b.shortcut is not None:
                yield f"blocks.{i}.shortcut", b.shortcut[0]

    @torch.no_grad()
    def forward_cache(self, x: torch.Tensor) -> ResNetCache:
        c = ResNetCache(x=x)
        z, c.stem_bn = _bn_forward(self.bn1, self.conv1(x))
        out = F.relu_(z)
        c.stem_out = out
        for b in self.blocks:
            d = {"x": out}
            z1, d["bn1"] = _bn_forward(b.bn1, b.conv1(out))
            a1 = F.relu_(z1)
            d["a1"] = a1
            z2, d["bn2"] = _bn_forward(b.bn2, b.conv2(a1))
            if b.shortcut is None:
                s = out
            else:
                s, d["bns"] = _bn_forward(b.shortcut[1], b.shortcut[0](out))
            out = F.relu_(z2.add_(s))
            d["out"] = out
            c.blocks.append(d)
        c.pooled = out.mean((2, 3))
        c.logits = self.fc(c.pooled)
        return c

    @torch.no_grad()
    def backward_manual(self, c: ResNetCache, d_logits: torch.Tensor, conv_back=None) -> None:
        """Escreve .grad em todos os parâmetros. `d_logits` = ∂perda/∂logits.

        Consome o cache: cada tensor sai dele assim que a volta não precisa mais (como o autograd
        faz com o grafo), para o pico de memória não somar a ida inteira com a volta."""
        self.fc.weight.grad = d_logits.T @ c.pooled
        self.fc.bias.grad = d_logits.sum(0)
        g = d_logits @ self.fc.weight  # densa: volta exata (a escuta por solo lê W)
        last = c.blocks[-1]["out"]
        g = (g / (last.shape[2] * last.shape[3]))[:, :, None, None].expand_as(last)
        for i in range(len(self.blocks) - 1, -1, -1):
            b, d = self.blocks[i], c.blocks.pop()
            g = _relu_backward(g, d.pop("out"))  # ReLU da saída do bloco
            # caminho principal
            dz2 = _bn_backward(b.bn2, d.pop("bn2"), g)
            a1 = d.pop("a1")
            g1 = _conv_backward(b.conv2, a1, dz2, f"blocks.{i}.conv2", conv_back)
            del dz2
            g1 = _relu_backward(g1, a1)
            del a1
            dz1 = _bn_backward(b.bn1, d.pop("bn1"), g1)
            del g1
            x = d.pop("x")
            g_in = _conv_backward(b.conv1, x, dz1, f"blocks.{i}.conv1", conv_back)
            del dz1
            # atalho: identidade (o erro passa direto) ou 1×1 com BatchNorm
            if b.shortcut is None:
                g_in = g_in.add_(g)
            else:
                conv, bn = b.shortcut
                dzs = _bn_backward(bn, d.pop("bns"), g)
                g_in = g_in.add_(_conv_backward(conv, x, dzs, f"blocks.{i}.shortcut", conv_back))
                del dzs
            del x
            g = g_in
        g = _relu_backward(g, c.stem_out)
        c.stem_out = None
        dz = _bn_backward(self.bn1, c.stem_bn, g)
        c.stem_bn = None
        _conv_backward(self.conv1, c.x, dz, None, None)  # a entrada não precisa de erro
