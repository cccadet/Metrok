"""CIFAR-10 inteiro em uint8 no dispositivo (150 MB) e normalizado a cada lote.

Sem aumento de dados por padrão: o plano não pede. `augmented` liga recortes e espelhamento só no
treino, com gerador próprio, para todas as regras verem os mesmos recortes na mesma seed.
"""

from pathlib import Path

import torch

from metrok.data.toy import Split, ToyDataset

DATA_DIR = Path("data")
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class Normalize:
    """uint8 (B, 3, 32, 32) → float normalizado por canal. Classe (não lambda) para poder
    ir para os processos filhos."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
        return (x.float().div_(255) - mean) / std


class CropFlip:
    """Aumento padrão do CIFAR-10, em lote e na GPU: borda de `pad` pixels (zeros, no uint8),
    recorte aleatório 32×32 e espelhamento horizontal com 50% de chance. Depois aplica `base`."""

    def __init__(self, generator: torch.Generator, base=None, pad: int = 4):
        self.g, self.base, self.pad = generator, base, pad

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        n, _, h, w = x.shape
        p, dev = self.pad, x.device
        xp = torch.nn.functional.pad(x, (p, p, p, p))
        oy = torch.randint(0, 2 * p + 1, (n,), generator=self.g, device=dev)
        ox = torch.randint(0, 2 * p + 1, (n,), generator=self.g, device=dev)
        flip = torch.rand(n, generator=self.g, device=dev) < 0.5
        rows = oy[:, None] + torch.arange(h, device=dev)  # (n, h)
        cols = ox[:, None] + torch.arange(w, device=dev)  # (n, w)
        cols = torch.where(flip[:, None], cols.flip(1), cols)
        b = torch.arange(n, device=dev)[:, None, None]
        out = xp[b, :, rows[:, :, None], cols[:, None, :]]  # (n, h, w, C)
        out = out.permute(0, 3, 1, 2).contiguous()
        return out if self.base is None else self.base(out)


def augmented(split: Split, generator: torch.Generator) -> Split:
    """Mesmo split, com recortes e espelhamento aplicados a cada lote de treino."""
    return Split(split.x, split.y, CropFlip(generator, split.transform))


def make_cifar10(root: Path = DATA_DIR) -> ToyDataset:
    from torchvision.datasets import CIFAR10

    def load(train: bool) -> Split:
        ds = CIFAR10(root=str(root), train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()  # (N, 3, 32, 32) uint8
        return Split(x, torch.tensor(ds.targets, dtype=torch.long), Normalize())

    return ToyDataset(train=load(True), test=load(False), n_classes=10)
