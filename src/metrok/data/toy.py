"""Datasets da etapa 0: XOR e espirais 2D.

O dataset usa uma seed própria e fixa, independente da seed da rodada: todas as seeds e
todas as regras veem exatamente os mesmos pontos.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Split:
    x: torch.Tensor
    y: torch.Tensor
    # Aplicada a cada lote (ex.: uint8 → float normalizado). None = x já está pronto.
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None

    def to(self, device) -> "Split":
        return Split(self.x.to(device), self.y.to(device), self.transform)

    def prep(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.transform is None else self.transform(x)

    def __len__(self) -> int:
        return len(self.y)

    def chunks(self, size: int):
        """Lotes em ordem, já transformados (avaliação)."""
        for i in range(0, len(self), size):
            yield self.prep(self.x[i : i + size]), self.y[i : i + size]


@dataclass
class ToyDataset:
    train: Split
    test: Split
    n_classes: int


def make_xor() -> ToyDataset:
    x = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    y = torch.tensor([0, 1, 1, 0])
    split = Split(x, y)
    return ToyDataset(train=split, test=split, n_classes=2)


def make_spirals(
    n_per_class: int = 500,
    noise: float = 0.3,
    turns: float = 2.0,
    test_frac: float = 0.2,
    seed: int = 0,
) -> ToyDataset:
    """Duas espirais entrelaçadas, normalizadas para mais ou menos [-1, 1]."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for cls in range(2):
        t = np.sqrt(rng.random(n_per_class)) * turns * 2 * np.pi
        r = t
        angle = t + cls * np.pi
        pts = np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1)
        pts += rng.normal(scale=noise, size=pts.shape)
        xs.append(pts)
        ys.append(np.full(n_per_class, cls))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    x = x / np.abs(x).max()
    perm = rng.permutation(len(x))
    x, y = x[perm], y[perm]
    n_test = int(len(x) * test_frac)
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    return ToyDataset(
        train=Split(xt[n_test:], yt[n_test:]), test=Split(xt[:n_test], yt[:n_test]), n_classes=2
    )


def batches(split: Split, batch_size: int, generator: torch.Generator):
    """Ordem dos dados vinda de um gerador próprio (equivalente ao DataLoader com seed)."""
    n = len(split.x)
    perm = torch.randperm(n, generator=generator).to(split.x.device)
    for i in range(0, n, batch_size):
        idx = perm[i : i + batch_size]
        yield split.prep(split.x[idx]), split.y[idx]
