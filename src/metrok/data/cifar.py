"""CIFAR-10 inteiro em uint8 no dispositivo (150 MB) e normalizado a cada lote.

Sem aumento de dados: o plano não pede, e todas as regras veem exatamente as mesmas imagens.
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


def make_cifar10(root: Path = DATA_DIR) -> ToyDataset:
    from torchvision.datasets import CIFAR10

    def load(train: bool) -> Split:
        ds = CIFAR10(root=str(root), train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()  # (N, 3, 32, 32) uint8
        return Split(x, torch.tensor(ds.targets, dtype=torch.long), Normalize())

    return ToyDataset(train=load(True), test=load(False), n_classes=10)
