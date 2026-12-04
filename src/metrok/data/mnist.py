"""MNIST inteiro em tensores (cabe com folga na GPU: ~220 MB em fp32).

Sem DataLoader: o lote sai por indexação de um tensor já no dispositivo, com a ordem vinda
de um gerador próprio (`data.toy.batches`).
"""

from pathlib import Path

import torch

from metrok.data.toy import Split, ToyDataset

DATA_DIR = Path("data")
MEAN, STD = 0.1307, 0.3081


def make_mnist(root: Path = DATA_DIR) -> ToyDataset:
    from torchvision.datasets import MNIST

    def load(train: bool) -> Split:
        ds = MNIST(root=str(root), train=train, download=True)
        x = ds.data.reshape(len(ds.data), -1).float().div_(255).sub_(MEAN).div_(STD)
        return Split(x, ds.targets.long())

    return ToyDataset(train=load(True), test=load(False), n_classes=10)
