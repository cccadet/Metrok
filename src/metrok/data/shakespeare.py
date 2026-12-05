"""TinyShakespeare em nível de caractere (o benchmark do nanoGPT: shakespeare_char).

Mesmo preparo do nanoGPT: vocabulário = caracteres do texto inteiro (65), 90% treino e 10%
validação, na ordem do texto.
"""

import urllib.request
from pathlib import Path

import torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
PATH = Path("data/shakespeare_char/input.txt")


def load(path: Path = PATH) -> tuple[torch.Tensor, torch.Tensor, int]:
    """(treino, validação, tamanho do vocabulário), como tensores de índices uint8."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    text = path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.uint8)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def get_batch(data: torch.Tensor, batch: int, block: int, g: torch.Generator):
    """Trechos aleatórios (como o get_batch do nanoGPT), com gerador próprio."""
    ix = torch.randint(len(data) - block, (batch,), generator=g, device=g.device)
    off = torch.arange(block + 1, device=data.device)
    chunk = data[ix[:, None].to(data.device) + off].long()
    return chunk[:, :-1], chunk[:, 1:]
