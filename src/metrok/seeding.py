"""Seeds e estado inicial compartilhado entre regras.

Para cada (modelo, seed) os pesos iniciais são gerados uma vez, salvos em disco e
carregados por todas as regras. Matriz B do DFA, fases e ordem dos dados usam
`torch.Generator` próprios, derivados da seed por um deslocamento fixo, para não mexer
na sequência uns dos outros.
"""

import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

INIT_DIR = Path("checkpoints/init")

# Deslocamentos para derivar geradores independentes da mesma seed.
STREAM_INIT = 0
STREAM_DATA = 1_000
STREAM_FEEDBACK = 2_000
STREAM_PHASE = 3_000
STREAM_AUGMENT = 6_000  # 4_000 e 5_000 estão nas sondas


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_generator(seed: int, stream: int, device="cpu") -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(seed + stream)
    return g


def init_weights_(model: nn.Module, generator: torch.Generator) -> None:
    """Uniforme em ±1/sqrt(fan_in), como o padrão do nn.Linear, mas com gerador próprio."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                bound = 1 / math.sqrt(module.weight[0].numel())  # fan_in
                nn.init.uniform_(module.weight, -bound, bound, generator=generator)
                if module.bias is not None:
                    nn.init.uniform_(module.bias, -bound, bound, generator=generator)


def load_shared_init(
    model: nn.Module, name: str, seed: int, init_dir: Path = INIT_DIR, init_fn=None
) -> Path:
    """Carrega o estado inicial salvo para (name, seed); cria e salva se ainda não existe.
    `init_fn(model, generator)` troca a inicialização padrão (init_weights_)."""
    path = Path(init_dir) / f"{name}_seed{seed}.pt"
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu"))
    else:
        (init_fn or init_weights_)(model, make_generator(seed, STREAM_INIT))
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
    return path
