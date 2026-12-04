"""Interface comum das regras de aprendizado.

Toda regra só escreve `.grad` nos parâmetros do modelo (um pseudo-gradiente, no sentido
de descida). O loop de treino e o otimizador são os mesmos para todas as regras.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class StepStats:
    loss: torch.Tensor  # escalar, sem grafo
    logits: torch.Tensor  # sem grafo
    # Estatísticas por camada (1..L), ex.: {"dissonance/1": tensor(...)}
    extras: dict[str, torch.Tensor] = field(default_factory=dict)


class LearningRule(ABC):
    name: str = "rule"

    def setup(self, model: nn.Module, seed: int, device: torch.device) -> None:
        """Cria estado fixo da regra (ex.: matrizes de feedback). Padrão: nada."""

    @abstractmethod
    def compute_grads(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> StepStats:
        """Escreve o pseudo-gradiente em `p.grad` para todo parâmetro treinável."""

    def params(self) -> dict:
        """Hiperparâmetros da regra, para registro."""
        return {"rule": self.name}
