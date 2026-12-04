import torch
import torch.nn.functional as F
from torch import nn

from metrok.rules.base import LearningRule


def _grads(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }


def gradient_alignment(
    model: nn.Module, rule: LearningRule, x: torch.Tensor, y: torch.Tensor
) -> dict[str, float]:
    """Cosseno entre o pseudo-gradiente da regra e o gradiente do backprop, por matriz de
    pesos, no mesmo lote. Limpa os .grad no fim."""
    rule.compute_grads(model, x, y)
    rule_g = _grads(model)
    for p in model.parameters():
        p.grad = None
    F.cross_entropy(model(x), y).backward()
    bp_g = _grads(model)
    for p in model.parameters():
        p.grad = None
    out = {}
    for name, g in rule_g.items():
        if not name.endswith("weight"):
            continue
        cos = F.cosine_similarity(g.flatten(), bp_g[name].flatten(), dim=0)
        out[f"grad_cos/{name.removesuffix('.weight')}"] = cos.item()
    return out


@torch.no_grad()
def accuracy(model: nn.Module, split, chunk: int = 1000) -> float:
    """Acurácia em lotes de `chunk`: avaliar tudo de uma vez estoura a memória nas CNNs."""
    correct = torch.zeros((), device=split.y.device)
    for x, y in split.chunks(chunk):
        correct += (model(x).argmax(1) == y).sum()
    return correct.item() / len(split)
