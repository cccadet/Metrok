import torch.nn.functional as F

from metrok.rules.base import LearningRule, StepStats


class ReadoutOnly(LearningRule):
    """Controle: só a camada de saída aprende (gradiente exato); escondidas ficam no
    estado inicial. Mostra quanto da acurácia vem só das features aleatórias."""

    name = "readout"

    def compute_grads(self, model, x, y):
        for p in model.parameters():
            p.grad = None
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        for layer in model.layers[:-1]:
            for p in layer.parameters():
                p.grad = None
        return StepStats(loss=loss.detach(), logits=logits.detach())
