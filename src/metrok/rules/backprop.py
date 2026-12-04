import torch.nn.functional as F

from metrok.rules.base import LearningRule, StepStats


class Backprop(LearningRule):
    name = "backprop"

    def compute_grads(self, model, x, y):
        for p in model.parameters():
            p.grad = None
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        return StepStats(loss=loss.detach(), logits=logits.detach())
