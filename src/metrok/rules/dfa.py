"""Direct Feedback Alignment (Nøkland, 2016).

O erro da saída e = softmax − onehot vai direto para cada camada escondida l por uma
matriz fixa aleatória B_l: δ_l = (e B_l) ⊙ f'(z_l).
"""

import math

import torch
import torch.nn.functional as F

from metrok.models.mlp import LayerNet
from metrok.rules.base import LearningRule, StepStats
from metrok.seeding import STREAM_FEEDBACK, make_generator


class DFA(LearningRule):
    name = "dfa"

    def __init__(self):
        self.B: list[torch.Tensor] = []

    def setup(self, model: LayerNet, seed, device):
        g = make_generator(seed, STREAM_FEEDBACK)
        n_out = model.n_classes
        self.B = []
        for shape in model.hidden_shapes():
            bound = 1 / math.sqrt(n_out)
            b = (torch.rand(n_out, math.prod(shape), generator=g) * 2 - 1) * bound
            self.B.append(b.to(device))

    @torch.no_grad()
    def compute_grads(self, model: LayerNet, x, y):
        cache = model.forward_cache(x)
        logits = cache.logits
        e = F.softmax(logits, dim=1) - F.one_hot(y, logits.shape[1]).to(logits.dtype)
        n_layers = len(model.layers)
        for l in range(1, n_layers + 1):  # camada l: pesos layers[l-1]
            if l == n_layers:
                delta = e
            else:
                shape = cache.acts[l].shape
                delta = (e @ self.B[l - 1]).reshape(shape) * model.derivative(l, cache)
            model.set_param_grads(l - 1, cache.acts[l - 1], delta)
        return StepStats(loss=F.cross_entropy(logits, y), logits=logits)
