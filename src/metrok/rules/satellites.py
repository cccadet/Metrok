"""Volta manual (sem grafo) com escuta em blocos, para a ResNet-18.

Três modos, que só mudam como o erro atravessa cada convolução para a camada de baixo:

- `exact`: Wᵀ completo. Deve dar o mesmo que o backprop (confere o motor manual).
- `blocks-exact` (versão C da ablação): só os blocos da diagonal de W, em G grupos.
- `satellites`: blocos de pesos de escuta B, aprendidos por sincronia. A cada `sync_every` passos
  os neurônios de baixo oscilam um pouco (ruído ξ de amplitude σ na entrada da convolução) e B
  guarda a correlação entre a resposta de cima e ξ, só dentro do bloco:
  B ← (1 − λ)·B + λ·⟨Δz ⊗ ξ⟩/σ². Em média ⟨Δz ⊗ ξ⟩/σ² = blocos de W, sem copiá-los.

Volta linear: a ablação da rede larga mostrou que a oscilação (seno e cosseno) não muda nada.
A 1ª convolução não manda erro para a entrada e a densa final tem volta exata (como a escuta por
solo, que lê W aos poucos).
"""

import torch
import torch.nn.functional as F

from metrok.rules.base import LearningRule, StepStats
from metrok.rules.blocks import diag_blocks, grouped_input, grouped_weight
from metrok.seeding import make_generator

STREAM_SAT = 5_000
MODES = ("exact", "blocks-exact", "satellites")


class BlockFeedback(LearningRule):
    def __init__(
        self,
        mode: str = "satellites",
        groups: int = 8,
        sync_every: int = 10,
        lam: float = 0.1,
        sigma: float = 0.05,
        impl: str = "split",
        sync_batch: int = 32,
    ):
        assert mode in MODES, mode
        self.mode, self.G, self.impl, self.sync_batch = mode, groups, impl, sync_batch
        self.sync_every, self.lam, self.sigma = sync_every, lam, sigma
        self.name = mode
        self.B: dict[str, torch.Tensor] = {}
        self._counts: dict = {}
        self.step = 0

    def setup(self, model, seed, device):
        self.step = 0
        self.g = make_generator(seed, STREAM_SAT, device)
        if self.mode != "satellites":
            return
        for name, conv in model.named_convs():
            w = conv.weight
            shape = (w.shape[0], w.shape[1] // self.G, *w.shape[2:])
            # começa aleatório, na escala de W; a sincronia leva aos blocos de W
            self.B[name] = (
                torch.randn(shape, generator=self.g, device=w.device, dtype=w.dtype)
                * w.std().item()
            )

    def conv_back(self, name, conv, dz, input_shape):
        if self.mode == "blocks-exact":
            w = diag_blocks(conv.weight, self.G)
        else:
            w = self.B[name]
        return grouped_input(input_shape, w, dz, conv, self.G, self.impl)

    def _heard(self, conv, in_shape, out_shape) -> torch.Tensor:
        """Por posição do kernel (k, k): em quantas posições de saída ela cai dentro da imagem."""
        key = (id(conv), tuple(in_shape[2:]))
        if key not in self._counts:
            w = conv.weight
            ones_in = w.new_ones(1, 1, *in_shape[2:])
            ones_out = w.new_ones(1, 1, *out_shape[2:])
            self._counts[key] = torch.nn.grad.conv2d_weight(
                ones_in, (1, 1, *w.shape[2:]), ones_out, conv.stride, conv.padding
            ).view(*w.shape[2:])
        return self._counts[key]

    @torch.no_grad()
    def sync(self, model, cache):
        """O neurônio de baixo oscila; o satélite aprende quem responde em fase, por bloco."""
        inputs = {}
        for i, d in enumerate(cache.blocks):
            inputs[f"blocks.{i}.conv1"] = d["x"]
            inputs[f"blocks.{i}.conv2"] = d["a1"]
            inputs[f"blocks.{i}.shortcut"] = d["x"]
        for name, conv in model.named_convs():
            a = inputs[name]
            # o ruído não depende da atividade: basta a forma, com `sync_batch` imagens
            shape = (min(self.sync_batch, a.shape[0]), *a.shape[1:])
            xi = torch.randn(shape, generator=self.g, device=a.device, dtype=a.dtype) * self.sigma
            dz = F.conv2d(xi, conv.weight, None, conv.stride, conv.padding)
            B = self.B[name]
            # soma em lote e posições: divide pelo nº de vezes que cada conexão foi ouvida
            # (lote × posições em que ela não cai na borda de zeros)
            n = dz.shape[0] * self._heard(conv, a.shape, dz.shape)
            corr = grouped_weight(xi, B.shape, dz, conv, self.G, self.impl) / (n * self.sigma**2)
            B.mul_(1 - self.lam).add_(corr, alpha=self.lam)

    def compute_grads(self, model, x, y):
        with torch.no_grad():
            cache = model.forward_cache(x)
            if self.mode == "satellites" and self.step % self.sync_every == 0:
                self.sync(model, cache)
            logits = cache.logits
            p = logits.softmax(1)
            d_logits = (p - F.one_hot(y, p.shape[1]).to(p.dtype)) / len(y)
            back = None if self.mode == "exact" else self.conv_back  # None = Wᵀ fundido
            model.backward_manual(cache, d_logits, back)
            loss = F.cross_entropy(logits, y)
        self.step += 1
        return StepStats(loss=loss, logits=logits)

    def alignment(self, model) -> dict[str, float]:
        """cos(B, blocos de W) por convolução."""
        out = {}
        for name, conv in model.named_convs():
            if name in self.B:
                ref = diag_blocks(conv.weight, self.G)
                cos = F.cosine_similarity(ref.flatten(), self.B[name].flatten(), 0)
                out[f"sat_cos/{name}"] = cos.item()
        return out

    def params(self):
        return {
            "rule": self.mode,
            "groups": self.G,
            "sync_every": self.sync_every,
            "lam": self.lam,
            "sigma": self.sigma,
            "impl": self.impl,
            "sync_batch": self.sync_batch,
        }
