"""Volta em blocos para camadas densas (GPT), com os mesmos três modos da ResNet.

Uma camada densa W (saída × entrada) com S fatias na saída (3 em c_attn: q, k, v) é dividida em G
grupos: o grupo g da saída de cada fatia liga só ao grupo g da entrada. Com G = nº de cabeças, os
blocos de c_attn e attn_proj são as próprias cabeças. A volta vira uma multiplicação em lote
(`bmm`) de G blocos, que custa 1/G da completa.

- `exact`: Wᵀ completo (confere o motor manual).
- `blocks-exact`: só os blocos de W.
- `satellites`: blocos de B, aprendidos por sincronia: ruído ξ na entrada, resposta Δz = W·ξ de
  cima, e B ← (1 − λ)·B + λ·⟨Δz ⊗ ξ⟩/σ² dentro de cada bloco.
"""

import torch
import torch.nn.functional as F

from metrok.rules.base import LearningRule, StepStats
from metrok.seeding import make_generator

STREAM_SAT = 5_000
MODES = ("exact", "blocks-exact", "satellites")


def linear_blocks(w: torch.Tensor, S: int, G: int) -> torch.Tensor:
    """Blocos da diagonal de W (S·o·G, i·G) → (S, G, o, i)."""
    out, inp = w.shape
    o, i = out // (S * G), inp // G
    wv = w.view(S, G, o, G, i)
    idx = torch.arange(G, device=w.device)
    return wv[:, idx, :, idx, :].permute(1, 0, 2, 3)


def blocks_back(dy: torch.Tensor, Bw: torch.Tensor) -> torch.Tensor:
    """dx = Σ_s blocos(B_s)ᵀ·dy_s, grupo a grupo. dy (..., S·G·o), Bw (S, G, o, i).

    S = 1: G multiplicações em fatias de coluna de dy (sem copiar dy). S > 1: uma `bmm` em lote
    (mais rápida quando há muitas fatias pequenas, como q, k, v)."""
    S, G, o, i = Bw.shape
    lead = dy.shape[:-1]
    if S == 1:
        d2 = dy.reshape(-1, G * o)
        parts = [d2[:, g * o : (g + 1) * o] @ Bw[0, g] for g in range(G)]
        return torch.cat(parts, 1).view(*lead, G * i)
    d = dy.reshape(-1, S, G, o)
    n = d.shape[0]
    # (S·G, n, o) @ (S·G, o, i) -> (S·G, n, i), soma nas fatias
    dx = torch.bmm(d.permute(1, 2, 0, 3).reshape(S * G, n, o), Bw.reshape(S * G, o, i))
    return dx.view(S, G, n, i).sum(0).permute(1, 0, 2).reshape(*lead, G * i)


class LinearBlockFeedback(LearningRule):
    def __init__(
        self,
        mode: str = "satellites",
        groups: int = 6,
        sync_every: int = 10,
        lam: float = 0.1,
        sigma: float = 0.05,
        sync_tokens: int = 4096,
    ):
        assert mode in MODES, mode
        self.mode, self.G, self.sync_every = mode, groups, sync_every
        self.lam, self.sigma, self.sync_tokens = lam, sigma, sync_tokens
        self.name = mode
        self.B: dict[str, torch.Tensor] = {}
        self.S: dict[str, int] = {}
        self.step = 0

    def setup(self, model, seed, device):
        self.step = 0
        self.g = make_generator(seed, STREAM_SAT, device)
        for name, lin, S in model.blocked_linears():
            self.S[name] = S
            if self.mode == "satellites":
                w = lin.weight
                shape = linear_blocks(w, S, self.G).shape
                self.B[name] = (
                    torch.randn(shape, generator=self.g, device=w.device, dtype=w.dtype)
                    * w.std().item()
                )

    def linear_back(self, name, lin, dy):
        if self.mode == "blocks-exact":
            Bw = linear_blocks(lin.weight, self.S[name], self.G)
        else:
            Bw = self.B[name]
        return blocks_back(dy, Bw)

    @torch.no_grad()
    def sync(self, model):
        """Os neurônios de baixo oscilam; os satélites aprendem quem responde em fase."""
        for name, lin, S in model.blocked_linears():
            w = lin.weight
            xi = torch.randn(
                self.sync_tokens, w.shape[1], generator=self.g, device=w.device, dtype=w.dtype
            )
            xi.mul_(self.sigma)
            dz = xi @ w.T  # resposta de cima, sem viés
            Bw = self.B[name]
            _, G, o, i = Bw.shape
            corr = torch.einsum("nsgo,ngi->sgoi", dz.view(-1, S, G, o), xi.view(-1, G, i))
            corr /= self.sync_tokens * self.sigma**2
            Bw.mul_(1 - self.lam).add_(corr, alpha=self.lam)

    def compute_grads(self, model, x, y):
        with torch.no_grad():
            if self.mode == "satellites" and self.step % self.sync_every == 0:
                self.sync(model)
            cache = model.forward_cache(x)
            logits = cache["logits"]
            lf, yf = logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
            d = lf.softmax(-1)
            d[torch.arange(len(yf), device=d.device), yf] -= 1
            d /= len(yf)
            loss = F.cross_entropy(lf, yf)
            back = None if self.mode == "exact" else self.linear_back
            model.backward_manual(cache, d.view_as(logits), back)
        self.step += 1
        return StepStats(loss=loss, logits=logits)

    def alignment(self, model) -> dict[str, float]:
        out = {}
        for name, lin, S in model.blocked_linears():
            if name in self.B:
                ref = linear_blocks(lin.weight, S, self.G)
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
            "sync_tokens": self.sync_tokens,
        }
