"""Volta em blocos para camadas densas (GPT), com os mesmos três modos da ResNet.

Uma camada densa W (saída × entrada) com S fatias na saída (3 em c_attn: q, k, v) é dividida em G
grupos: o grupo g da saída de cada fatia liga só ao grupo g da entrada. Com G = nº de cabeças, os
blocos de c_attn e attn_proj são as próprias cabeças. A volta vira uma multiplicação em lote
(`bmm`) de G blocos, que custa 1/G da completa.

- `exact`: Wᵀ completo (confere o motor manual).
- `blocks-exact`: só os blocos de W.
- `satellites`: blocos de B, aprendidos por sincronia: ruído ξ na entrada, resposta Δz = W·ξ de
  cima, e B ← (1 − λ)·B + λ·⟨Δz ⊗ ξ⟩/σ² dentro de cada bloco.

`shuffle`: os blocos continuam fixos, mas cada camada sorteia uma vez quais neurônios formam cada
grupo (uma permutação da entrada e uma da saída, por fatia). Sem isso, o grupo g do fluxo residual
só recebe erro do grupo g de cima em todas as camadas; com o sorteio, o erro se mistura ao subir
pela rede, com o mesmo custo (mais duas cópias com índice).
"""

import torch
import torch.nn.functional as F

from metrok.rules.base import LearningRule, StepStats
from metrok.seeding import make_generator

STREAM_SAT = 5_000
STREAM_PERM = 5_500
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
        shuffle: bool = False,
    ):
        assert mode in MODES, mode
        self.mode, self.G, self.sync_every = mode, groups, sync_every
        self.lam, self.sigma, self.sync_tokens = lam, sigma, sync_tokens
        self.shuffle = shuffle
        self.name = mode + ("-shuffled" if shuffle else "")
        self.perm: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # (saída, entrada)
        self.B: dict[str, torch.Tensor] = {}
        self.S: dict[str, int] = {}
        self.step = 0

    def setup(self, model, seed, device):
        self.step = 0
        self.g = make_generator(seed, STREAM_SAT, device)
        g_perm = make_generator(seed, STREAM_PERM, device)  # não desloca o B inicial
        for name, lin, S in model.blocked_linears():
            self.S[name] = S
            w = lin.weight
            if self.shuffle:
                out, inp = w.shape
                chunk = out // S
                p_out = torch.cat(
                    [s * chunk + torch.randperm(chunk, generator=g_perm, device=w.device)
                     for s in range(S)]
                )  # fmt: skip
                p_in = torch.randperm(inp, generator=g_perm, device=w.device)
                self.perm[name] = (p_out, p_in)
            if self.mode == "satellites":
                shape = linear_blocks(w, S, self.G).shape
                self.B[name] = (
                    torch.randn(shape, generator=self.g, device=w.device, dtype=w.dtype)
                    * w.std().item()
                )

    def _w(self, name, lin) -> torch.Tensor:
        """W nas coordenadas dos grupos (linhas e colunas permutadas, se `shuffle`)."""
        if name not in self.perm:
            return lin.weight
        p_out, p_in = self.perm[name]
        return lin.weight[p_out][:, p_in]

    def linear_back(self, name, lin, dy):
        if self.mode == "blocks-exact":
            Bw = linear_blocks(self._w(name, lin), self.S[name], self.G)
        else:
            Bw = self.B[name]
        if name not in self.perm:
            return blocks_back(dy, Bw)
        p_out, p_in = self.perm[name]
        dxp = blocks_back(dy[..., p_out], Bw)
        return torch.empty_like(dxp).index_copy_(-1, p_in, dxp)

    @torch.no_grad()
    def sync(self, model):
        """Os neurônios de baixo oscilam; os satélites aprendem quem responde em fase."""
        for name, lin, S in model.blocked_linears():
            w = self._w(name, lin)  # ruído iid: permutar coordenadas não muda a conta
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
                ref = linear_blocks(self._w(name, lin), S, self.G)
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
            "shuffle": self.shuffle,
        }
