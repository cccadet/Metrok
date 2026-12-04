"""Regra de dissonância de fase.

Cada neurônio (escondido e de saída) ganha uma fase θ. Fase 0 = "ligado", π = "desligado".

1. Forward normal. As fases começam codificando as ativações:
   escondidos θ = π(1 − a)/2 (tanh) e saída θ = π(1 − p), com p = softmax.
2. Fase livre: saída presa na própria predição π(1 − p); T passos de Kuramoto nos
   escondidos, acoplados só às camadas adjacentes.
3. Fase empurrada: saída presa em θ_livre + β(θ_alvo − θ_livre), onde θ_alvo é 0 na
   classe certa e π nas erradas; mesmos T passos a partir do mesmo estado inicial.
4. Dissonância d = 1 − cos(θ_emp − θ_livre).
5. Só neurônios com d > τ atualizam.

Convenção de sinal: como a fase anda ao contrário da ativação, θ_emp − θ_livre na saída
vale βπ(p − y), que é o gradiente da entropia cruzada. Por isso o pseudo-gradiente é
+sin(Δθ)/(βπ) · a_j e o passo é ΔW = −η · ... ; isso é a fórmula do plano com o sinal
trocado. Dividir por βπ deixa a saída igual ao gradiente exato quando β → 0.

β (força do empurrão) não está no plano: com β = 1 a saída vai até π e sin(π) = 0, então
uma saída totalmente errada não geraria atualização nenhuma.

Variantes:
  V1  acoplamento de volta com os mesmos pesos W do forward
  V2  acoplamento de volta (camada de cima → de baixo) com matrizes fixas aleatórias B
  V3  V1 sem limiar (todo neurônio atualiza)
  V4  V1 com ruído σ·N(0, 1) na fase livre, a cada passo
"""

import math

import torch
import torch.nn.functional as F

from metrok.models.mlp import MLP
from metrok.rules.base import LearningRule, StepStats
from metrok.seeding import STREAM_FEEDBACK, STREAM_PHASE, make_generator

VARIANTS = ("V1", "V2", "V3", "V4")


def encode_hidden(a: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "tanh":
        return math.pi * (1 - a) / 2
    if activation == "relu":
        return math.pi * torch.exp(-a)
    raise ValueError(activation)


def coupling(theta_i: torch.Tensor, theta_j: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Σ_j w[i, j] sin(θ_j − θ_i) para cada i, sem materializar o tensor (B, i, j).

    theta_i: (B, n_i); theta_j: (B, n_j); w: (n_i, n_j).
    sin(θ_j − θ_i) = sin θ_j cos θ_i − cos θ_j sin θ_i.
    """
    return torch.cos(theta_i) * (torch.sin(theta_j) @ w.T) - torch.sin(theta_i) * (
        torch.cos(theta_j) @ w.T
    )


class PhaseDissonance(LearningRule):
    name = "phase"

    def __init__(
        self,
        variant: str = "V1",
        K: float = 0.5,
        T: int = 8,
        tau: float = 1e-4,
        beta: float = 0.5,
        sigma: float = 0.0,
        use_derivative: bool = False,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.K = K
        self.T = T
        self.tau = 0.0 if variant == "V3" else tau
        self.beta = beta
        self.sigma = sigma if variant == "V4" else 0.0
        self.use_derivative = use_derivative
        self.B: list[torch.Tensor] = []
        self.noise_gen: torch.Generator | None = None

    def params(self):
        return {
            "rule": self.name,
            "variant": self.variant,
            "K": self.K,
            "T": self.T,
            "tau": self.tau,
            "beta": self.beta,
            "sigma": self.sigma,
            "use_derivative": self.use_derivative,
        }

    def setup(self, model: MLP, seed, device):
        self.B = []
        if self.variant == "V2":
            g = make_generator(seed, STREAM_FEEDBACK)
            # B[l-1] substitui W^{l+1} (forma n_{l+1} x n_l) no acoplamento de volta.
            for n_l, n_up in zip(model.sizes[1:-1], model.sizes[2:]):
                bound = 1 / math.sqrt(n_l)
                self.B.append(((torch.rand(n_up, n_l, generator=g) * 2 - 1) * bound).to(device))
        self.noise_gen = make_generator(seed, STREAM_PHASE, device=device)

    def _up_matrix(self, model: MLP, l: int) -> torch.Tensor:
        """Matriz (n_{l+1}, n_l) que leva a fase da camada l+1 para a camada l."""
        if self.variant == "V2":
            return self.B[l - 1]
        return model.layers[l].weight

    def relax(
        self, model: MLP, hidden0: list[torch.Tensor], out: torch.Tensor, noise: float
    ) -> list[torch.Tensor]:
        """T passos síncronos de Kuramoto nos escondidos, com a saída presa em `out`."""
        thetas = [h.clone() for h in hidden0]
        n_hidden = len(thetas)
        for _ in range(self.T):
            new = []
            for idx in range(n_hidden):
                l = idx + 1  # camada escondida l (1-based)
                up = thetas[idx + 1] if idx + 1 < n_hidden else out
                # Σ_k W^{l+1}[k, i] sin(θ_k − θ_i): w[i, k] = W^{l+1}[k, i]
                drive = coupling(thetas[idx], up, self._up_matrix(model, l).T)
                if idx > 0:  # camada de baixo escondida (a entrada não tem fase)
                    drive = drive + coupling(
                        thetas[idx], thetas[idx - 1], model.layers[l - 1].weight
                    )
                theta = thetas[idx] + self.K * drive
                if noise > 0:
                    theta = theta + noise * torch.randn(
                        theta.shape, generator=self.noise_gen, device=theta.device
                    )
                new.append(theta)
            thetas = new
        return thetas

    @torch.no_grad()
    def compute_grads(self, model: MLP, x, y):
        cache = model.forward_cache(x)
        logits = cache.logits
        n = x.shape[0]
        p = F.softmax(logits, dim=1)
        target = F.one_hot(y, logits.shape[1]).to(p.dtype)

        hidden0 = [encode_hidden(a, model.activation) for a in cache.acts[1:]]
        out_free = math.pi * (1 - p)
        out_target = math.pi * (1 - target)
        out_nudge = out_free + self.beta * (out_target - out_free)

        free = self.relax(model, hidden0, out_free, noise=self.sigma)
        nudged = self.relax(model, hidden0, out_nudge, noise=0.0)

        deltas = [b - a for a, b in zip(free, nudged)] + [out_nudge - out_free]
        extras = {}
        scale = self.beta * math.pi
        n_layers = len(model.layers)
        for l in range(1, n_layers + 1):
            delta = deltas[l - 1]
            d = 1 - torch.cos(delta)
            mask = (d > self.tau).to(delta.dtype)
            s = torch.sin(delta) * mask / scale
            if self.use_derivative and l < n_layers:
                s = s * model.derivative(l, cache)
            layer = model.layers[l - 1]
            layer.weight.grad = s.T @ cache.acts[l - 1] / n
            layer.bias.grad = s.mean(0)
            extras[f"dissonance/{l}"] = d.mean()
            extras[f"updated_frac/{l}"] = mask.mean()
        return StepStats(loss=F.cross_entropy(logits, y), logits=logits, extras=extras)
