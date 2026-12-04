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

`mobility` (fora do plano): o drive de cada neurônio é multiplicado por f'(z_i), então um
neurônio saturado quase não mexe a fase. É local (o neurônio conhece a própria ativação) e faz
o Δθ que desce carregar f' em cada camada, como a regra da cadeia.
`down_coupling` (padrão True = plano): acoplamento também com a camada de baixo.

`span` (fora do plano; padrão 1 = plano): todas as fases ficam em [0, span·π]. O acoplamento
transmite o erro multiplicado por cos(θ_k − θ_i); com span = 1 esse fator troca de sinal
conforme a ativação do neurônio (cos(π − θ_i) = −cos θ_i). Com span pequeno, cos(·) > 0
sempre e a dinâmica fica no regime quase linear. Dois modos de τ:
   fixed       τ absoluto (o do plano). Trava fácil: a dissonância escondida pode ficar
               ordens de grandeza abaixo da saída.
   percentile  τ = percentil `tau_pct` de d na camada, por lote. Atualiza a fração
               (100 − tau_pct)% mais dissonante de cada camada, seja qual for a escala.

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

Ablação por camada (`phase_layers`): só as `phase_layers` camadas escondidas de cima têm
fase e recebem o sinal de dissonância; abaixo delas o sinal da camada de fase mais baixa
desce por backprop (regra da cadeia). None = Total (todas as camadas, sem backprop).
  H1     phase_layers = 1 (só a última escondida)
  H2     phase_layers = ceil(n_escondidas / 2) (metade final)
  Total  phase_layers = None
"""

import math

import torch
import torch.nn.functional as F

from metrok.models.mlp import LayerNet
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


def coupling_op(theta_i: torch.Tensor, theta_j: torch.Tensor, op) -> torch.Tensor:
    """Mesma soma que `coupling`, com a matriz dada por uma operação linear `op` (densa,
    convolução ou convolução transposta) que leva a forma de θ_j para a de θ_i."""
    return torch.cos(theta_i) * op(torch.sin(theta_j)) - torch.sin(theta_i) * op(torch.cos(theta_j))


class PhaseDissonance(LearningRule):
    name = "phase"

    def __init__(
        self,
        variant: str = "V1",
        K: float = 0.05,
        T: int = 2,
        tau: float = 1e-4,
        beta: float = 0.1,
        sigma: float = 0.0,
        use_derivative: bool = False,
        tau_mode: str = "fixed",
        tau_pct: float = 50.0,
        phase_layers: int | None = None,
        phase_dtype: torch.dtype = torch.float32,
        span: float = 1.0,
        mobility: bool = False,
        down_coupling: bool = True,
    ):
        if tau_mode not in ("fixed", "percentile"):
            raise ValueError("tau_mode must be 'fixed' or 'percentile'")
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.K = K
        self.T = T
        self.tau = 0.0 if variant == "V3" else tau
        self.tau_mode = "fixed" if variant == "V3" else tau_mode
        self.tau_pct = tau_pct
        self.beta = beta
        self.sigma = sigma if variant == "V4" else 0.0
        self.use_derivative = use_derivative
        if phase_layers is not None and phase_layers < 1:
            raise ValueError("phase_layers must be >= 1 or None")
        self.phase_layers = phase_layers
        self.phase_dtype = phase_dtype
        self.span = span
        self.mobility = mobility
        self.down_coupling = down_coupling
        self.B: list[torch.Tensor] = []
        self.noise_gen: torch.Generator | None = None

    def params(self):
        return {
            "rule": self.name,
            "variant": self.variant,
            "K": self.K,
            "T": self.T,
            "tau": self.tau,
            "tau_mode": self.tau_mode,
            "tau_pct": self.tau_pct,
            "beta": self.beta,
            "sigma": self.sigma,
            "use_derivative": self.use_derivative,
            "phase_layers": "total" if self.phase_layers is None else self.phase_layers,
            "phase_dtype": str(self.phase_dtype).removeprefix("torch."),
            "span": self.span,
            "mobility": self.mobility,
            "down_coupling": self.down_coupling,
        }

    def lowest_phase_layer(self, model: LayerNet) -> int:
        """Índice (1-based) da camada escondida de fase mais baixa."""
        n_hidden = len(model.layers) - 1
        if self.phase_layers is None:
            return 1
        return max(1, n_hidden - self.phase_layers + 1)

    def _threshold(self, d: torch.Tensor) -> torch.Tensor | float:
        if self.tau_mode == "percentile":
            return torch.quantile(d.flatten(), self.tau_pct / 100)
        return self.tau

    def setup(self, model: LayerNet, seed, device):
        self.B = []
        if self.variant == "V2":
            g = make_generator(seed, STREAM_FEEDBACK)
            # B[l-1] substitui W^{l+1} (mesma forma) no acoplamento de volta.
            for layer in model.layers[1:]:
                w = layer.weight
                bound = 1 / math.sqrt(w[0].numel())
                self.B.append(((torch.rand(w.shape, generator=g) * 2 - 1) * bound).to(device))
        self.noise_gen = make_generator(seed, STREAM_PHASE, device=device)

    def _up_weight(self, l: int) -> torch.Tensor | None:
        """Peso que leva a fase da camada l+1 para a camada l (None = o do forward)."""
        return self.B[l - 1] if self.variant == "V2" else None

    def relax(
        self,
        model: LayerNet,
        hidden0: list[torch.Tensor],
        out: torch.Tensor,
        noise: float,
        first: int = 1,
        mobility: list[torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        """T passos síncronos de Kuramoto nos escondidos `first`..L-1, com a saída presa em
        `out`. hidden0[idx] é a camada escondida first + idx."""
        thetas = [h.clone() for h in hidden0]
        n_hidden = len(thetas)
        # sin e cos empilhados no eixo do lote: (2B, ...). Uma convolução (ou transposta) leva
        # os dois de uma vez, e cada camada calcula sin/cos uma vez por passo, não por vizinho.
        # Como acoplamentos de cima e de baixo são lineares, somam antes de separar:
        #   drive_i = cos θ_i · (Wᵀ sin θ_up + W sin θ_down) − sin θ_i · (Wᵀ cos θ_up + W cos θ_down)
        sc_out = torch.cat([torch.sin(out), torch.cos(out)])
        for _ in range(self.T):
            sc = [torch.cat([torch.sin(th), torch.cos(th)]) for th in thetas]
            new = []
            for idx in range(n_hidden):
                l = first + idx  # camada escondida l (1-based)
                up = sc[idx + 1] if idx + 1 < n_hidden else sc_out
                shape2 = torch.Size((2 * thetas[idx].shape[0], *thetas[idx].shape[1:]))
                t = model.transpose(l, up, shape2, self._up_weight(l))
                if idx > 0 and self.down_coupling:
                    # camada de baixo com fase (entrada e camadas de backprop não têm)
                    t = t + model.forward_nobias(l - 1, sc[idx - 1])
                t_sin, t_cos = t.chunk(2)
                s_i, c_i = sc[idx].chunk(2)
                drive = c_i * t_sin - s_i * t_cos
                if mobility is not None:
                    drive = drive * mobility[idx]
                theta = thetas[idx] + self.K * drive
                if noise > 0:
                    theta = theta + noise * torch.randn(
                        theta.shape, generator=self.noise_gen, device=theta.device
                    )
                new.append(theta)
            thetas = new
        return thetas

    def compute_grads(self, model: LayerNet, x, y):
        with torch.no_grad():
            cache = model.forward_cache(x)
            signals, extras = self._phase_signals(model, cache, y)
            n_layers = len(model.layers)
            k = self.lowest_phase_layer(model)
            # Camadas acima da de fase mais baixa: pseudo-gradiente direto.
            for l in range(k + 1, n_layers + 1):
                model.set_param_grads(l - 1, cache.acts[l - 1], signals[l])
            if k == 1:
                model.set_param_grads(0, cache.acts[0], signals[1])
        if k > 1:
            # Ablação: o sinal de fase da camada k desce por backprop até a entrada. O
            # autograd também escreve o grad da camada k, igual a s_kᵀ a_{k-1} / n.
            for layer in model.layers[:k]:
                for prm in layer.parameters():
                    prm.grad = None
            h = x
            for i in range(k - 1):
                h = model.act_fn(model.apply_layer(i, h))
            z_k = model.apply_layer(k - 1, h)
            z_k.backward(signals[k] / x.shape[0])
        logits = cache.logits
        return StepStats(loss=F.cross_entropy(logits, y).detach(), logits=logits, extras=extras)

    def _phase_signals(self, model: LayerNet, cache, y):
        """Sinal s_l = máscara · sin(Δθ_l) / (βπ) por camada com fase (k..L)."""
        logits = cache.logits
        dt = self.phase_dtype
        p = F.softmax(logits.to(dt), dim=1)
        target = F.one_hot(y, logits.shape[1]).to(dt)
        k = self.lowest_phase_layer(model)
        n_layers = len(model.layers)

        span = self.span * math.pi
        hidden0 = [self.span * encode_hidden(a.to(dt), model.activation) for a in cache.acts[k:]]
        out_free = span * (1 - p)
        out_target = span * (1 - target)
        out_nudge = out_free + self.beta * (out_target - out_free)

        mob = None
        if self.mobility:
            # Neurônio saturado mexe menos a fase: drive × f'(z). Assim o Δθ que desce pelas
            # camadas carrega f' em cada uma, como a regra da cadeia.
            mob = [model.derivative(l, cache).to(dt) for l in range(k, n_layers)]
        free = self.relax(model, hidden0, out_free, noise=self.sigma, first=k, mobility=mob)
        nudged = self.relax(model, hidden0, out_nudge, noise=0.0, first=k, mobility=mob)
        deltas = [b - a for a, b in zip(free, nudged)] + [out_nudge - out_free]

        signals, extras = {}, {}
        scale = self.beta * span
        for idx, delta in enumerate(deltas):
            l = k + idx
            # 1 − cos(Δ) = 2 sin²(Δ/2); a forma direta vira 0 em fp32 para |Δ| < ~3e-4.
            d = 2 * torch.sin(delta / 2) ** 2
            if self.variant == "V3":
                mask = torch.ones_like(d)
            else:
                mask = (d > self._threshold(d)).to(delta.dtype)
            s = torch.sin(delta) * mask / scale
            if self.use_derivative and l < n_layers:
                s = s * model.derivative(l, cache).to(dt)
            signals[l] = s.to(logits.dtype)
            extras[f"dissonance/{l}"] = d.mean().float()
            extras[f"updated_frac/{l}"] = mask.mean().float()
        return signals, extras
