"""Sonda: aprendizado só por ruído dirigido pela dissonância de fase.

Por lote:
  1. Forward normal. Fases: escondidas θ = span·π(1 − a)/2, saída θ = span·π(1 − p).
  2. A saída é empurrada para o alvo (fração β). A dissonância desce UMA vez pelos vizinhos,
     de cima para baixo, com os pesos reais: Δθ_l = K·Σ_j w_jl [sin(θ'_j − θ_l) − sin(θ_j − θ_l)]
     e θ'_l = θ_l + Δθ_l. Sem relaxação, sem f'(z): um único passo de Kuramoto por camada.
  3. Em cada camada, os k neurônios mais dissonantes (|Δθ| médio; numa convolução o neurônio é
     o canal, ou seja, o filtro) recebem ruído nos pesos de entrada.
  4. Teste: forward no mesmo lote. Se a perda caiu, fica; senão tenta o sinal trocado; se
     também piorar, desfaz.

O tamanho e o sinal do ajuste são aleatórios: a dissonância só diz ONDE mexer.
Controles: `random` (neurônio ao acaso) e `backprop` (referência de acurácia e de tempo).

`sparse k`: caminho de culpa largo; a dissonância desce só pelos k mais dissonantes de cada
camada e só eles recebem o ajuste (custo proporcional a k). Ver sparse_path.

`spread` e `source`: sem ruído e sem teste. Correção única na rede toda, dirigida pela
dissonância (Δθ × atividade de entrada) e pesada por neurônio (ver neuron_weights).

    uv run python -m metrok.experiments.noise_probe --task cifar10 --select backprop dissonance random
    uv run python -m metrok.experiments.noise_probe --select spread --power 2 --span 0.1 --lr 1e-2
"""

import argparse
import math
import time

import torch
import torch.nn.functional as F
from torch.nn import grad as nn_grad

from metrok.data.cifar import make_cifar10
from metrok.data.mnist import make_mnist
from metrok.data.toy import batches
from metrok.metrics import accuracy
from metrok.models.conv import SmallCNN
from metrok.models.mlp import MLP
from metrok.seeding import STREAM_DATA, load_shared_init, make_generator, seed_everything

torch._dynamo.config.recompile_limit = 64  # uma compilação por forma de camada e por k

STREAM_NOISE = 4_000
DIRECTED = ("spread", "source", "sparse")


def build(task: str, channels: tuple[int, ...] = (32, 64, 128)):
    if task == "cifar10":
        arch = f"cifar10_cnn{'-'.join(map(str, channels))}_tanh"
        return SmallCNN(channels), arch, make_cifar10()
    return MLP([784, 256, 256, 10]), "mnist_mlp784-256-256-10_tanh", make_mnist()


def neuron_reduce(t: torch.Tensor) -> torch.Tensor:
    """|t| médio por neurônio: média no lote e, numa convolução, no espaço."""
    t = t.abs()
    return t.mean((0, 2, 3)) if t.dim() == 4 else t.mean(0)


@torch.compile(dynamic=False)
def _phase_diff(th: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """[sin(θ+δ) − sin θ ; cos(θ+δ) − cos θ] empilhados no lote, numa só passada de memória."""
    mid, s2 = th + d / 2, 2 * (d / 2).sin()
    return torch.cat([mid.cos() * s2, -mid.sin() * s2])


@torch.compile(dynamic=False)
def _phase_drive(a: torch.Tensor, t: torch.Tensor, span: float, K: float):
    """Fase da camada e o passo de Kuramoto vindo de cima (t = Wᵀ·diff)."""
    th = span * math.pi * (1 - a) / 2
    t_sin, t_cos = t.chunk(2)
    return th, K * (th.cos() * t_sin - th.sin() * t_cos)


@torch.no_grad()
def dissonance_deltas(
    model,
    cache,
    y,
    span: float,
    beta: float,
    K: float,
    half: bool = False,
    mobility: bool = False,
) -> list[torch.Tensor]:
    """Uma passada de cima para baixo pelos vizinhos (um passo de Kuramoto por camada, pesos
    reais). Devolve o Δθ com sinal de cada camada, por amostra (mesma ordem de model.layers).

    sin(θ+δ) − sin θ = 2 cos(θ + δ/2) sin(δ/2) e cos(θ+δ) − cos θ = −2 sin(θ + δ/2) sin(δ/2):
    exato, sem a subtração que perde δ pequeno. `half`: a transposta (o grosso do custo) roda
    em fp16, com a diferença reescalada pelo máximo para não estourar nem zerar."""
    n_layers = len(model.layers)
    p = cache.logits.softmax(1)
    th_out = span * math.pi * (1 - p)
    target = span * math.pi * (1 - F.one_hot(y, p.shape[1]).to(p.dtype))
    deltas = [None] * n_layers
    deltas[-1] = beta * (target - th_out)
    th_up, d_up = th_out, deltas[-1]
    for h in range(n_layers - 1, 0, -1):  # camada escondida h (acts[h]), de cima para baixo
        a = cache.acts[h]
        diff = _phase_diff(th_up, d_up)
        shape2 = torch.Size((2 * a.shape[0], *a.shape[1:]))
        if half:
            c = diff.abs().max().clamp_min(1e-30)
            w = model.layers[h].weight.half()
            t = model.transpose(h, (diff / c).half(), shape2, weight=w).float() * c
        else:
            t = model.transpose(h, diff, shape2)
        th, d_th = _phase_drive(a, t, span, K)
        if mobility:  # o neurônio só se move na medida da própria derivada f'(z) (local)
            d_th = d_th * model.derivative(h, cache)
        deltas[h - 1] = d_th
        th_up, d_up = th, d_th
    return deltas


@torch.no_grad()
def dissonance(model, cache, y, span: float, beta: float, K: float) -> list[torch.Tensor]:
    """Dissonância (|Δθ| médio) de cada neurônio, por camada."""
    return [neuron_reduce(d) for d in dissonance_deltas(model, cache, y, span, beta, K)]


def per_neuron(w: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Peso por neurônio (C,) na forma de um tensor de saída (B, C[, H, W])."""
    return w.view(1, -1, *[1] * (like.dim() - 2))


@torch.no_grad()
def neuron_weights(model, deltas, mode: str, k: int, power: float) -> list[torch.Tensor]:
    """Quanto cada neurônio recebe da correção (0 a 1).

    spread: (d / d_max)^power. power = 0 dá peso igual a todos; quanto maior, mais a correção
        se concentra nos mais dissonantes.
    source: os k mais dissonantes de cada camada são a origem. Recebem peso 1, e os vizinhos
        recebem na proporção da dissonância que as origens causam neles: para cima pelos pesos
        de saída da origem, para baixo pelos pesos de entrada dela."""
    scores = [neuron_reduce(d) for d in deltas]
    if mode == "spread":
        return [(s / s.max().clamp_min(1e-30)) ** power for s in scores]
    n = len(deltas)
    src = [s.topk(min(k, s.numel())).indices for s in scores]
    w = []
    for li in range(n):
        got = torch.zeros_like(scores[li])
        layer = model.layers[li]
        if li > 0:  # a origem da camada de baixo alimenta esta pelos pesos de entrada desta
            d_src = deltas[li - 1][:, src[li - 1]]
            wt = layer.weight
            if isinstance(layer, torch.nn.Linear) and d_src.dim() > 2:
                wt = wt.view(wt.shape[0], deltas[li - 1].shape[1], -1)[:, src[li - 1]]
                wt = wt.reshape(wt.shape[0], -1)
            else:
                wt = wt[:, src[li - 1]]
            got += neuron_reduce(model.forward_nobias(li, d_src, weight=wt))
        if li < n - 1:  # a origem da camada de cima recebe desta: a culpa desce pelos pesos dela
            w_up = model.layers[li + 1].weight[src[li + 1]]
            d_up = deltas[li + 1][:, src[li + 1]]
            got += neuron_reduce(model.transpose(li + 1, d_up, deltas[li].shape, weight=w_up))
        wl = got / got.max().clamp_min(1e-30)
        wl[src[li]] = 1.0
        w.append(wl)
    return w


@torch.no_grad()
def directed_step(model, x, y, mode, k, args):
    """Correção única na rede toda, dirigida pela dissonância e pesada por neuron_weights.

    Cada neurônio muda os pesos de entrada no sentido da sua dissonância (fase invertida:
    Δθ > 0 = desligar, então Δz desejado = −Δθ) × a atividade que chega. O passo de cada camada
    tem norma η·‖W‖: só a direção vem da regra."""
    cache = model.forward_cache(x)
    deltas = dissonance_deltas(model, cache, y, args.span, args.beta, args.K, args.half)
    ws = neuron_weights(model, deltas, mode, k, args.power)
    for li, (layer, d, w) in enumerate(zip(model.layers, deltas, ws)):
        model.set_param_grads(li, cache.acts[li], d * per_neuron(w, d))
        g_w, g_b = layer.weight.grad, layer.bias.grad
        norm = torch.sqrt(g_w.square().sum() + g_b.square().sum()).clamp_min(1e-30)
        c = args.lr_now * layer.weight.norm() / norm
        layer.weight -= c * g_w
        layer.bias -= c * g_b
        layer.weight.grad = layer.bias.grad = None
    return True


@torch.no_grad()
def sparse_path(
    model, cache, y, k: int, span: float, beta: float, K: float, mobility: bool = False
):
    """Caminho de culpa largo: em cada camada, só os k mais dissonantes passam a dissonância
    para baixo, e só pelos pesos deles (fatia das linhas/filtros). A transposta custa k·C em vez
    de C·C, então o custo cresce com k e não com a largura da rede.

    Devolve, por camada (ordem de model.layers), os índices escolhidos e o Δθ deles (B, k, ...)."""
    layers = model.layers
    n = len(layers)
    p = cache.logits.softmax(1)
    th_out = span * math.pi * (1 - p)
    target = span * math.pi * (1 - F.one_hot(y, p.shape[1]).to(p.dtype))
    d = beta * (target - th_out)
    chosen, deltas = [None] * n, [None] * n
    idx = neuron_reduce(d).topk(min(k, d.shape[1])).indices
    chosen[-1], deltas[-1] = idx, d[:, idx]
    th_up, d_up = th_out[:, idx], d[:, idx]
    for h in range(n - 1, 0, -1):
        a = cache.acts[h]
        diff = _phase_diff(th_up, d_up)
        shape2 = torch.Size((2 * a.shape[0], *a.shape[1:]))
        t = model.transpose(h, diff, shape2, weight=layers[h].weight[idx])
        th, d_th = _phase_drive(a, t, span, K)
        if mobility:  # o neurônio só se move na medida da própria derivada f'(z) (local)
            d_th = d_th * model.derivative(h, cache)
        idx = neuron_reduce(d_th).topk(min(k, d_th.shape[1])).indices
        chosen[h - 1], deltas[h - 1] = idx, d_th[:, idx]
        th_up, d_up = th[:, idx], d_th[:, idx]
    return chosen, deltas


def row_grads(model, li: int, a_in: torch.Tensor, s: torch.Tensor):
    """Pseudo-gradiente só das linhas/filtros escolhidos (s tem forma (B, k, ...)): custo k·C."""
    layer = model.layers[li]
    n = s.shape[0]
    if isinstance(layer, torch.nn.Linear):
        return s.T @ model._input_for(layer, a_in) / n, s.mean(0)
    shape = (s.shape[1], *layer.weight.shape[1:])
    gw = nn_grad.conv2d_weight(
        a_in, shape, s, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    return gw / n, s.sum((0, 2, 3)) / n


@torch.no_grad()
def sparse_updates(model, x, y, k, args):
    cache = model.forward_cache(x)
    chosen, deltas = sparse_path(
        model, cache, y, k, args.span, args.beta, args.K, getattr(args, "mobility", False)
    )
    return [
        (idx, *row_grads(model, li, cache.acts[li], d))
        for li, (idx, d) in enumerate(zip(chosen, deltas))
    ]


class RowAdam:
    """Adam que só mexe nas linhas (neurônios) escolhidas: momentos e contador de passos por
    neurônio, de modo que um neurônio parado não anda pelo momento acumulado."""

    def __init__(self, model, b1=0.9, b2=0.999, eps=1e-12):
        self.b1, self.b2, self.eps = b1, b2, eps
        self.st = [
            {
                "mw": torch.zeros_like(layer.weight),
                "vw": torch.zeros_like(layer.weight),
                "mb": torch.zeros_like(layer.bias),
                "vb": torch.zeros_like(layer.bias),
                "t": torch.zeros_like(layer.bias),
            }
            for layer in model.layers
        ]

    @torch.no_grad()
    def step(self, li, layer, idx, g_w, g_b, lr):
        st, b1, b2 = self.st[li], self.b1, self.b2
        t = st["t"][idx] + 1
        st["t"][idx] = t
        c1, c2 = 1 - b1**t, 1 - b2**t
        for name, p, g in (("w", layer.weight, g_w), ("b", layer.bias, g_b)):
            m = b1 * st["m" + name][idx] + (1 - b1) * g
            v = b2 * st["v" + name][idx] + (1 - b2) * g * g
            st["m" + name][idx], st["v" + name][idx] = m, v
            shape = (-1, *[1] * (g.dim() - 1))
            upd = (m / c1.view(shape)) / ((v / c2.view(shape)).sqrt() + self.eps)
            p[idx] -= lr * upd


@torch.no_grad()
def sparse_step(model, x, y, k, args):
    """Ajuste só nos escolhidos, no sentido Δθ × atividade de entrada. O passo das linhas
    escolhidas tem norma η·‖W[escolhidos]‖."""
    ups = sparse_updates(model, x, y, k, args)
    if args.opt == "adam":
        for li, (layer, (idx, g_w, g_b)) in enumerate(zip(model.layers, ups)):
            args.adam.step(li, layer, idx, g_w, g_b, args.lr_now)
        return True
    for layer, (idx, g_w, g_b) in zip(model.layers, ups):
        norm = torch.sqrt(g_w.square().sum() + g_b.square().sum()).clamp_min(1e-30)
        c = args.lr_now * layer.weight[idx].norm() / norm
        layer.weight[idx] -= c * g_w
        layer.bias[idx] -= c * g_b
    return True


def sparse_align(model, x, y, k, args) -> list[float]:
    """cos entre o ajuste e −∇ do backprop, só nas linhas escolhidas (qualidade do sentido)."""
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(x), y).backward()
    grads = [layer.weight.grad.clone() for layer in model.layers]
    model.zero_grad(set_to_none=True)
    ups = sparse_updates(model, x, y, k, args)
    return [
        F.cosine_similarity(g_w.flatten(), gr[idx].flatten(), 0).item()
        for (idx, g_w, _), gr in zip(ups, grads)
    ]


def align(model, x, y, mode, k, args) -> list[float]:
    """cos entre o ΔW da regra e −∇ do backprop, por camada (só relatado)."""
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(x), y).backward()
    grads = [layer.weight.grad.clone() for layer in model.layers]
    with torch.no_grad():
        cache = model.forward_cache(x)
        deltas = dissonance_deltas(model, cache, y, args.span, args.beta, args.K, args.half)
        ws = neuron_weights(model, deltas, mode, k, args.power)
        out = []
        for li, (layer, d, w) in enumerate(zip(model.layers, deltas, ws)):
            model.set_param_grads(li, cache.acts[li], d * per_neuron(w, d))
            out.append(F.cosine_similarity(layer.weight.grad.flatten(), grads[li].flatten(), 0))
    model.zero_grad(set_to_none=True)
    return [v.item() for v in out]


def neuron_mean(t: torch.Tensor) -> torch.Tensor:
    """Média com sinal por neurônio (lote e espaço)."""
    return t.mean((0, 2, 3)) if t.dim() == 4 else t.mean(0)


@torch.no_grad()
def blame_path(
    model, cache, y, k: int, span: float, beta: float, K: float, prop_k: int | None = None
):
    """Caminho de culpa: a saída escolhe os k neurônios mais dissonantes; a dissonância deles
    desce SÓ pelas conexões deles (um passo de Kuramoto com os pesos dessas linhas/filtros) e a
    camada de baixo escolhe os k que mais receberam; e assim até a 1ª camada.

    Devolve, por camada, os índices escolhidos e o sinal desejado para a pré-ativação de cada
    um (+1 = ligar mais). A fase é invertida (0 = ligado), então sinal = −sign(Δθ médio).

    `prop_k`: por quantos neurônios a dissonância desce (padrão k; um número grande = por todos,
    e só o ajuste fica restrito aos k mais dissonantes)."""
    prop_k = k if prop_k is None else prop_k
    layers = model.layers
    n_layers = len(layers)
    p = cache.logits.softmax(1)
    th_out = span * math.pi * (1 - p)
    target = span * math.pi * (1 - F.one_hot(y, p.shape[1]).to(p.dtype))
    d_out = beta * (target - th_out)
    chosen, signs = [None] * n_layers, [None] * n_layers
    order = neuron_reduce(d_out).argsort(descending=True)
    chosen[-1] = order[:k]
    signs[-1] = -neuron_mean(d_out[:, chosen[-1]]).sign()
    idx = order[:prop_k]
    th_up, th_up_n = th_out[:, idx], (th_out + d_out)[:, idx]
    for h in range(n_layers - 1, 0, -1):
        a = cache.acts[h]
        th = span * math.pi * (1 - a) / 2
        diff = torch.cat([th_up_n.sin() - th_up.sin(), th_up_n.cos() - th_up.cos()])
        shape2 = torch.Size((2 * a.shape[0], *a.shape[1:]))
        w_sub = layers[h].weight[idx]  # só as linhas/filtros dos neurônios escolhidos acima
        t_sin, t_cos = model.transpose(h, diff, shape2, weight=w_sub).chunk(2)
        d_th = K * (th.cos() * t_sin - th.sin() * t_cos)
        order = neuron_reduce(d_th).argsort(descending=True)
        chosen[h - 1] = order[:k]
        signs[h - 1] = -neuron_mean(d_th[:, chosen[h - 1]]).sign()
        idx = order[:prop_k]
        th_up, th_up_n = th[:, idx], (th + d_th)[:, idx]
    return chosen, signs


@torch.no_grad()
def noise_step(model, x, y, xv, yv, select, k, sigma, scale, g, args):
    """Um ajuste. `xv, yv`: lote do teste (outro lote do treino com --test other)."""
    cache = model.forward_cache(x)
    layers = list(model.layers)
    signs = None
    if select == "path":
        chosen, signs = blame_path(model, cache, y, k, args.span, args.beta, args.K, args.prop_k)
    elif select == "dissonance":
        scores = dissonance(model, cache, y, args.span, args.beta, args.K)
        chosen = [s.topk(min(k, s.numel())).indices for s in scores]
    else:
        chosen = [
            torch.randperm(layer.weight.shape[0], generator=g, device=x.device)[:k]
            for layer in layers
        ]
    if args.test == "other":
        loss0 = F.cross_entropy(model(xv), yv)
    else:
        xv, yv, loss0 = x, y, F.cross_entropy(cache.logits, y)
    deltas = []
    for li, (layer, idx) in enumerate(zip(layers, chosen)):
        shape = (idx.numel(), *layer.weight.shape[1:])
        dw = sigma * scale[li] * torch.randn(shape, generator=g, device=x.device)
        db = sigma * scale[li] * torch.randn(idx.numel(), generator=g, device=x.device)
        if signs is not None:
            # Intensidade e direção nos pesos: ruído. Sinal: o da dissonância. Se o ruído
            # empurra a pré-ativação média do neurônio para o lado errado, troca o sinal dele.
            dz = neuron_mean(model.forward_nobias(li, cache.acts[li], weight=dw)) + db
            flip = torch.where(dz.sign() == signs[li], 1.0, -1.0)
            dw = dw * flip.view(-1, *[1] * (dw.dim() - 1))
            db = db * flip
        layer.weight[idx] += dw
        layer.bias[idx] += db
        deltas.append((dw, db))

    def shift(c):
        for layer, idx, (dw, db) in zip(layers, chosen, deltas):
            layer.weight[idx] += c * dw
            layer.bias[idx] += c * db

    if F.cross_entropy(model(xv), yv) < loss0:
        return True
    if signs is None:  # sem sinal conhecido, tenta o lado oposto
        shift(-2)
        if F.cross_entropy(model(xv), yv) < loss0:
            return True
        shift(1)
    else:
        shift(-1)
    return False


def run(args, select, k, sigma, device):
    seed_everything(args.seed)
    model, arch, data = build(args.task, tuple(args.channels))
    load_shared_init(model, arch, args.seed)
    model.to(device)
    train, test = data.train.to(device), data.test.to(device)
    g = make_generator(args.seed, STREAM_NOISE, device)
    g_data = make_generator(args.seed, STREAM_DATA)
    g_val = make_generator(args.seed, STREAM_NOISE + 1, device)
    scale = [layer.weight.abs().mean().item() for layer in model.layers]
    opt = torch.optim.Adam(model.parameters(), 1e-3) if select == "backprop" else None
    if select == "backprop":
        tag = select
    elif select == "spread":
        tag = f"spread p={args.power} η={args.lr}"
    elif select == "source":
        tag = f"source k={k} η={args.lr}"
    elif select == "sparse":
        tag = f"sparse k={k} η={args.lr}"
    else:
        tag = f"{select} k={k} σ={sigma}"
    if select == "path" and args.prop_k:
        tag += f" prop={args.prop_k}"
    if args.decay == "cos" and select in DIRECTED:
        tag += " cos"
    if select == "sparse" and args.opt == "adam":
        tag += " adam"
        args.adam = RowAdam(model)
    total = args.epochs * math.ceil(len(train) / args.batch_size)
    step_i = 0
    out = []
    for ep in range(args.epochs):
        torch.cuda.synchronize(device)
        t0, steps, acc_n = time.perf_counter(), 0, 0
        for x, y in batches(train, args.batch_size, g_data):
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model(x), y).backward()
                opt.step()
            elif select in DIRECTED:
                frac = step_i / total
                mult = 0.5 * (1 + math.cos(math.pi * frac)) if args.decay == "cos" else 1.0
                args.lr_now = args.lr * mult
                if select == "sparse":
                    sparse_step(model, x, y, k, args)
                else:
                    directed_step(model, x, y, select, k, args)
            else:
                vi = torch.randint(len(train), (args.batch_size,), generator=g_val, device=device)
                xv, yv = train.prep(train.x[vi]), train.y[vi]
                acc_n += noise_step(model, x, y, xv, yv, select, k, sigma, scale, g, args)
            steps += 1
            step_i += 1
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        acc = accuracy(model, test)
        out.append((acc, dt))
        if select in DIRECTED:
            if select == "sparse":
                cos = sparse_align(model, x, y, k, args)
            else:
                cos = align(model, x, y, select, k, args)
            extra = "  cos " + " ".join(f"{c:.2f}" for c in cos)
        else:
            extra = "" if opt is not None else f"  aceitos {100 * acc_n / steps:.0f}%"
        print(f"  [{tag}] época {ep + 1}: teste {100 * acc:.2f}%  {dt:.2f} s/época{extra}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", default="cifar10", choices=["cifar10", "mnist"])
    p.add_argument("--select", nargs="+", default=["backprop", "path", "random"])
    p.add_argument("--k", type=int, nargs="+", default=[1])
    p.add_argument("--sigma", type=float, nargs="+", default=[0.5])
    p.add_argument("--span", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--K", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--decay", default="none", choices=["none", "cos"], help="passo η ao longo do treino"
    )
    p.add_argument("--opt", default="norm", choices=["norm", "adam"], help="sparse: passo")
    p.add_argument("--mobility", action="store_true", help="sparse: Δθ × f'(z) do neurônio")
    p.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument("--half", action="store_true", help="spread/source: transposta em fp16")
    p.add_argument("--power", type=float, default=2.0, help="spread: expoente de d/d_max")
    p.add_argument("--lr", type=float, default=1e-3, help="spread/source: passo = η·‖W‖")
    p.add_argument("--prop-k", type=int, default=None, help="path: por quantos neurônios desce")
    p.add_argument(
        "--test", default="other", choices=["other", "same"], help="lote em que o ajuste é testado"
    )
    a = p.parse_args()
    dev = torch.device(a.device)
    summary = []
    for sel in a.select:
        if sel == "backprop":
            combos = [(None, None)]
        elif sel in DIRECTED:
            combos = [(k, None) for k in a.k]
        else:
            combos = [(k, s) for k in a.k for s in a.sigma]
        for k, s in combos:
            res = run(a, sel, k, s, dev)
            summary.append((sel, k, s, res[-1][0], sum(t for _, t in res) / len(res)))
    bp = next((t for sel, *_, t in summary if sel == "backprop"), None)
    print("\nregra        k    σ     teste final   s/época   × backprop")
    for sel, k, s, acc, t in summary:
        ratio = f"{t / bp:.2f}" if bp else "-"
        print(f"{sel:<11} {k or '-':>3} {s or '-':>5}  {100 * acc:10.2f}%  {t:8.2f}   {ratio}")


if __name__ == "__main__":
    main()
