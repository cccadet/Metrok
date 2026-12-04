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

    uv run python -m metrok.experiments.noise_probe --task cifar10 --select backprop dissonance random
"""

import argparse
import math
import time

import torch
import torch.nn.functional as F

from metrok.data.cifar import make_cifar10
from metrok.data.mnist import make_mnist
from metrok.data.toy import batches
from metrok.metrics import accuracy
from metrok.models.conv import SmallCNN
from metrok.models.mlp import MLP
from metrok.seeding import STREAM_DATA, load_shared_init, make_generator, seed_everything

STREAM_NOISE = 4_000


def build(task: str):
    if task == "cifar10":
        return SmallCNN((32, 64, 128)), "cifar10_cnn32-64-128_tanh", make_cifar10()
    return MLP([784, 256, 256, 10]), "mnist_mlp784-256-256-10_tanh", make_mnist()


def neuron_reduce(t: torch.Tensor) -> torch.Tensor:
    """|t| médio por neurônio: média no lote e, numa convolução, no espaço."""
    t = t.abs()
    return t.mean((0, 2, 3)) if t.dim() == 4 else t.mean(0)


@torch.no_grad()
def dissonance(model, cache, y, span: float, beta: float, K: float) -> list[torch.Tensor]:
    """Uma passada de cima para baixo pelos vizinhos. Devolve a dissonância de cada neurônio,
    por camada (mesma ordem de model.layers)."""
    n_layers = len(model.layers)
    p = cache.logits.softmax(1)
    th_out = span * math.pi * (1 - p)
    target = span * math.pi * (1 - F.one_hot(y, p.shape[1]).to(p.dtype))
    th_out_n = th_out + beta * (target - th_out)
    scores = [None] * n_layers
    scores[-1] = neuron_reduce(th_out_n - th_out)
    th_up, th_up_n = th_out, th_out_n
    for h in range(n_layers - 1, 0, -1):  # camada escondida h (acts[h]), de cima para baixo
        a = cache.acts[h]
        th = span * math.pi * (1 - a) / 2
        diff = torch.cat([th_up_n.sin() - th_up.sin(), th_up_n.cos() - th_up.cos()])
        shape2 = torch.Size((2 * a.shape[0], *a.shape[1:]))
        t_sin, t_cos = model.transpose(h, diff, shape2).chunk(2)
        d_th = K * (th.cos() * t_sin - th.sin() * t_cos)
        scores[h - 1] = neuron_reduce(d_th)
        th_up, th_up_n = th, th + d_th
    return scores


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
    model, arch, data = build(args.task)
    load_shared_init(model, arch, args.seed)
    model.to(device)
    train, test = data.train.to(device), data.test.to(device)
    g = make_generator(args.seed, STREAM_NOISE, device)
    g_data = make_generator(args.seed, STREAM_DATA)
    g_val = make_generator(args.seed, STREAM_NOISE + 1, device)
    scale = [layer.weight.abs().mean().item() for layer in model.layers]
    opt = torch.optim.Adam(model.parameters(), 1e-3) if select == "backprop" else None
    tag = select if select == "backprop" else f"{select} k={k} σ={sigma}"
    if select == "path" and args.prop_k:
        tag += f" prop={args.prop_k}"
    out = []
    for ep in range(args.epochs):
        torch.cuda.synchronize(device)
        t0, steps, acc_n = time.perf_counter(), 0, 0
        for x, y in batches(train, args.batch_size, g_data):
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model(x), y).backward()
                opt.step()
            else:
                vi = torch.randint(len(train), (args.batch_size,), generator=g_val, device=device)
                xv, yv = train.prep(train.x[vi]), train.y[vi]
                acc_n += noise_step(model, x, y, xv, yv, select, k, sigma, scale, g, args)
            steps += 1
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        acc = accuracy(model, test)
        out.append((acc, dt))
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
    p.add_argument("--prop-k", type=int, default=None, help="path: por quantos neurônios desce")
    p.add_argument(
        "--test", default="other", choices=["other", "same"], help="lote em que o ajuste é testado"
    )
    a = p.parse_args()
    dev = torch.device(a.device)
    summary = []
    for sel in a.select:
        combos = [(None, None)] if sel == "backprop" else [(k, s) for k in a.k for s in a.sigma]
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
