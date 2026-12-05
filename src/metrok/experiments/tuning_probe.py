"""Conjectura 1: aprender a afinação de cada metrônomo, não as conexões.

Cada neurônio tem dois parâmetros próprios: ganho g (força com que responde às entradas) e
limiar b (frequência natural). A cada lote, a dissonância desce uma vez pela rede (um passo de
Kuramoto por camada, como em noise_probe) e só g e b mudam: um número por neurônio, custo
proporcional ao número de neurônios, não ao de pesos. As conexões mudam raramente: a cada N lotes
a dissonância daquele lote é consolidada nos pesos (Δθ × atividade de entrada). N = 0: nunca.

O ganho é guardado nos próprios pesos (W_i ← (1 + Δg_i)·W_i), então a rede é a mesma CNN.

    uv run python -m metrok.experiments.tuning_probe --consolidate 0 10 100 1
"""

import argparse
import math
import time

import torch
import torch.nn.functional as F

from metrok.data.cifar import augmented
from metrok.data.toy import Split, batches
from metrok.experiments.noise_probe import build, dissonance_deltas, neuron_mean
from metrok.metrics import accuracy
from metrok.seeding import (
    STREAM_AUGMENT,
    STREAM_DATA,
    load_shared_init,
    make_generator,
    seed_everything,
)


class VecAdam:
    """Adam para vetores por neurônio."""

    def __init__(self, n_list, device, b1=0.9, b2=0.999, eps=1e-12):
        self.m = [torch.zeros(n, device=device) for n in n_list]
        self.v = [torch.zeros(n, device=device) for n in n_list]
        self.t, self.b1, self.b2, self.eps = 0, b1, b2, eps

    def directions(self, grads):
        self.t += 1
        c1, c2 = 1 - self.b1**self.t, 1 - self.b2**self.t
        out = []
        for m, v, g in zip(self.m, self.v, grads):
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            out.append((m / c1) / ((v / c2).sqrt() + self.eps))
        return out


def shape_like(v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return v.view(1, -1, *[1] * (t.dim() - 2))


@torch.no_grad()
def tune_step(model, x, y, args, st, consolidate: bool):
    cache = model.forward_cache(x)
    sig = dissonance_deltas(model, cache, y, args.span, args.beta, args.K, mobility=True)
    layers = model.layers
    g_b = [neuron_mean(s) for s in sig]
    g_g = [
        neuron_mean(s * (z - shape_like(layer.bias, z)))
        for s, z, layer in zip(sig, cache.zs, layers)
    ]
    d_b = st["adam_b"].directions(g_b)
    d_g = st["adam_g"].directions(g_g)
    if consolidate:
        for li, s in enumerate(sig):
            model.set_param_grads(li, cache.acts[li], s)
            layers[li].bias.grad = None
        st["opt_w"].step()
        st["opt_w"].zero_grad(set_to_none=True)
    for layer, db, dg in zip(layers, d_b, d_g):
        layer.bias -= args.lr_neuron * db
        layer.weight *= (1 - args.lr_neuron * dg).view(-1, *[1] * (layer.weight.dim() - 1))


def bp_tuned_step(model, x, y, args, st):
    """Controle: o mesmo esquema (ganho e limiar com Adam próprio, pesos com Adam a cada lote),
    mas com o gradiente exato do backprop no lugar da dissonância."""
    layers = model.layers
    for layer in layers:
        layer.weight.grad = layer.bias.grad = None
    F.cross_entropy(model(x), y).backward()
    with torch.no_grad():
        g_b = [layer.bias.grad for layer in layers]
        g_g = [(layer.weight.grad * layer.weight).flatten(1).sum(1) for layer in layers]
        d_b = st["adam_b"].directions(g_b)
        d_g = st["adam_g"].directions(g_g)
        for layer in layers:
            layer.bias.grad = None
        st["opt_w"].step()
        st["opt_w"].zero_grad(set_to_none=True)
        for layer, db, dg in zip(layers, d_b, d_g):
            layer.bias -= args.lr_neuron * db
            layer.weight *= (1 - args.lr_neuron * dg).view(-1, *[1] * (layer.weight.dim() - 1))


def run(args, n_cons, device):
    seed_everything(args.seed)
    model, arch, data = build(args.task, tuple(args.channels))
    load_shared_init(model, arch, args.seed)
    model.to(device)
    train, test = data.train.to(device), data.test.to(device)
    train_eval = Split(train.x[:10_000], train.y[:10_000], train.transform)  # sobreajuste
    g_data = make_generator(args.seed, STREAM_DATA)
    if args.augment:  # train_eval (acima) fica sem aumento
        train = augmented(train, make_generator(args.seed, STREAM_AUGMENT, device))
    if n_cons is None:
        tag = "backprop"
        opt = torch.optim.Adam(model.parameters(), args.lr)
    else:
        opt = None
        tag = f"afinação, pesos a cada {n_cons} lotes" if n_cons else "afinação, pesos fixos"
        if n_cons < 0:
            tag = "backprop com ganho e limiar (controle)"
        sizes = [layer.weight.shape[0] for layer in model.layers]
        st = {
            "adam_b": VecAdam(sizes, device),
            "adam_g": VecAdam(sizes, device),
            "opt_w": torch.optim.Adam([layer.weight for layer in model.layers], args.lr),
        }
    if args.decay == "cos":
        tag += ", passo decaindo"
    if args.augment:
        tag += ", aumento"
    total = args.epochs * math.ceil(len(train) / args.batch_size)
    lr_neuron0 = args.lr_neuron
    out, step = [], 0
    for ep in range(args.epochs):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for x, y in batches(train, args.batch_size, g_data):
            if args.decay == "cos":  # ganho, limiar e pesos decaem juntos até 0
                mult = 0.5 * (1 + math.cos(math.pi * step / total))
                args.lr_neuron = lr_neuron0 * mult
                opts = [opt] if opt is not None else [st["opt_w"]]
                for o in opts:
                    for group in o.param_groups:
                        group["lr"] = args.lr * mult
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model(x), y).backward()
                opt.step()
            elif n_cons < 0:
                bp_tuned_step(model, x, y, args, st)
            else:
                cons = n_cons > 0 and step % n_cons == 0
                tune_step(model, x, y, args, st, cons)
            step += 1
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        acc = accuracy(model, test)
        acc_tr = accuracy(model, train_eval)
        out.append((acc, dt))
        print(
            f"  [{tag}] época {ep + 1}: teste {100 * acc:.2f}%  treino {100 * acc_tr:.2f}%  {dt:.2f} s/época",
            flush=True,
        )
    return tag, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", default="cifar10", choices=["cifar10", "mnist"])
    p.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument(
        "--consolidate",
        type=int,
        nargs="*",
        default=[0, 100, 10, 1],
        help="N; 0 = nunca; -1 = controle: backprop com ganho e limiar",
    )
    p.add_argument("--backprop", action="store_true", help="roda também o backprop (Adam)")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam dos pesos (e do backprop)")
    p.add_argument("--lr-neuron", type=float, default=1e-2, help="Adam de ganho e limiar")
    p.add_argument(
        "--decay", default="none", choices=["none", "cos"], help="passo ao longo do treino"
    )
    p.add_argument("--span", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--K", type=float, default=1.0)
    p.add_argument("--augment", action="store_true", help="recortes e espelhamento no treino")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    dev = torch.device(a.device)
    runs = ([None] if a.backprop else []) + a.consolidate
    lr_neuron0 = a.lr_neuron
    summary = []
    for n in runs:
        a.lr_neuron = lr_neuron0
        summary.append(run(a, n, dev))
    print("\nversão                                 pico (época)   final    s/época")
    for tag, res in summary:
        accs = [r[0] for r in res]
        best = max(range(len(accs)), key=accs.__getitem__)
        t = sum(r[1] for r in res[1:]) / max(1, len(res) - 1)
        print(
            f"{tag:<38} {100 * accs[best]:6.2f}% ({best + 1:>2})  {100 * accs[-1]:6.2f}%  {t:7.2f}"
        )


if __name__ == "__main__":
    main()
