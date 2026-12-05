"""Satélites: o caminho de volta separado do de ida.

Cada neurônio central (canal) faz o cálculo. Ao lado dele há S satélites que não entram no
cálculo: cada um escuta a oscilação de uma parte dos neurônios da camada de cima, por pesos de
escuta B próprios (não os pesos W de ida), e empurra o central por proximidade. O central se move
pela média dos satélites × f'(z) (local) e, como na conjectura 1 (tuning_probe), muda só ganho e
limiar a cada lote; as conexões W são consolidadas a cada N lotes.

Como os satélites aprendem de quem escutar (sincronia): a cada M lotes o central oscila (um
pequeno ruído ξ na sua ativação) e o satélite reforça a escuta dos neurônios de cima que
respondem em fase: B ← (1 − λ)·B + λ·⟨Δz_cima ⊗ ξ⟩/σ². A média dessa correlação é W, então B
tende aos pesos de ida sem copiá-los.

`--listen f`: fração dos neurônios de cima que cada central escuta (somando seus S satélites).
`--feedback fixed`: B aleatório e fixo (controle, como o DFA mas só entre vizinhos).
`--groups G`: escuta esparsa de verdade. Os canais de cada camada são divididos em G grupos e cada
central escuta só o grupo correspondente de cima (1/G dos neurônios); a volta vira uma convolução em
grupos e custa 1/G. A densa da saída (10 neurônios) continua escutando todos.
`--mix 4sat`: 4 satélites por central: 1 escuta a camada de cima, 2 escutam vizinhos da mesma
camada que oscilam em fase com ele, 1 escuta a dissonância das entradas (camada de baixo).

    uv run python -m metrok.experiments.satellite_probe --listen 1 0.5 0.25
"""

import argparse
import math
import time

import torch
import torch.nn.functional as F
from torch.nn import grad as nn_grad

from metrok.data.cifar import augmented
from metrok.data.toy import Split, batches
from metrok.experiments.noise_probe import _phase_diff, _phase_drive, build, neuron_mean
from metrok.experiments.tuning_probe import VecAdam, shape_like
from metrok.metrics import accuracy
from metrok.seeding import (
    STREAM_AUGMENT,
    STREAM_DATA,
    load_shared_init,
    make_generator,
    seed_everything,
)

STREAM_SAT = 5_000


def listen_mask(w: torch.Tensor, frac: float, g: torch.Generator) -> torch.Tensor:
    """Máscara (C_cima, C_baixo, 1, 1 | ): cada central escuta uma fração dos de cima."""
    c_up, c_low = w.shape[0], w.shape[1]
    keep = torch.rand(c_up, c_low, generator=g, device=w.device) < frac
    return keep.to(w.dtype).view(c_up, c_low, *[1] * (w.dim() - 2))


def diag_blocks(w: torch.Tensor, G: int) -> torch.Tensor:
    """Os blocos da diagonal de W (C_cima, C_baixo, k, k) em G grupos, na forma de pesos de uma
    convolução em grupos: (C_cima, C_baixo/G, k, k). O grupo g de cima liga só ao grupo g de baixo."""
    c_up, c_low = w.shape[:2]
    blocks = w.view(G, c_up // G, G, c_low // G, *w.shape[2:])
    return torch.cat([blocks[i, :, i] for i in range(G)])


def grouped_input(shape, w, g, layer, G: int, impl: str) -> torch.Tensor:
    """Volta da escuta em G grupos: o grupo i de cima chega só ao grupo i de baixo.

    impl "grouped": uma convolução em grupos do cudnn (algoritmos mal otimizados, custo instável).
    impl "split": G convoluções comuns, uma por grupo, com C/G canais cada (custo C²/G estável)."""
    if impl == "grouped":
        return nn_grad.conv2d_input(shape, w, g, layer.stride, layer.padding, layer.dilation, G)
    c_low = shape[1] // G
    sub = torch.Size((shape[0], c_low, *shape[2:]))
    parts = [
        nn_grad.conv2d_input(sub, wi, gi.contiguous(), layer.stride, layer.padding, layer.dilation)
        for wi, gi in zip(w.chunk(G), g.chunk(G, 1))
    ]
    return torch.cat(parts, 1)


def grouped_weight(x, wshape, dz, layer, G: int, impl: str) -> torch.Tensor:
    """Correlação ⟨Δz ⊗ ξ⟩ só dentro de cada grupo (forma da escuta em grupos)."""
    if impl == "grouped":
        return nn_grad.conv2d_weight(x, wshape, dz, layer.stride, layer.padding, layer.dilation, G)
    sub = (wshape[0] // G, *wshape[1:])
    parts = [
        nn_grad.conv2d_weight(
            xi.contiguous(), sub, di.contiguous(), layer.stride, layer.padding, layer.dilation
        )
        for xi, di in zip(x.chunk(G, 1), dz.chunk(G, 1))
    ]
    return torch.cat(parts)


class Satellites:
    def __init__(
        self, model, frac, feedback, g, lam=0.1, sigma=0.05, mix="up", groups=1, impl="split"
    ):
        self.model, self.feedback, self.lam, self.sigma = model, feedback, lam, sigma
        self.mix, self.impl = mix, impl
        self.dense_listen, self.solo_n, self.solo_pos = "noise", 2048, 0
        self.conv_listen, self.backward = "sync", "phase"
        self.B, self.mask, self.G = {}, {}, {}
        # escuta lateral (mesma camada): quem costuma estar em fase com o central, por canal
        self.L = [
            torch.zeros(layer.weight.shape[0], layer.weight.shape[0], device=layer.weight.device)
            for layer in model.layers[:-1]
        ]
        for h in range(1, len(model.layers)):  # pesos de escuta da camada h-1 para a h
            w = model.layers[h].weight
            G = (
                groups
                if w.dim() == 4 and w.shape[0] % groups == 0 and w.shape[1] % groups == 0
                else 1
            )
            self.G[h] = G
            if G > 1:
                # escuta esparsa de verdade: cada central escuta só o seu grupo de cima (1/G),
                # e a volta é uma convolução em grupos (custo / G)
                shape = (w.shape[0], w.shape[1] // G, *w.shape[2:])
                self.mask[h] = None
                self.B[h] = torch.randn(shape, generator=g, device=w.device) * w.std().item()
                continue
            if w.dim() == 2 and model.layers[h - 1].weight.dim() == 4:
                # densa depois de conv: a escuta é por canal, repetida no espaço
                c_low = model.layers[h - 1].weight.shape[0]
                m = listen_mask(w.new_empty(w.shape[0], c_low), frac, g)
                m = m.repeat_interleave(w.shape[1] // c_low, 1)
            else:
                m = listen_mask(w, frac, g)
            self.mask[h] = m
            scale = w.std().item()
            self.B[h] = (torch.randn(w.shape, generator=g, device=w.device) * scale) * m

    def deltas(self, cache, y, span, beta, K):
        """A dissonância desce pelos satélites (pesos B), não por W."""
        m = self.model
        n = len(m.layers)
        p = cache.logits.softmax(1)
        th_out = span * math.pi * (1 - p)
        target = span * math.pi * (1 - F.one_hot(y, p.shape[1]).to(p.dtype))
        out = [None] * n
        out[-1] = beta * (target - th_out)
        th_up, d_up = th_out, out[-1]
        for h in range(n - 1, 0, -1):
            a = cache.acts[h]
            G = self.G[h]
            if self.backward == "linear":
                # ablação: sem seno e cosseno, a dissonância desce linear (Δθ ≈ K·Bᵀ·Δθ_cima)
                sig, shp = d_up, a.shape
            else:
                sig, shp = _phase_diff(th_up, d_up), torch.Size((2 * a.shape[0], *a.shape[1:]))
            if G > 1:
                t = grouped_input(shp, self.B[h], sig, m.layers[h], G, self.impl)
            else:
                t = m.transpose(h, sig, shp, weight=self.B[h])
            if self.backward == "linear":
                th, d_th = None, K * t
            else:
                th, d_th = _phase_drive(a, t, span, K)
            d_th = d_th * m.derivative(h, cache)
            out[h - 1] = d_th
            th_up, d_up = th, d_th
        return out

    @torch.no_grad()
    def sync_lateral(self, cache):
        """Satélites laterais: reforçam a escuta dos vizinhos da mesma camada que oscilam em fase
        com o central (correlação das atividades por canal), sem contar o próprio central."""
        for li, L in enumerate(self.L):
            a = cache.acts[li + 1]
            a = a.transpose(0, 1).flatten(1) if a.dim() == 4 else a.T  # (C, amostras)
            a = a - a.mean(1, keepdim=True)
            a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)
            corr = (a @ a.T).clamp_min(0)
            corr.fill_diagonal_(0)
            L.mul_(1 - self.lam).add_(corr, alpha=self.lam)

    def mixed(self, cache, up):
        """4 satélites: 1 de cima (o sinal `up`), 2 da própria camada (vizinhos em fase), 1 de
        baixo (a dissonância das entradas do central, pelos pesos de entrada dele). Cada um é
        levado à mesma amplitude do de cima; o central se move pela média."""
        m = self.model
        out = list(up)
        for li in range(len(m.layers) - 1):
            d = up[li]
            rms = d.square().mean().sqrt()

            def norm(t, rms=rms):
                return t * (rms / t.square().mean().sqrt().clamp_min(1e-30))

            L = self.L[li] / self.L[li].sum(1, keepdim=True).clamp_min(1e-12)
            lat = torch.einsum("ck,bk...->bc...", L, d)
            parts = [d, norm(lat), norm(lat)]
            if li > 0:
                below = m.forward_nobias(li, up[li - 1]) * m.derivative(li + 1, cache)
                parts.append(norm(below))
            out[li] = sum(parts) / len(parts)
        return out

    @torch.no_grad()
    def sync(self, cache, g):
        """O central oscila; o satélite aprende quem responde em fase."""
        if self.mix == "4sat":
            self.sync_lateral(cache)
        if self.feedback != "sync":
            return
        m = self.model
        for h, B in self.B.items():
            layer = m.layers[h]
            if isinstance(layer, torch.nn.Linear) and self.dense_listen != "noise":
                continue  # a densa escuta por solo/oracle a cada lote (sat_step)
            a = cache.acts[h]
            xi = torch.randn(a.shape, generator=g, device=a.device) * self.sigma
            dz = m.forward_nobias(h, xi)  # resposta dos de cima à oscilação do central
            layer = m.layers[h]
            n = a.shape[0]
            if isinstance(layer, torch.nn.Linear):
                corr = dz.T @ m._input_for(layer, xi) / n
            else:
                corr = grouped_weight(xi, B.shape, dz, layer, self.G[h], self.impl) / n
            corr = corr / self.sigma**2
            if self.mask[h] is not None:
                corr = corr * self.mask[h]
            B.mul_(1 - self.lam).add_(corr, alpha=self.lam)

    @torch.no_grad()
    def oracle_conv(self):
        """Ablação: a escuta das convoluções é exatamente W (nos blocos/máscara), sem aprender."""
        for h, B in self.B.items():
            w = self.model.layers[h].weight
            if w.dim() != 4:
                continue
            B.copy_(diag_blocks(w, self.G[h]) if self.G[h] > 1 else w * self.mask[h])

    @torch.no_grad()
    def listen_dense(self, h, B, layer):
        """Escuta da camada densa.

        oracle: B = W (teste: mostra quanto a escuta perfeita ajudaria; não é o mecanismo).
        solo: a cada sincronia, `solo_n` centrais oscilam um de cada vez (os próximos na fila,
        em ciclo) e os satélites gravam a resposta exata dos de cima. A resposta de cima ao
        central j oscilando sozinho com amplitude σ é σ·W[:, j], e é isso que se lê aqui."""
        w = layer.weight
        if self.dense_listen == "oracle":
            B.copy_(w * self.mask[h])
            return
        d = w.shape[1]
        idx = (self.solo_pos + torch.arange(self.solo_n, device=w.device)) % d
        self.solo_pos = (self.solo_pos + self.solo_n) % d
        resp = w.index_select(1, idx)  # resposta de cima a cada central oscilando sozinho / σ
        B[:, idx] = resp * self.mask[h][:, idx]

    def alignment(self) -> list[float]:
        out = []
        for h, B in sorted(self.B.items()):
            w = self.model.layers[h].weight
            ref = diag_blocks(w, self.G[h]) if self.G[h] > 1 else w * self.mask[h]
            out.append(F.cosine_similarity(ref.flatten(), B.flatten(), 0).item())
        return out


@torch.no_grad()
def sat_step(model, sat, x, y, args, st, consolidate, sync, g):
    cache = model.forward_cache(x)
    if sat.conv_listen == "oracle":
        sat.oracle_conv()
    elif sync:
        sat.sync(cache, g)
    if sat.dense_listen != "noise":
        for h, B in sat.B.items():
            if isinstance(model.layers[h], torch.nn.Linear):
                sat.listen_dense(h, B, model.layers[h])
    sig = sat.deltas(cache, y, args.span, args.beta, args.K)
    if sat.mix == "4sat":
        sig = sat.mixed(cache, sig)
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
        layer.bias -= args.lr_neuron_now * db
        layer.weight *= (1 - args.lr_neuron_now * dg).view(-1, *[1] * (layer.weight.dim() - 1))


def run(args, frac, feedback, device):
    seed_everything(args.seed)
    model, arch, data = build(args.task, tuple(args.channels))
    load_shared_init(model, arch, args.seed)
    model.to(device)
    train, test = data.train.to(device), data.test.to(device)
    train_eval = Split(train.x[:10_000], train.y[:10_000], train.transform)  # sobreajuste
    g_data = make_generator(args.seed, STREAM_DATA)
    if args.augment:  # train_eval (acima) fica sem aumento
        train = augmented(train, make_generator(args.seed, STREAM_AUGMENT, device))
    g = make_generator(args.seed, STREAM_SAT, device)
    sat = Satellites(
        model,
        frac,
        feedback,
        g,
        lam=args.lam,
        sigma=args.sigma,
        mix=args.mix,
        groups=args.groups,
        impl=args.impl,
    )
    sat.dense_listen, sat.solo_n = args.dense_listen, args.solo_n
    sat.conv_listen, sat.backward = args.conv_listen, args.backward
    sizes = [layer.weight.shape[0] for layer in model.layers]
    st = {
        "adam_b": VecAdam(sizes, device),
        "adam_g": VecAdam(sizes, device),
        "opt_w": torch.optim.Adam([layer.weight for layer in model.layers], args.lr),
    }
    tag = f"satélites {feedback}, escuta {frac:g}, pesos a cada {args.consolidate}"
    if args.mix == "4sat":
        tag += ", 4 (cima, 2 laterais, baixo)"
    if args.groups > 1:
        tag = f"satélites {feedback}, escuta em {args.groups} grupos (1/{args.groups})"
    if args.dense_listen != "noise":
        tag += f", densa: {args.dense_listen}"
    if args.conv_listen != "sync":
        tag += f", conv: {args.conv_listen}"
    if args.backward != "phase":
        tag += f", volta {args.backward}"
    tag += f", lr neurônio {args.lr_neuron:g}" + (" cos" if args.decay == "cos" else "")
    if args.augment:
        tag += ", aumento"
    total = args.epochs * math.ceil(len(train) / args.batch_size)
    args.lr_neuron_now = args.lr_neuron
    out, step = [], 0
    for ep in range(args.epochs):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for x, y in batches(train, args.batch_size, g_data):
            if args.decay == "cos":  # ganho, limiar e pesos decaem juntos até 0
                mult = 0.5 * (1 + math.cos(math.pi * step / total))
                args.lr_neuron_now = args.lr_neuron * mult
                for group in st["opt_w"].param_groups:
                    group["lr"] = args.lr * mult
            cons = args.consolidate > 0 and step % args.consolidate == 0
            sync = step % args.sync_every == 0
            sat_step(model, sat, x, y, args, st, cons, sync, g)
            step += 1
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        acc = accuracy(model, test)
        acc_tr = accuracy(model, train_eval)
        out.append((acc, dt))
        al = " ".join(f"{c:.2f}" for c in sat.alignment())
        print(
            f"  [{tag}] época {ep + 1}: teste {100 * acc:.2f}%  treino {100 * acc_tr:.2f}%  {dt:.2f} s/época  cos(B, W) {al}",
            flush=True,
        )
    return tag, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", default="cifar10", choices=["cifar10", "mnist"])
    p.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument("--listen", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    p.add_argument("--feedback", nargs="+", default=["sync"], choices=["sync", "fixed"])
    p.add_argument("--groups", type=int, default=1, help="escuta esparsa real: G grupos")
    p.add_argument("--conv-listen", default="sync", choices=["sync", "oracle"])
    p.add_argument("--backward", default="phase", choices=["phase", "linear"])
    p.add_argument("--dense-listen", default="noise", choices=["noise", "solo", "oracle"])
    p.add_argument(
        "--solo-n", type=int, default=2048, help="centrais que oscilam sozinhos por lote"
    )
    p.add_argument(
        "--impl", default="split", choices=["split", "grouped"], help="como rodar os grupos"
    )
    p.add_argument(
        "--mix",
        default="up",
        choices=["up", "4sat"],
        help="4sat: 1 de cima, 2 laterais, 1 de baixo",
    )
    p.add_argument("--consolidate", type=int, default=10, help="pesos a cada N lotes; 0 = nunca")
    p.add_argument("--sync-every", type=int, default=10, help="satélites aprendem a cada M lotes")
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-neuron", type=float, default=1e-2)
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
    summary = [run(a, f, fb, dev) for fb in a.feedback for f in a.listen]
    print(
        "\nversão                                                  pico (época)   final   s/época"
    )
    for tag, res in summary:
        accs = [r[0] for r in res]
        best = max(range(len(accs)), key=accs.__getitem__)
        t = sum(r[1] for r in res[1:]) / max(1, len(res) - 1)
        print(
            f"{tag:<55} {100 * accs[best]:6.2f}% ({best + 1:>2})  {100 * accs[-1]:6.2f}%  {t:6.2f}"
        )


if __name__ == "__main__":
    main()
