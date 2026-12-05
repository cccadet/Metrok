"""Tempo e memória por passo: backprop contra satélites com escuta em G grupos.

Memória = pico durante o passo − memória já alocada antes dele (como `step_mem_mb` no treino).

    uv run python -m metrok.experiments.satellite_bench
"""

import argparse
import time

import torch
import torch.nn.functional as F

from metrok.experiments.satellite_probe import Satellites, sat_step
from metrok.experiments.tuning_probe import VecAdam
from metrok.models.conv import SmallCNN


def measure(fn, device, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) / n * 1e3
    mb = (torch.cuda.max_memory_allocated(device) - base) / 2**20
    return ms, mb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--widths", type=int, nargs="+", default=[1, 4, 8], help="× (32, 64, 128)")
    p.add_argument("--groups", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--impl", nargs="+", default=["split", "grouped"])
    p.add_argument(
        "--deterministic", action="store_true", help="cudnn determinístico, como no treino"
    )
    a = p.parse_args()
    torch.backends.cudnn.deterministic = a.deterministic
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    args = argparse.Namespace(span=0.1, beta=0.5, K=1.0, lr_neuron=1e-2, lr_neuron_now=1e-2)
    x = torch.randn(a.batch_size, 3, 32, 32, device=dev)
    y = torch.randint(0, 10, (a.batch_size,), device=dev)
    print(f"{'canais':<16} {'versão':<28} {'ms/passo':>9} {'× bp':>6} {'MB/passo':>9} {'× bp':>6}")
    for wmul in a.widths:
        ch = tuple(c * wmul for c in (32, 64, 128))
        model = SmallCNN(ch).to(dev)
        opt = torch.optim.Adam(model.parameters(), 1e-3)

        def bp(model=model, opt=opt):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            opt.step()

        t_bp, m_bp = measure(bp, dev)
        opt.zero_grad(set_to_none=True)
        name = "-".join(map(str, ch))
        print(f"{name:<16} {'backprop':<28} {t_bp:9.1f} {1:6.2f} {m_bp:9.1f} {1:6.2f}")
        g = torch.Generator(dev).manual_seed(0)
        for G, impl in [(G, i) for G in a.groups for i in a.impl if G > 1 or i == a.impl[0]]:
            sat = Satellites(model, 1.0, "sync", g, groups=G, impl=impl)
            sizes = [layer.weight.shape[0] for layer in model.layers]
            st = {
                "adam_b": VecAdam(sizes, dev),
                "adam_g": VecAdam(sizes, dev),
                "opt_w": torch.optim.Adam([layer.weight for layer in model.layers], 1e-3),
            }
            counter = [0]

            def step(sat=sat, st=st, counter=counter, model=model, g=g):
                sat_step(model, sat, x, y, args, st, True, counter[0] % 10 == 0, g)
                counter[0] += 1

            t, m = measure(step, dev)
            label = "satélites, escuta toda" if G == 1 else f"satélites, 1/{G} {impl}"
            print(f"{'':<16} {label:<28} {t:9.1f} {t / t_bp:6.2f} {m:9.1f} {m / m_bp:6.2f}")
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
