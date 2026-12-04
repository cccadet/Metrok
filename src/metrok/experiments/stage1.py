"""Etapa 1: MLP 784-256-256-10 no MNIST.

Roda V1 a V4 em cada ablação de camada (H1, H2, Total) contra readout, backprop e DFA.
Portão: Total acima de 95% de acurácia de teste, e acima do DFA (ou empatado com ele
usando menos iterações).

Com 2 camadas escondidas, H2 (metade final) é a mesma coisa que H1 e não roda à parte.

Exemplos:
    uv run python -m metrok.experiments.stage1                        # tudo, 3 seeds
    uv run python -m metrok.experiments.stage1 --rule phase-V3 --ablation total --seeds 0
"""

import argparse
import math
from dataclasses import asdict

import torch

from metrok.data.mnist import make_mnist
from metrok.experiments.common import (
    BASE_RULES,
    PHASE_RULES,
    add_phase_args,
    add_run_args,
    build_rule,
    epoch_tick,
    fmt_cos,
    fmt_pct,
    log_mlflow,
    run_parallel,
    setup_mlflow,
    summarize,
    train_overrides,
)
from metrok.models.mlp import MLP
from metrok.seeding import load_shared_init, seed_everything
from metrok.train import TrainConfig, train

SIZES = [784, 256, 256, 10]
GATE = 0.95
TRAIN = TrainConfig(epochs=20, batch_size=128, lr=1e-3, align_every=5, log_every=1)
ABLATIONS = ("H1", "H2", "total")


def phase_layers_for(ablation: str, n_hidden: int) -> int | None:
    if ablation == "H1":
        return 1
    if ablation == "H2":
        return math.ceil(n_hidden / 2)
    return None


def configs(rules: list[str], ablations: list[str]) -> list[tuple[str, str]]:
    """(regra, ablação) sem repetir ablações que coincidem nesta arquitetura."""
    n_hidden = len(SIZES) - 2
    out = []
    for r in rules:
        if not r.startswith("phase"):
            out.append((r, "-"))
            continue
        seen = set()
        for a in ablations:
            key = phase_layers_for(a, n_hidden)
            key = n_hidden if key is None else min(key, n_hidden)
            if key in seen:
                continue
            seen.add(key)
            out.append((r, a))
    return out


def run_one(rule_name: str, ablation: str, seed: int, args, device) -> dict:
    device = torch.device(device)
    torch.set_num_threads(1)
    data = make_mnist()
    cfg = TrainConfig(**{**asdict(TRAIN), **train_overrides(args)})
    seed_everything(seed)
    model = MLP(SIZES, activation=args.activation)
    arch = f"mnist_mlp{'-'.join(map(str, SIZES))}_{args.activation}"
    load_shared_init(model, arch, seed)
    phase_layers = phase_layers_for(ablation, len(SIZES) - 2) if ablation != "-" else None
    rule = build_rule(rule_name, args, phase_layers=phase_layers)
    if args.phase_dtype == "float64" and hasattr(rule, "phase_dtype"):
        rule.phase_dtype = torch.float64
    res = train(model, rule, data.train, data.test, cfg, seed, device, epoch_fn=epoch_tick)
    params = {
        "task": "mnist",
        "seed": seed,
        "arch": arch,
        "rule_name": rule_name,
        "ablation": ablation,
        "device": str(device),
        **rule.params(),
        **asdict(cfg),
    }
    return {"summary": summarize(res), "history": res.history, "params": params}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--rule", choices=[*BASE_RULES, *PHASE_RULES, "phase", "all"], default="all")
    p.add_argument("--ablation", choices=[*ABLATIONS, "all"], default="all")
    p.add_argument("--activation", default="tanh", choices=["tanh", "relu"])
    p.add_argument("--phase-dtype", choices=["float32", "float64"], default="float32")
    add_run_args(p)
    add_phase_args(p)
    # Achados da busca na etapa 1 (ver CLAUDE.md): span pequeno evita a troca de sinal do
    # acoplamento; T e K maiores levam o sinal até a primeira camada; σ acompanha o span.
    p.set_defaults(span=0.1, T=8, K=0.2, sigma=0.005, mobility=True)
    args = p.parse_args(argv)

    rules = {"all": BASE_RULES + PHASE_RULES, "phase": PHASE_RULES}.get(args.rule, [args.rule])
    ablations = list(ABLATIONS) if args.ablation == "all" else [args.ablation]
    device = torch.device(args.device)
    make_mnist()  # baixa antes de abrir os processos
    if not args.no_mlflow:
        setup_mlflow("stage1")

    cfgs = configs(rules, ablations)
    combos = [(r, a, s) for r, a in cfgs for s in args.seeds]
    epochs = train_overrides(args).get("epochs", TRAIN.epochs)
    outs = run_parallel(run_one, combos, args, device, total_epochs=epochs * len(combos))
    results = {}
    for (r, a, s), out in zip(combos, outs):
        results[(r, a, s)] = out["summary"]
        if not args.no_mlflow:
            log_mlflow(out, f"mnist-{r}-{a}-s{s}")

    print(
        f"\n== MNIST {'-'.join(map(str, SIZES))} (portão: Total >= {100 * GATE:.0f}% e >= DFA) =="
    )
    print(
        f"{'regra':<10} {'abl.':<6} {'teste final (%)':>17} {'melhor (%)':>17} "
        f"{'s/época':>8} {'passo MB':>8}  cos(Δ,∇) por camada"
    )
    dfa_best = None
    if ("dfa", "-", args.seeds[0]) in results:
        dfa_best = min(results[("dfa", "-", s)]["test_acc"] for s in args.seeds)
    for r, a in cfgs:
        rows = [results[(r, a, s)] for s in args.seeds]
        finals = [x["test_acc"] for x in rows]
        t = sum(x["epoch_time_s"] for x in rows) / len(rows)
        mem = max(x.get("step_mem_mb", float("nan")) for x in rows)
        mark = ""
        if a == "total":
            ok = min(finals) >= GATE and (dfa_best is None or sum(finals) / len(finals) >= dfa_best)
            mark = "PASSA" if ok else ""
        print(
            f"{r:<10} {a:<6} {fmt_pct(finals):>17} "
            f"{fmt_pct([x['best_test_acc'] for x in rows]):>17} {t:8.2f} {mem:8.2f}  "
            f"{fmt_cos(rows)}  {mark}"
        )
    print("\ndissonância média por camada (Total):")
    for r, a in cfgs:
        if a != "total":
            continue
        rows = [results[(r, a, s)] for s in args.seeds]
        ds = sorted(k for k in rows[0] if k.startswith("dissonance"))
        print(
            f"  {r:<10} "
            + "  ".join(
                f"L{k.split('/')[-1]}={sum(x[k] for x in rows) / len(rows):.1e}" for k in ds
            )
        )


if __name__ == "__main__":
    main()
