"""Etapa 2: CNN pequena (3 convoluções + 1 densa) no CIFAR-10, sem aumento de dados.

Roda V1 a V4 em cada ablação de camada (H1, H2, Total) contra readout, backprop e DFA.
Portão: Total supera o DFA com folga clara (5 pontos ou mais).

O acoplamento de Kuramoto entre convoluções é a própria convolução (vindo de baixo) e a
convolução transposta (vindo de cima): cada neurônio só fala com o campo receptivo.

Exemplos:
    uv run python -m metrok.experiments.stage2                        # tudo, 3 seeds
    uv run python -m metrok.experiments.stage2 --rule phase-V1 --ablation total --seeds 0
"""

import argparse
from dataclasses import asdict

import torch

from metrok.data.cifar import make_cifar10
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
from metrok.experiments.stage1 import ABLATIONS, phase_layers_for
from metrok.models.conv import SmallCNN
from metrok.seeding import load_shared_init, seed_everything
from metrok.train import TrainConfig, train

CHANNELS = (32, 64, 128)
N_HIDDEN = len(CHANNELS)
GATE_MARGIN = 0.05
TRAIN = TrainConfig(epochs=20, batch_size=128, lr=1e-3, align_every=5, log_every=1)


def configs(rules: list[str], ablations: list[str]) -> list[tuple[str, str]]:
    out = []
    for r in rules:
        if not r.startswith("phase"):
            out.append((r, "-"))
            continue
        seen = set()
        for a in ablations:
            key = phase_layers_for(a, N_HIDDEN)
            key = N_HIDDEN if key is None else min(key, N_HIDDEN)
            if key not in seen:
                seen.add(key)
                out.append((r, a))
    return out


def run_one(rule_name: str, ablation: str, seed: int, args, device) -> dict:
    device = torch.device(device)
    torch.set_num_threads(1)
    data = make_cifar10()
    cfg = TrainConfig(**{**asdict(TRAIN), **train_overrides(args)})
    seed_everything(seed)
    model = SmallCNN(channels=CHANNELS, activation=args.activation)
    arch = f"cifar10_cnn{'-'.join(map(str, CHANNELS))}_{args.activation}"
    load_shared_init(model, arch, seed)
    phase_layers = phase_layers_for(ablation, N_HIDDEN) if ablation != "-" else None
    rule = build_rule(rule_name, args, phase_layers=phase_layers)
    res = train(model, rule, data.train, data.test, cfg, seed, device, epoch_fn=epoch_tick)
    params = {
        "task": "cifar10",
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
    p.add_argument(
        "--rule",
        nargs="+",
        choices=[*BASE_RULES, *PHASE_RULES, "phase", "all"],
        default=["all"],
        help="uma ou mais; 'phase' = V1..V4; 'all' = tudo",
    )
    p.add_argument("--ablation", nargs="+", choices=[*ABLATIONS, "all"], default=["all"])
    p.add_argument("--activation", default="tanh", choices=["tanh", "relu"])
    add_run_args(p)
    add_phase_args(p)
    # Ponto de partida: os achados da etapa 1 (span, T, K, mobility). Ver CLAUDE.md.
    p.set_defaults(span=0.1, T=4, K=0.2, sigma=0.005, mobility=True, jobs=1)
    # T = 4 alinha tanto quanto T = 8 (cos 0.98 a 1.00) pela metade do custo; T = 2 não
    # alcança a 1ª camada (3 convoluções). A GPU já satura com 1 processo; com mais de um,
    # o tempo por época de cada rodada sai inflado pela disputa (V1 deu 55 s em vez de 23 s).
    args = p.parse_args(argv)

    groups = {"all": BASE_RULES + PHASE_RULES, "phase": PHASE_RULES}
    rules = list(dict.fromkeys(r for name in args.rule for r in groups.get(name, [name])))
    ablations = list(ABLATIONS) if "all" in args.ablation else args.ablation
    device = torch.device(args.device)
    make_cifar10()  # baixa antes de abrir os processos
    if not args.no_mlflow:
        setup_mlflow("stage2")

    cfgs = configs(rules, ablations)
    combos = [(r, a, s) for r, a in cfgs for s in args.seeds]
    epochs = train_overrides(args).get("epochs", TRAIN.epochs)
    outs = run_parallel(run_one, combos, args, device, total_epochs=epochs * len(combos))
    results = {}
    for (r, a, s), out in zip(combos, outs):
        results[(r, a, s)] = out["summary"]
        if not args.no_mlflow:
            log_mlflow(out, f"cifar10-{r}-{a}-s{s}")

    print(
        f"\n== CIFAR-10 CNN {'-'.join(map(str, CHANNELS))} "
        f"(portão: Total >= DFA + {100 * GATE_MARGIN:.0f} pontos) =="
    )
    print(
        f"{'regra':<10} {'abl.':<6} {'teste final (%)':>17} {'melhor (%)':>17} "
        f"{'s/época':>8} {'passo MB':>8}  cos(Δ,∇) por camada"
    )
    dfa_mean = None
    if ("dfa", "-", args.seeds[0]) in results:
        dfa_vals = [results[("dfa", "-", s)]["test_acc"] for s in args.seeds]
        dfa_mean = sum(dfa_vals) / len(dfa_vals)
    for r, a in cfgs:
        rows = [results[(r, a, s)] for s in args.seeds]
        finals = [x["test_acc"] for x in rows]
        t = sum(x["epoch_time_s"] for x in rows) / len(rows)
        mem = max(x.get("step_mem_mb", float("nan")) for x in rows)
        mark = ""
        if a == "total" and dfa_mean is not None:
            mark = "PASSA" if min(finals) >= dfa_mean + GATE_MARGIN else ""
        print(
            f"{r:<10} {a:<6} {fmt_pct(finals):>17} "
            f"{fmt_pct([x['best_test_acc'] for x in rows]):>17} {t:8.2f} {mem:8.1f}  "
            f"{fmt_cos(rows)}  {mark}"
        )


if __name__ == "__main__":
    main()
