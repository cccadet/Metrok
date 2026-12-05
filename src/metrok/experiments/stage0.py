"""Etapa 0 (sanidade): XOR e espirais 2D com rede de 2 camadas.

Portão: resolver XOR (100%) e passar de 90% de acurácia de teste nas espirais.

O XOR usa só 2 neurônios escondidos: com 8, treinar apenas a saída sobre features
aleatórias já resolve, e o teste não diz nada sobre a regra. A regra `readout` é esse
controle (só a saída aprende); uma regra só conta se ficar bem acima dela.

Exemplos:
    uv run python -m metrok.experiments.stage0 --task spirals --rule phase-V1
    uv run python -m metrok.experiments.stage0 --task all --rule all --seeds 0 1 2
"""

import argparse
from dataclasses import asdict

import torch

from metrok.data.toy import make_spirals, make_xor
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

TASKS = {
    "xor": {
        "data": make_xor,
        "hidden": [2],
        "gate": 1.0,
        "train": TrainConfig(epochs=500, batch_size=4, lr=0.05, align_every=100, log_every=10),
    },
    "spirals": {
        "data": make_spirals,
        "hidden": [128],
        "gate": 0.90,
        "train": TrainConfig(epochs=600, batch_size=64, lr=0.03, align_every=100, log_every=10),
    },
}

RULE_NAMES = BASE_RULES + PHASE_RULES


def run_one(task: str, rule_name: str, seed: int, args, device) -> dict:
    """Treina uma configuração e devolve resumo, histórico e parâmetros (o MLflow é
    gravado pelo processo principal: o SQLite não aguenta vários processos escrevendo)."""
    device = torch.device(device)
    torch.set_num_threads(1)
    spec = TASKS[task]
    data = spec["data"]()
    cfg = TrainConfig(**{**asdict(spec["train"]), **train_overrides(args)})
    seed_everything(seed)
    sizes = [data.train.x.shape[1], *spec["hidden"], data.n_classes]
    model = MLP(sizes, activation=args.activation)
    arch = f"{task}_mlp{'-'.join(map(str, sizes))}_{args.activation}"
    load_shared_init(model, arch, seed)
    rule = build_rule(rule_name, args)
    res = train(model, rule, data.train, data.test, cfg, seed, device, epoch_fn=epoch_tick)
    params = {
        "task": task,
        "seed": seed,
        "arch": arch,
        "rule_name": rule_name,
        "device": str(device),
        **rule.params(),
        **asdict(cfg),
    }
    return {"summary": summarize(res), "history": res.history, "params": params}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", choices=[*TASKS, "all"], default="all")
    p.add_argument(
        "--rule",
        choices=[*RULE_NAMES, "phase", "all"],
        default="all",
        help="'phase' = as 4 variantes; 'all' = baselines + variantes",
    )
    p.add_argument("--activation", default="tanh", choices=["tanh", "relu"])
    add_run_args(p)
    add_phase_args(p)
    args = p.parse_args(argv)

    tasks = list(TASKS) if args.task == "all" else [args.task]
    rules = {"all": RULE_NAMES, "phase": PHASE_RULES}.get(args.rule, [args.rule])
    device = torch.device(args.device)
    if not args.no_mlflow:
        setup_mlflow("stage0")

    combos = [(t, r, s) for t in tasks for r in rules for s in args.seeds]
    total = sum(train_overrides(args).get("epochs", TASKS[t]["train"].epochs) for t, _, _ in combos)
    outs = run_parallel(run_one, combos, args, device, total_epochs=total)
    results = {}
    for (t, r, s), out in zip(combos, outs):
        results[(t, r, s)] = out["summary"]
        if not args.no_mlflow:
            log_mlflow(out, f"{t}-{r}-s{s}")

    passed = {}
    for task in tasks:
        gate = TASKS[task]["gate"]
        print(f"\n== {task} (portão: teste >= {100 * gate:.0f}%) ==")
        print(f"{'regra':<10} {'teste final (%)':>17} {'melhor (%)':>17}  cos(Δ,∇) por camada")
        for rule_name in rules:
            rows = [results[(task, rule_name, s)] for s in args.seeds]
            finals = [r["test_acc"] for r in rows]
            ok = min(finals) >= gate
            passed[(task, rule_name)] = ok
            print(
                f"{rule_name:<10} {fmt_pct(finals):>17} "
                f"{fmt_pct([r['best_test_acc'] for r in rows]):>17}  {fmt_cos(rows)}  "
                f"{'PASSA' if ok else ''}"
            )

    for rule_name in rules:
        if rule_name != "readout" and all(passed.get((t, rule_name), False) for t in tasks):
            print(f"\nportão da etapa 0 (todas as seeds): {rule_name} passa")


if __name__ == "__main__":
    main()
