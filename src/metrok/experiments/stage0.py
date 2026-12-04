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
import statistics
from dataclasses import asdict

import torch

from metrok.data.toy import make_spirals, make_xor
from metrok.models.mlp import MLP
from metrok.rules import DFA, Backprop, PhaseDissonance
from metrok.rules.control import ReadoutOnly
from metrok.rules.phase import VARIANTS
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

RULE_NAMES = ["readout", "backprop", "dfa"] + [f"phase-{v}" for v in VARIANTS]


def build_rule(name: str, args) -> object:
    if name == "backprop":
        return Backprop()
    if name == "dfa":
        return DFA()
    if name == "readout":
        return ReadoutOnly()
    variant = name.split("-")[1]
    return PhaseDissonance(
        variant=variant,
        K=args.K,
        T=args.T,
        tau=args.tau,
        beta=args.beta,
        sigma=args.sigma,
        use_derivative=args.use_derivative,
    )


def run_one(task: str, rule_name: str, seed: int, args, device, mlflow_on: bool) -> dict:
    spec = TASKS[task]
    data = spec["data"]()
    cfg = TrainConfig(**{**asdict(spec["train"]), **_overrides(args)})
    seed_everything(seed)
    sizes = [data.train.x.shape[1], *spec["hidden"], data.n_classes]
    model = MLP(sizes, activation=args.activation)
    arch = f"{task}_mlp{'-'.join(map(str, sizes))}_{args.activation}"
    load_shared_init(model, arch, seed)
    rule = build_rule(rule_name, args)

    log_fn = None
    if mlflow_on:
        import mlflow

        mlflow.start_run(run_name=f"{task}-{rule_name}-s{seed}")
        mlflow.log_params(
            {
                "task": task,
                "seed": seed,
                "arch": arch,
                "rule_name": rule_name,
                **rule.params(),
                **asdict(cfg),
            }
        )

        def log_fn(m, step):
            mlflow.log_metrics({k.replace("/", "_"): v for k, v in m.items()}, step=step)

    try:
        res = train(model, rule, data.train, data.test, cfg, seed, device, log_fn=log_fn)
    finally:
        if mlflow_on:
            mlflow.end_run()
    final = res.final
    return {
        "test_acc": final["test_acc"],
        "best_test_acc": res.best("test_acc"),
        "train_acc": final["train_acc"],
        **{k: v for k, v in final.items() if k.startswith(("grad_cos", "dissonance", "updated"))},
    }


def _overrides(args) -> dict:
    out = {}
    for key in ("epochs", "lr", "batch_size", "optimizer"):
        val = getattr(args, key)
        if val is not None:
            out[key] = val
    return out


def _fmt(vals: list[float]) -> str:
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{100 * mean:6.2f} ± {100 * sd:4.2f}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", choices=[*TASKS, "all"], default="all")
    p.add_argument(
        "--rule",
        choices=[*RULE_NAMES, "phase", "all"],
        default="all",
        help="'phase' = as 4 variantes; 'all' = baselines + variantes",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--activation", default="tanh", choices=["tanh", "relu"])
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--optimizer", choices=["adam", "sgd", "momentum"])
    p.add_argument("--K", type=float, default=0.05)
    p.add_argument("--T", type=int, default=2)
    p.add_argument("--tau", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument(
        "--use-derivative",
        action="store_true",
        help="multiplica sin(Δθ) por f'(z) nos escondidos (fora do plano)",
    )
    p.add_argument("--no-mlflow", action="store_true")
    args = p.parse_args(argv)

    tasks = list(TASKS) if args.task == "all" else [args.task]
    if args.rule == "all":
        rules = RULE_NAMES
    elif args.rule == "phase":
        rules = [r for r in RULE_NAMES if r.startswith("phase")]
    else:
        rules = [args.rule]
    device = torch.device(args.device)

    mlflow_on = not args.no_mlflow
    if mlflow_on:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("stage0")

    print(f"device={device}  seeds={args.seeds}")
    passed = {}
    for task in tasks:
        gate = TASKS[task]["gate"]
        print(f"\n== {task} (portão: teste >= {100 * gate:.0f}%) ==")
        print(f"{'regra':<10} {'teste final (%)':>17} {'melhor (%)':>17}  cos(Δ,∇) por camada")
        for rule_name in rules:
            rows = [run_one(task, rule_name, s, args, device, mlflow_on) for s in args.seeds]
            finals = [r["test_acc"] for r in rows]
            bests = [r["best_test_acc"] for r in rows]
            cos_keys = sorted(k for k in rows[0] if k.startswith("grad_cos"))
            cos = "  ".join(
                f"{k.split('/')[-1].replace('layers.', 'L')}={statistics.fmean(r[k] for r in rows):+.2f}"
                for k in cos_keys
            )
            ok = min(finals) >= gate
            passed[(task, rule_name)] = ok
            mark = "PASSA" if ok else "     "
            print(f"{rule_name:<10} {_fmt(finals):>17} {_fmt(bests):>17}  {cos}  {mark}")

    for rule_name in rules:
        if rule_name != "readout" and all(passed.get((t, rule_name), False) for t in tasks):
            print(f"\nportão da etapa 0 (todas as seeds): {rule_name} passa")


if __name__ == "__main__":
    main()
