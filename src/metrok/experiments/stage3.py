"""Etapa 3: ResNet-18 no CIFAR-10, com aumento de dados (recortes e espelhamento).

Regras (só muda a volta das convoluções; ida, BatchNorm, atalhos e otimizador são os mesmos):

    backprop      autograd do PyTorch (o baseline de acurácia, tempo e memória)
    exact         volta manual, sem grafo, com Wᵀ completo (confere o motor manual)
    blocks-exact  volta manual em blocos de W (versão C da ablação)
    satellites    volta manual em blocos de B, aprendidos por sincronia

Receita padrão da ResNet no CIFAR: SGD com momentum 0.9, lr 0.1, weight decay 5e-4, passo em
cosseno, lote 128. γ e β do BatchNorm são o ganho e o limiar de cada neurônio, no mesmo otimizador.

Exemplos:
    uv run python -m metrok.experiments.stage3 --bench 50            # tempo e memória por passo
    uv run python -m metrok.experiments.stage3 --seeds 0 --epochs 50
"""

import argparse
import math
import time
from dataclasses import asdict

import torch

from metrok.data.cifar import augmented, make_cifar10
from metrok.data.toy import Split, batches
from metrok.experiments.common import (
    epoch_tick,
    fmt_pct,
    log_mlflow,
    run_parallel,
    setup_mlflow,
    summarize,
)
from metrok.models.resnet import ResNet18
from metrok.rules import Backprop
from metrok.rules.satellites import MODES, BlockFeedback
from metrok.seeding import (
    STREAM_AUGMENT,
    STREAM_DATA,
    load_shared_init,
    make_generator,
    seed_everything,
)
from metrok.train import TrainConfig, make_optimizer, train

RULES = ["backprop", *MODES]
TRAIN = TrainConfig(
    epochs=50,
    batch_size=128,
    lr=0.1,
    optimizer="momentum",
    weight_decay=5e-4,
    schedule="cos",
    align_every=10,
)


def build_rule(name: str, args):
    if name == "backprop":
        return Backprop()
    return BlockFeedback(
        name,
        groups=args.groups,
        sync_every=args.sync_every,
        lam=args.lam,
        sigma=args.sigma,
        impl=args.impl,
        sync_batch=args.sync_batch,
    )


def arch(width: int) -> str:
    return "cifar10_resnet18" if width == 1 else f"cifar10_resnet18x{width}"


def prepare(seed: int, device, width: int = 1):
    seed_everything(seed)
    model = ResNet18(widths=tuple(c * width for c in (64, 128, 256, 512)))
    load_shared_init(model, arch(width), seed)
    data = make_cifar10()
    train_split = data.train.to(device)
    test_split = data.test.to(device)
    train_eval = Split(train_split.x[:10_000], train_split.y[:10_000], train_split.transform)
    train_aug = augmented(train_split, make_generator(seed, STREAM_AUGMENT, device))
    return model.to(device), train_aug, test_split, train_eval


def run_one(rule_name: str, seed: int, args, device) -> dict:
    device = torch.device(device)
    model, train_aug, test_split, train_eval = prepare(seed, device, args.width)
    rule = build_rule(rule_name, args)
    cfg = TrainConfig(
        **{**asdict(TRAIN), "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size}
    )

    def log_fn(m, epoch):
        if epoch % 5 == 0 or epoch in (1, cfg.epochs):
            sat = [v for k, v in m.items() if k.startswith("sat_cos")]
            extra = f"  cos(B, W) {min(sat):.2f}–{max(sat):.2f}" if sat else ""
            print(
                f"  [{rule_name} s{seed}] época {epoch}: teste {100 * m['test_acc']:.2f}%  "
                f"treino {100 * m['train_eval_acc']:.2f}%  {m['epoch_time_s']:.1f} s/época  "
                f"passo {m.get('step_mem_mb', float('nan')):.0f} MB{extra}",
                flush=True,
            )

    res = train(
        model,
        rule,
        train_aug,
        test_split,
        cfg,
        seed,
        device,
        log_fn=log_fn,
        epoch_fn=epoch_tick,
        train_eval=train_eval,
    )
    params = {
        "task": "cifar10",
        "seed": seed,
        "arch": arch(args.width),
        "augment": True,
        "device": str(device),
        **rule.params(),
        **asdict(cfg),
    }
    summary = summarize(res, extra_prefixes=("grad_cos", "sat_cos"))
    summary["train_eval_acc"] = res.final["train_eval_acc"]
    return {"summary": summary, "history": res.history, "params": params}


def bench(args, device):
    """Tempo e pico de memória por passo (ida + volta + otimizador), sem treinar até o fim."""
    print(f"{'regra':<14} {'ms/passo':>9} {'passo MB':>9}")
    for name in args.rule:
        model, train_aug, _, _ = prepare(0, device, args.width)
        rule = build_rule(name, args)
        rule.setup(model, 0, device)
        opt = make_optimizer("momentum", model.parameters(), 0.01, 5e-4)
        it = batches(train_aug, args.batch_size, make_generator(0, STREAM_DATA))
        model.train()

        def step(it=it, rule=rule, opt=opt, model=model):
            x, y = next(it)
            opt.zero_grad(set_to_none=True)
            rule.compute_grads(model, x, y)
            opt.step()

        for _ in range(10):
            step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
        t0 = time.perf_counter()
        for _ in range(args.bench):
            step()
        torch.cuda.synchronize(device)
        ms = 1000 * (time.perf_counter() - t0) / args.bench
        mem = (torch.cuda.max_memory_allocated(device) - base) / 2**20
        print(f"{name:<14} {ms:9.1f} {mem:9.0f}", flush=True)
        del model, opt, rule
        torch.cuda.empty_cache()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--rule", nargs="+", choices=RULES, default=RULES)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=TRAIN.epochs)
    p.add_argument("--lr", type=float, default=TRAIN.lr)
    p.add_argument("--batch-size", type=int, default=TRAIN.batch_size)
    p.add_argument("--groups", type=int, default=8, help="escuta em G blocos (1/G)")
    p.add_argument("--width", type=int, default=1, help="canais × k (ResNet larga)")
    p.add_argument(
        "--impl", default="split", choices=["split", "grouped"], help="kernel da volta em blocos"
    )
    p.add_argument("--sync-batch", type=int, default=32, help="imagens de ruído na sincronia")
    p.add_argument("--sync-every", type=int, default=10)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--bench", type=int, default=0, help="só mede N passos por regra")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-mlflow", action="store_true")
    args = p.parse_args(argv)
    args.jobs = 1  # a GPU satura com um processo
    device = torch.device(args.device)
    make_cifar10()
    if args.bench:
        bench(args, device)
        return
    if not args.no_mlflow:
        setup_mlflow("stage3")
    combos = [(r, s) for s in args.seeds for r in args.rule]
    outs = run_parallel(run_one, combos, args, device, total_epochs=args.epochs * len(combos))
    rows = {}
    for (r, s), out in zip(combos, outs):
        rows.setdefault(r, []).append(out["summary"])
        if not args.no_mlflow:
            log_mlflow(out, f"resnet18-{r}-s{s}")
    print(f"\n== ResNet-18 ×{args.width} CIFAR-10, aumento de dados, {args.epochs} épocas ==")
    print(
        f"{'regra':<14} {'teste final (%)':>17} {'treino (%)':>17} {'s/época':>8} {'passo MB':>9}"
    )
    for r in args.rule:
        x = rows[r]
        t = sum(v["epoch_time_s"] for v in x) / len(x)
        mem = max(v.get("step_mem_mb", math.nan) for v in x)
        print(
            f"{r:<14} {fmt_pct([v['test_acc'] for v in x]):>17} "
            f"{fmt_pct([v['train_eval_acc'] for v in x]):>17} {t:8.1f} {mem:9.0f}"
        )


if __name__ == "__main__":
    main()
