"""GPT pequeno no TinyShakespeare (caracteres), com a receita do nanoGPT (shakespeare_char).

Referência publicada do nanoGPT para esta configuração: perda de validação 1.4697.
6 camadas, 6 cabeças, d = 384, contexto 256, lote 64, dropout 0.2, AdamW (lr 1e-3, β2 0.99,
weight decay 0.1 nas matrizes), aquecimento de 100 iterações e cosseno até 1e-4 em 5000,
recorte do gradiente em 1.0. fp32 (o nanoGPT usa bf16/fp16; a RTX 2060 não tem bf16).

Regras (só muda a volta das camadas densas dos blocos):

    backprop      autograd do PyTorch
    exact         volta manual, sem grafo, com Wᵀ completo (confere o motor manual)
    blocks-exact  volta manual em blocos de W (um bloco por cabeça, G = 6)
    satellites    volta manual em blocos de B, aprendidos por sincronia

Exemplos:
    uv run python -m metrok.experiments.gpt --bench 30
    uv run python -m metrok.experiments.gpt --rule backprop satellites --seeds 0
"""

import argparse
import math
import time

import torch
import torch.nn.functional as F

from metrok.data.shakespeare import get_batch, load
from metrok.experiments.common import setup_mlflow
from metrok.models.gpt import GPT, GPTConfig, init_gpt_
from metrok.rules.base import LearningRule, StepStats
from metrok.rules.linear_blocks import MODES, LinearBlockFeedback
from metrok.seeding import STREAM_DATA, load_shared_init, make_generator, seed_everything

RULES = ["backprop", *MODES]
STREAM_DROP = 7_000
STREAM_EVAL = 8_000


class GPTBackprop(LearningRule):
    name = "backprop"

    def compute_grads(self, model, x, y):
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        return StepStats(loss=loss.detach(), logits=logits.detach())


def build_rule(name, args):
    if name == "backprop":
        return GPTBackprop()
    return LinearBlockFeedback(
        name,
        groups=args.groups,
        sync_every=args.sync_every,
        lam=args.lam,
        sigma=args.sigma,
        sync_tokens=args.sync_tokens,
        shuffle=args.shuffle,
    )


def lr_at(it, args):
    if it < args.warmup:
        return args.lr * (it + 1) / (args.warmup + 1)
    r = (it - args.warmup) / max(1, args.iters - args.warmup)
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * min(r, 1.0))) * (args.lr - args.min_lr)


def make_model(seed, vocab, device):
    seed_everything(seed)
    model = GPT(GPTConfig(vocab_size=vocab))
    load_shared_init(model, "shakespeare_char_gpt6x384", seed, init_fn=init_gpt_)
    model.to(device)
    model.drop_gen = make_generator(seed, STREAM_DROP, device)
    return model


def make_opt(model, args):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.99))


@torch.no_grad()
def estimate_loss(model, data, n_iters, args, seed):
    model.eval()
    g = make_generator(seed, STREAM_EVAL, data.device)  # os mesmos lotes em toda avaliação
    tot = 0.0
    for _ in range(n_iters):
        x, y = get_batch(data, args.batch_size, args.block, g)
        logits = model(x)
        tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
    model.train()
    return tot / n_iters


def train_one(name, seed, args, device, train_data, val_data, vocab):
    model = make_model(seed, vocab, device)
    rule = build_rule(name, args)
    rule.setup(model, seed, device)
    opt = make_opt(model, args)
    g = make_generator(seed, STREAM_DATA, device)
    history, t_train, peak, base = [], 0.0, 0, 0
    model.train()
    stop = args.stop_at or args.iters  # para antes, com o mesmo cronograma de passo
    for it in range(stop + 1):
        if it % args.eval_every == 0 or it == stop:
            n = args.eval_iters if it == stop else args.eval_iters_mid
            m = {
                "iter": it,
                "train_loss": estimate_loss(model, train_data, n, args, seed),
                "val_loss": estimate_loss(model, val_data, n, args, seed + 1),
                "train_time_s": t_train,
            }
            if hasattr(rule, "alignment"):
                m.update(rule.alignment(model))
            history.append(m)
            sat = [v for k, v in m.items() if k.startswith("sat_cos")]
            extra = f"  cos(B, W) {min(sat):.2f}–{max(sat):.2f}" if sat else ""
            print(
                f"  [{rule.name} s{seed}] iter {it}: treino {m['train_loss']:.4f}  "
                f"validação {m['val_loss']:.4f}  {t_train:.0f} s{extra}",
                flush=True,
            )
            if it == stop:
                break
        if it == 10:  # memória e tempo medidos depois do aquecimento dos kernels
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
        for group in opt.param_groups:
            group["lr"] = lr_at(it, args)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        x, y = get_batch(train_data, args.batch_size, args.block, g)
        opt.zero_grad(set_to_none=True)
        rule.compute_grads(model, x, y)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize(device)
        t_train += time.perf_counter() - t0
    peak = (torch.cuda.max_memory_allocated(device) - base) / 2**20
    return {"history": history, "step_mem_mb": peak, "ms_per_iter": 1000 * t_train / stop}


def bench(args, device, train_data, vocab):
    print(f"{'regra':<14} {'ms/iter':>8} {'passo MB':>9}")
    for name in args.rule:
        model = make_model(0, vocab, device)
        rule = build_rule(name, args)
        rule.setup(model, 0, device)
        opt = make_opt(model, args)
        g = make_generator(0, STREAM_DATA, device)
        model.train()

        def step(model=model, rule=rule, opt=opt, g=g):
            x, y = get_batch(train_data, args.batch_size, args.block, g)
            opt.zero_grad(set_to_none=True)
            rule.compute_grads(model, x, y)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
        print(f"{name:<14} {ms:8.1f} {mem:9.0f}", flush=True)
        del model, opt, rule
        torch.cuda.empty_cache()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--rule", nargs="+", choices=RULES, default=["backprop", "blocks-exact", "satellites"])  # fmt: skip
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--stop-at", type=int, default=0, help="para nesta iteração (0 = no fim)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=200, help="lotes na avaliação final")
    p.add_argument("--eval-iters-mid", type=int, default=40, help="lotes nas intermediárias")
    p.add_argument("--groups", type=int, default=6, help="blocos (6 = um por cabeça)")
    p.add_argument("--shuffle", action="store_true", help="blocos fixos com grupos sorteados")
    p.add_argument("--sync-every", type=int, default=10)
    p.add_argument("--sync-tokens", type=int, default=4096)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--bench", type=int, default=0, help="só mede N iterações por regra")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-mlflow", action="store_true")
    args = p.parse_args(argv)
    device = torch.device(args.device)
    train_data, val_data, vocab = load()
    train_data, val_data = train_data.to(device), val_data.to(device)
    if args.bench:
        bench(args, device, train_data, vocab)
        return
    if not args.no_mlflow:
        setup_mlflow("gpt_shakespeare_char")
    results = {}
    for seed in args.seeds:
        for name in args.rule:
            out = train_one(name, seed, args, device, train_data, val_data, vocab)
            if args.shuffle and name != "backprop":
                name = f"{name}-shuffled"
            results.setdefault(name, []).append(out)
            if not args.no_mlflow:
                import mlflow

                with mlflow.start_run(run_name=f"gpt-{name}-s{seed}"):
                    mlflow.log_params({**vars(args), "rule": name, "seed": seed})
                    for m in out["history"]:
                        mlflow.log_metrics(
                            {k.replace("/", "_"): v for k, v in m.items() if k != "iter"},
                            step=m["iter"],
                        )
                    mlflow.log_metrics(
                        {"step_mem_mb": out["step_mem_mb"], "ms_per_iter": out["ms_per_iter"]}
                    )
    print(f"\n== GPT 6×384, TinyShakespeare (caracteres), {args.iters} iterações ==")
    print("referência do nanoGPT: validação 1.4697")
    print(f"{'regra':<14} {'validação':>10} {'melhor':>8} {'treino':>8} {'ms/iter':>8} {'MB':>6}")
    for name, outs in results.items():
        for o in outs:
            h = o["history"]
            best = min(m["val_loss"] for m in h)
            print(
                f"{name:<14} {h[-1]['val_loss']:10.4f} {best:8.4f} {h[-1]['train_loss']:8.4f} "
                f"{o['ms_per_iter']:8.1f} {o['step_mem_mb']:6.0f}"
            )


if __name__ == "__main__":
    main()
