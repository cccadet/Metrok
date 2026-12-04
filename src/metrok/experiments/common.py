"""Peças compartilhadas pelos CLIs das etapas: execução em paralelo, MLflow e tabela."""

import argparse
import multiprocessing as mp
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from queue import Empty

import torch

from metrok.rules import DFA, Backprop, PhaseDissonance
from metrok.rules.control import ReadoutOnly
from metrok.rules.phase import VARIANTS

BASE_RULES = ["readout", "backprop", "dfa"]
PHASE_RULES = [f"phase-{v}" for v in VARIANTS]


def add_phase_args(p) -> None:
    p.add_argument("--K", type=float, default=0.05)
    p.add_argument("--T", type=int, default=2)
    p.add_argument("--tau", type=float, default=1e-4, help="τ absoluto (modo fixed)")
    p.add_argument("--tau-mode", choices=["fixed", "percentile"], default="percentile")
    p.add_argument(
        "--tau-pct",
        type=float,
        default=50.0,
        help="modo percentile: atualiza os (100 - pct)%% mais dissonantes da camada",
    )
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument(
        "--span",
        type=float,
        default=1.0,
        help="fases em [0, span·π] (1 = plano; < 1 evita que cos(θ_k − θ_i) troque de sinal)",
    )
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument(
        "--mobility",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="drive da fase × f'(z) do neurônio (fora do plano)",
    )
    p.add_argument(
        "--no-down-coupling",
        action="store_true",
        help="acopla só com a camada de cima (fora do plano)",
    )
    p.add_argument(
        "--use-derivative",
        action="store_true",
        help="multiplica sin(Δθ) por f'(z) nos escondidos (fora do plano)",
    )


def add_run_args(p) -> None:
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="padrão: cuda quando disponível",
    )
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--optimizer", choices=["adam", "sgd", "momentum"])
    p.add_argument("--align-every", type=int, help="épocas entre medidas de cos(Δ, ∇)")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="processos em paralelo (0 = automático: 6 na GPU, nº de núcleos na CPU)",
    )


def build_rule(name: str, args, phase_layers: int | None = None):
    """name: readout | backprop | dfa | phase-V1..V4. `phase_layers` = quantas camadas
    escondidas (a partir do topo) usam a regra de fase; None = todas (Total)."""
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
        tau_mode=args.tau_mode,
        tau_pct=args.tau_pct,
        span=args.span,
        mobility=args.mobility,
        down_coupling=not args.no_down_coupling,
        phase_layers=phase_layers,
    )


def train_overrides(args) -> dict:
    out = {}
    for key in ("epochs", "lr", "batch_size", "optimizer", "align_every"):
        val = getattr(args, key, None)
        if val is not None:
            out[key] = val
    return out


# Progresso: cada processo manda 1 por época terminada; o processo principal desenha a barra.
_PROGRESS_QUEUE = None
_PROGRESS_LOCAL = None


def _init_worker(queue) -> None:
    global _PROGRESS_QUEUE
    _PROGRESS_QUEUE = queue


def epoch_tick() -> None:
    """Chamado pelo `train` ao fim de cada época (via `epoch_fn`)."""
    if _PROGRESS_QUEUE is not None:
        _PROGRESS_QUEUE.put(1)
    elif _PROGRESS_LOCAL is not None:
        _PROGRESS_LOCAL.update(1)


def run_parallel(
    fn, combos: list[tuple], args, device: torch.device, total_epochs: int | None = None
) -> list[dict]:
    """Chama fn(*combo, args, device_str) para cada combo, em processos separados, com uma
    barra de progresso em épocas somadas de todas as rodadas (`total_epochs`)."""
    global _PROGRESS_LOCAL
    from tqdm import tqdm

    jobs = args.jobs or (6 if device.type == "cuda" else os.cpu_count() or 1)
    jobs = max(1, min(jobs, len(combos)))
    print(
        f"device={device}  seeds={args.seeds}  rodadas={len(combos)}  processos={jobs}", flush=True
    )
    t0 = time.perf_counter()
    bar = tqdm(total=total_epochs, unit="ép", desc="treino", dynamic_ncols=True, smoothing=0.05)
    try:
        if jobs == 1:
            _PROGRESS_LOCAL = bar
            outs = [fn(*c, args, str(device)) for c in combos]
        else:
            # spawn: CUDA não funciona em processos criados por fork.
            ctx = mp.get_context("spawn")
            queue = ctx.Queue()
            with ProcessPoolExecutor(
                jobs, mp_context=ctx, initializer=_init_worker, initargs=(queue,)
            ) as pool:
                futs = [pool.submit(fn, *c, args, str(device)) for c in combos]
                done_runs = 0
                while done_runs < len(futs):
                    try:
                        bar.update(queue.get(timeout=0.5))
                    except Empty:
                        pass
                    now_done = sum(f.done() for f in futs)
                    if now_done != done_runs:
                        done_runs = now_done
                        bar.set_postfix_str(f"rodadas {done_runs}/{len(futs)}")
                while not queue.empty():
                    bar.update(queue.get())
                outs = [f.result() for f in futs]
    finally:
        _PROGRESS_LOCAL = None
        bar.close()
    print(f"tempo total: {time.perf_counter() - t0:.1f} s", flush=True)
    return outs


def setup_mlflow(experiment: str) -> None:
    import mlflow

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(experiment)


def log_mlflow(out: dict, run_name: str) -> None:
    import mlflow

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(out["params"])
        for m in out["history"]:
            mlflow.log_metrics({k.replace("/", "_"): v for k, v in m.items()}, step=m["epoch"])


def fmt_pct(vals: list[float]) -> str:
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{100 * mean:6.2f} ± {100 * sd:4.2f}"


def fmt_cos(rows: list[dict]) -> str:
    keys = sorted(k for k in rows[0] if k.startswith("grad_cos"))
    return "  ".join(
        f"{k.split('/')[-1].replace('layers.', 'L')}={statistics.fmean(r[k] for r in rows):+.2f}"
        for k in keys
    )


def summarize(res, extra_prefixes=("grad_cos", "dissonance", "updated")) -> dict:
    final = res.final
    return {
        "test_acc": final["test_acc"],
        "best_test_acc": res.best("test_acc"),
        "train_acc": final["train_acc"],
        **{
            k: v
            for k, v in final.items()
            if k.startswith(("epoch_time_s", "peak_mem_mb", "step_mem_mb"))
        },
        **{k: v for k, v in final.items() if k.startswith(extra_prefixes)},
    }
