"""Loop de treino compartilhado por todas as regras."""

import math
import time
from dataclasses import dataclass, field

import torch
from torch import nn

from metrok.data.toy import Split, batches
from metrok.metrics import accuracy, gradient_alignment
from metrok.rules.base import LearningRule
from metrok.seeding import STREAM_DATA, make_generator


@dataclass
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    optimizer: str = "adam"
    align_every: int = 0  # 0 = nunca
    log_every: int = 1
    weight_decay: float = 0.0
    schedule: str = "const"  # "cos": passo decai em cosseno até 0, por lote


@dataclass
class TrainResult:
    history: list[dict] = field(default_factory=list)

    @property
    def final(self) -> dict:
        return self.history[-1] if self.history else {}

    def best(self, key: str) -> float:
        return max(h[key] for h in self.history if key in h)


def make_optimizer(name: str, params, lr: float, wd: float = 0.0) -> torch.optim.Optimizer:
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd)
    if name == "momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(name)


def train(
    model: nn.Module,
    rule: LearningRule,
    train_split: Split,
    test_split: Split,
    cfg: TrainConfig,
    seed: int,
    device: torch.device,
    log_fn=None,
    epoch_fn=None,
    train_eval: Split | None = None,
) -> TrainResult:
    """`log_fn(metrics: dict, step: int)` é chamado a cada `log_every` épocas;
    `epoch_fn()` ao fim de toda época (barra de progresso)."""
    model.to(device)
    rule.setup(model, seed, device)
    opt = make_optimizer(cfg.optimizer, model.parameters(), cfg.lr, cfg.weight_decay)
    sched = None
    if cfg.schedule == "cos":
        total = cfg.epochs * math.ceil(len(train_split) / cfg.batch_size)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, total) / total))
        )
    data_gen = make_generator(seed, STREAM_DATA)
    train_split, test_split = train_split.to(device), test_split.to(device)
    align_batch = (
        train_split.prep(train_split.x[: cfg.batch_size]),
        train_split.y[: cfg.batch_size],
    )
    cuda = device.type == "cuda"
    result = TrainResult()

    for epoch in range(1, cfg.epochs + 1):
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            # O que já está alocado (dados, pesos, estado do otimizador) não depende da regra.
            mem_base = torch.cuda.memory_allocated(device)
        t0 = time.perf_counter()
        # Acumula na própria GPU: um .item() por passo obrigaria a CPU a esperar a GPU a cada
        # lote. Só sincroniza no fim da época.
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        count = 0
        extras_sum: dict[str, torch.Tensor] = {}
        n_steps = 0
        model.train()
        for x, y in batches(train_split, cfg.batch_size, data_gen):
            opt.zero_grad(set_to_none=True)
            stats = rule.compute_grads(model, x, y)
            opt.step()
            if sched is not None:
                sched.step()
            loss_sum += stats.loss * len(y)
            correct += (stats.logits.argmax(1) == y).sum()
            count += len(y)
            for k, v in stats.extras.items():
                extras_sum[k] = extras_sum[k] + v if k in extras_sum else v.clone()
            n_steps += 1
        loss_sum, correct = loss_sum.item(), correct.item()
        extras_sum = {k: v.item() for k, v in extras_sum.items()}
        if cuda:
            torch.cuda.synchronize()
            # Lido antes da avaliação, que roda o teste inteiro de uma vez e marcaria o pico.
            peak = torch.cuda.max_memory_allocated(device)
        epoch_time = time.perf_counter() - t0
        if epoch_fn is not None:
            epoch_fn()

        if epoch % cfg.log_every and epoch != cfg.epochs:
            continue
        model.eval()
        m = {
            "epoch": epoch,
            "train_loss": loss_sum / count,
            "train_acc": correct / count,
            "test_acc": accuracy(model, test_split),
            # treino sem aumento de dados (o train_acc acima é o dos lotes vistos no treino)
            **({"train_eval_acc": accuracy(model, train_eval)} if train_eval is not None else {}),
            "epoch_time_s": epoch_time,
        }
        if cuda:
            m["peak_mem_mb"] = peak / 2**20  # total, inclui o dataset na GPU
            # Memória de trabalho do passo (ativações, grafo, fases): é a que a regra muda.
            m["step_mem_mb"] = (peak - mem_base) / 2**20
        m.update({k: v / n_steps for k, v in extras_sum.items()})
        if hasattr(rule, "alignment"):
            m.update(rule.alignment(model))
        if cfg.align_every and (epoch % cfg.align_every == 0 or epoch == cfg.epochs):
            model.train()  # BatchNorm com as estatísticas do lote, como no treino
            m.update(gradient_alignment(model, rule, *align_batch))
            model.eval()
        result.history.append(m)
        if log_fn is not None:
            log_fn(m, epoch)
    return result
