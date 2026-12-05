"""Gráfico de acurácia de teste e tempo por época de cada regra, lido do MLflow.

Para cada (regra, ablação, seed) usa a rodada mais recente com o número de épocas pedido.

    uv run python -m metrok.experiments.plot --stage stage2 --epochs 10
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow

GRAY = "#8a8a8a"
COLORS = {
    "readout": "#c4c4c4",
    "backprop": "#4d4d4d",
    "dfa": GRAY,
    "phase-V1": "#257de0",
    "phase-V2": "#f47230",
    "phase-V3": "#00b894",
    "phase-V4": "#f2a600",
}
ORDER = list(COLORS)
ABL_ORDER = {"-": 0, "H1": 1, "H2": 2, "total": 3}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(stage: str, epochs: int):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    df = mlflow.search_runs(experiment_names=[stage])
    df = df[df["params.epochs"] == str(epochs)].sort_values("start_time")
    df = df.drop_duplicates(["params.rule_name", "params.ablation", "params.seed"], keep="last")
    g = df.groupby(["params.rule_name", "params.ablation"])
    rows = []
    for (rule, abl), d in g:
        rows.append(
            {
                "rule": rule,
                "abl": abl,
                "n": len(d),
                "acc": 100 * d["metrics.test_acc"].mean(),
                "acc_sd": 100 * d["metrics.test_acc"].std() if len(d) > 1 else 0.0,
                "time": d["metrics.epoch_time_s"].mean(),
            }
        )
    rows.sort(key=lambda r: (ORDER.index(r["rule"]), ABL_ORDER.get(r["abl"], 9)))
    return rows


def label(r) -> str:
    name = r["rule"].removeprefix("phase-")
    return name if r["abl"] == "-" else f"{name} {r['abl']}"


def plot(rows, title: str, note: str, out: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "text.color": TEXT})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 0.42 * len(rows) + 1.8), sharey=True)
    y = list(range(len(rows)))
    colors = [COLORS.get(r["rule"], GRAY) for r in rows]
    hatches = ["//" if r["abl"] == "H1" else ("\\\\" if r["abl"] == "H2" else "") for r in rows]

    def bars(ax, vals, err=None):
        bs = ax.barh(
            y,
            vals,
            color=colors,
            height=0.7,
            edgecolor="white",
            linewidth=2,
            xerr=err,
            error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2},
        )
        for b, h in zip(bs, hatches):
            b.set_hatch(h)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT2, length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        return bs

    accs = [r["acc"] for r in rows]
    bars(ax1, accs, [r["acc_sd"] for r in rows] if any(r["n"] > 1 for r in rows) else None)
    lo = max(0, min(accs) - 8)
    ax1.set_xlim(lo, min(100, max(accs) + 4))
    for i, r in enumerate(rows):
        sd = f" ± {r['acc_sd']:.2f}" if r["n"] > 1 else ""
        ax1.text(
            r["acc"] + r["acc_sd"] + 0.3,
            i,
            f"{r['acc']:.2f}{sd}",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    ax1.set_title("Acurácia de teste (%)", loc="left", color=TEXT)
    ax1.set_yticks(y, [label(r) for r in rows], color=TEXT)
    ax1.invert_yaxis()

    times = [r["time"] for r in rows]
    bars(ax2, times)
    ax2.set_xlim(0, max(times) * 1.15)
    for i, t in enumerate(times):
        ax2.text(t + max(times) * 0.01, i, f"{t:.1f} s", va="center", color=TEXT, fontsize=9)
    ax2.set_title("Tempo por época (s)", loc="left", color=TEXT)

    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.01, note, ha="left", va="bottom", fontsize=8.5, color=TEXT2, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="stage2")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--title", default=None)
    p.add_argument("--note", default="")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    rows = load(a.stage, a.epochs)
    n = max(r["n"] for r in rows)
    title = a.title or f"{a.stage}: {a.epochs} épocas, {n} seed(s)"
    plot(rows, title, a.note, Path(a.out or f"reports/{a.stage}_e{a.epochs}.png"))


if __name__ == "__main__":
    main()
