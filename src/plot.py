"""Automated visualisation - reads results/metrics.csv and writes figures/*.png.

    i    exec_time_vs_p.png    Execution time T_P vs p, one line per n
    ii   speedup_vs_p.png      Speedup vs p, with the ideal linear speedup (dashed)

Run on its own:  python src/plot.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # file output only, no display needed
import matplotlib.pyplot as plt           # noqa: E402
import pandas as pd                       # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Light-mode palette: categorical slots 1-3 for the problem sizes, neutral
# inks for text/axes, hairline grid.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
MARKERS = ["o", "s", "^"]
SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "legend.labelcolor": INK,
    "savefig.dpi": 150,
    "savefig.facecolor": SURFACE,
})


def n_label(n: int) -> str:
    """10**8 -> 'n = 10⁸' (falls back to a comma-separated number)."""
    exp = len(str(n)) - 1
    if n == 10 ** exp:
        return f"n = 10{str(exp).translate(SUPERSCRIPT)}"
    return f"n = {n:,}"


def _series(ax, df: pd.DataFrame, column: str) -> None:
    for i, (n, g) in enumerate(df.groupby("n")):
        g = g.sort_values("p")
        ax.plot(g.p, g[column], color=SERIES[i % len(SERIES)], marker=MARKERS[i % len(MARKERS)],
                linewidth=2, markersize=5, label=n_label(int(n)), zorder=3)


def _p_axis(ax, procs) -> None:
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(procs))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(p) for p in procs])
    ax.set_xlabel("Number of worker processes p (processes)")


def plot_exec_time(ax, df):
    _series(ax, df, "T_P")
    _p_axis(ax, sorted(df.p.unique()))
    ax.set_yscale("log")
    ax.set_ylabel("Parallel execution time T_P (s, log scale)")
    ax.set_title("Execution time vs. p")
    ax.legend(title="Problem size", title_fontsize=9, loc="upper right")


def plot_speedup(ax, df):
    procs = sorted(df.p.unique())
    ax.plot(procs, procs, linestyle="--", color=MUTED, linewidth=1.5,
            label="Ideal linear speedup (S = p)", zorder=2)
    _series(ax, df, "speedup")
    ax.set_xscale("linear")
    ax.set_xticks(procs)
    ax.set_xlabel("Number of worker processes p (processes)")
    ax.set_xlim(0.5, max(procs) + 0.5)
    ax.set_ylim(0, max(procs) + 0.5)
    ax.set_ylabel("Speedup S = T_S / T_P (x)")
    ax.set_title("Speedup vs. p")
    ax.legend(loc="upper left")


PLOTS = [
    ("exec_time_vs_p.png", plot_exec_time),
    ("speedup_vs_p.png", plot_speedup),
]


def main(metrics_path: Path | None = None, figures_dir: Path | None = None) -> list[Path]:
    metrics_path = Path(metrics_path or ROOT / "results" / "metrics.csv")
    figures_dir = Path(figures_dir or ROOT / "figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metrics_path)
    written = []

    for filename, draw in PLOTS:                       # plots i - ii
        fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
        draw(ax, df)
        out = figures_dir / filename
        fig.savefig(out)
        plt.close(fig)
        written.append(out)

    for path in written:
        print(f"  -> {path}")
    return written


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*(Path(a) for a in args[:2]))
