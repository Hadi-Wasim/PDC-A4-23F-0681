"""Metrics engine - turns results/raw_timings.csv into results/metrics.csv.

For every (n, p) pair, with T_S = median serial time and T_P = median parallel
time over the repeated runs:

    Speedup                    S   = T_S / T_P
    Efficiency                 E   = S / p
    Cost                       C   = p * T_P
    Total overhead             T_o = p * T_P - T_S
    Serial fraction (Amdahl /
    Karp-Flatt metric)         f   = (1/S - 1/p) / (1 - 1/p)      (undefined for p = 1)

Run on its own:  python src/metrics.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SERIAL, PARALLEL = "pi_serial", "pi_parallel"


# --------------------------------------------------------------------------
# The five metric functions (work on scalars and on NumPy/pandas arrays)
# --------------------------------------------------------------------------
def speedup(t_s, t_p):
    """S = T_S / T_P - how many times faster than the best serial program."""
    return t_s / t_p


def efficiency(s, p):
    """E = S / p - fraction of the p workers' time spent on useful work."""
    return s / p


def cost(p, t_p):
    """C = p * T_P - total processor-time consumed by the parallel run."""
    return p * t_p


def total_overhead(p, t_p, t_s):
    """T_o = p * T_P - T_S - processor-time spent on anything but useful work."""
    return p * t_p - t_s


def serial_fraction(s, p):
    """f = (1/S - 1/p) / (1 - 1/p) - experimentally determined serial fraction
    (Karp-Flatt metric, from Amdahl's law). Undefined (NaN) for p = 1."""
    s = np.asarray(s, dtype=float)
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)
    f = np.where(p > 1, f, np.nan)
    return f.item() if f.ndim == 0 else f


# --------------------------------------------------------------------------
# Loading and computing
# --------------------------------------------------------------------------
def load_raw(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    expected = {"workload", "n", "p", "run", "time_sec"}
    missing = expected - set(raw.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return raw


def compute_metrics(raw: pd.DataFrame) -> pd.DataFrame:
    """Median times per (n, p) -> one row of metrics per (n, p)."""
    t_s = (raw[raw.workload == SERIAL].groupby("n")["time_sec"].median().rename("T_S"))
    par = raw[raw.workload == PARALLEL]
    if t_s.empty or par.empty:
        raise ValueError("raw timings need both pi_serial and pi_parallel rows")
    t_p = par.groupby(["n", "p"])["time_sec"].median().rename("T_P").reset_index()

    df = t_p.merge(t_s.reset_index(), on="n", how="inner")
    df["speedup"] = speedup(df.T_S, df.T_P)
    df["efficiency"] = efficiency(df.speedup, df.p)
    df["cost"] = cost(df.p, df.T_P)
    df["overhead"] = total_overhead(df.p, df.T_P, df.T_S)
    df["serial_fraction"] = serial_fraction(df.speedup.to_numpy(), df.p.to_numpy())
    cols = ["n", "p", "T_S", "T_P", "speedup", "efficiency", "cost", "overhead", "serial_fraction"]
    return df[cols].sort_values(["n", "p"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Terminal output
# --------------------------------------------------------------------------
def format_table(df: pd.DataFrame) -> str:
    header = (f"{'n':>13} {'p':>3} {'T_S (s)':>10} {'T_P (s)':>10} {'Speedup':>8} "
              f"{'Effic.':>7} {'Cost (s)':>10} {'T_o (s)':>10} {'f (serial)':>10}")
    rule = "-" * len(header)
    lines = [rule, header, rule]
    prev_n = None
    for r in df.itertuples(index=False):
        if prev_n is not None and r.n != prev_n:
            lines.append("")
        prev_n = r.n
        f = "-" if math.isnan(r.serial_fraction) else f"{r.serial_fraction:.4f}"
        lines.append(f"{r.n:>13,} {r.p:>3d} {r.T_S:>10.4f} {r.T_P:>10.4f} {r.speedup:>8.3f} "
                     f"{r.efficiency:>7.3f} {r.cost:>10.4f} {r.overhead:>10.4f} {f:>10}")
    lines.append(rule)
    return "\n".join(lines)


def to_markdown(df: pd.DataFrame) -> str:
    """Same table as Markdown (used for the README)."""
    out = ["| n | p | T_S (s) | T_P (s) | Speedup | Efficiency | Cost (s) | T_o (s) | f (serial) |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in df.itertuples(index=False):
        f = "–" if math.isnan(r.serial_fraction) else f"{r.serial_fraction:.4f}"
        out.append(f"| {r.n:,} | {r.p} | {r.T_S:.4f} | {r.T_P:.4f} | {r.speedup:.3f} | "
                   f"{r.efficiency:.3f} | {r.cost:.4f} | {r.overhead:.4f} | {f} |")
    return "\n".join(out)


# --------------------------------------------------------------------------
def main(raw_path: Path | None = None, out_path: Path | None = None) -> pd.DataFrame:
    raw_path = Path(raw_path or ROOT / "results" / "raw_timings.csv")
    out_path = Path(out_path or ROOT / "results" / "metrics.csv")

    raw = load_raw(raw_path)
    df = compute_metrics(raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, float_format="%.6g", lineterminator="\n")

    runs = int(raw.groupby(["workload", "n", "p"]).size().min())
    print(f"Parallel performance metrics - Monte-Carlo pi (median of {runs} runs per point)")
    print(format_table(df))
    print(f"  -> wrote {len(df)} (n, p) rows to {out_path}")

    return df


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*(Path(a) for a in args[:2]))
