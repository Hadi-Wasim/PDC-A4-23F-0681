"""Metrics engine - turns results/raw_timings.csv into results/metrics.csv.

For every (n, p) pair, with T_S = median serial time and T_P = median parallel
time over the repeated runs:

    Speedup                    S   = T_S / T_P
    Efficiency                 E   = S / p
    Cost                       C   = p * T_P
    Total overhead             T_o = p * T_P - T_S
    Serial fraction (Amdahl /
    Karp-Flatt metric)         f   = (1/S - 1/p) / (1 - 1/p)      (undefined for p = 1)

Bonus - isoefficiency: estimates the problem size n needed to keep E >= 0.6
as p doubles (see isoefficiency()).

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
TARGET_EFFICIENCY = 0.6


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
# Bonus: isoefficiency - problem size needed for E >= 0.6 as p doubles
# --------------------------------------------------------------------------
def isoefficiency(df: pd.DataFrame, target: float = TARGET_EFFICIENCY,
                  extrapolate_to: int | None = None) -> pd.DataFrame:
    """Estimate n_min(p) such that E(n, p) >= target.

    Model (fitted by least squares on the measurements):
        T_S(n)    = c * n                     useful work, linear in n
        T_o(n, p) = alpha_p + beta_p * n      fixed + size-dependent overhead
    Since E = T_S / (T_S + T_o),
        E >= target  <=>  T_S >= K * T_o,   K = target / (1 - target)  (= 1.5)
                     <=>  n >= K * alpha_p / (c - K * beta_p)          if c > K * beta_p
    If c <= K * beta_p the overhead grows as fast as the work itself and no
    problem size reaches the target at that p. As n -> infinity the
    efficiency tends to E_max(p) = c / (c + beta_p).

    Two estimates are reported:
      n_min        full model (this machine, includes beta_p)
      n_min_fixed  fixed overhead only (beta_p = 0): n >= K * alpha_p / c,
                   the classic isoefficiency W = K * T_o for ideal cores whose
                   per-sample speed does not drop as p grows.
    alpha_p and beta_p are also fitted linearly in p so the next doubling of p
    (beyond the measured range) can be extrapolated.
    """
    k = target / (1.0 - target)
    ts = df.groupby("n")["T_S"].first()
    c = float(np.sum(ts.index * ts.values) / np.sum(ts.index.values.astype(float) ** 2))

    rows = []
    for p, g in df[df.p > 1].groupby("p"):
        beta, alpha = np.polyfit(g.n.astype(float), g.overhead, 1)
        rows.append({"p": int(p), "alpha": alpha, "beta": beta, "extrapolated": False})
    fit = pd.DataFrame(rows)

    if extrapolate_to and len(fit) >= 2 and extrapolate_to > fit.p.max():
        a1, a0 = np.polyfit(fit.p, fit.alpha, 1)
        b1, b0 = np.polyfit(fit.p, fit.beta, 1)
        p_new = int(extrapolate_to)
        fit = pd.concat([fit, pd.DataFrame([{"p": p_new, "alpha": a0 + a1 * p_new,
                                             "beta": b0 + b1 * p_new, "extrapolated": True}])],
                        ignore_index=True)

    def n_min(alpha, beta):
        denom = c - k * beta
        if denom <= 0:
            return math.inf
        return max(k * max(alpha, 0.0) / denom, 0.0)

    fit["n_min"] = [n_min(a, b) for a, b in zip(fit.alpha, fit.beta)]
    fit["n_min_fixed"] = [k * max(a, 0.0) / c for a in fit.alpha]
    fit["e_max"] = [c / (c + b) if c + b > 0 else math.nan for b in fit.beta]
    fit["c"] = c
    return fit


def format_isoefficiency(fit: pd.DataFrame, target: float = TARGET_EFFICIENCY,
                         measured_max_n: int | None = None) -> str:
    k = target / (1.0 - target)
    c = fit.c.iloc[0]
    lines = [f"Bonus - isoefficiency: problem size n needed to keep E >= {target:.2f} as p doubles",
             f"  Fitted model: T_S = c*n (c = {c:.3e} s/sample),  T_o(n,p) = alpha_p + beta_p*n",
             f"  E = T_S/(T_S + T_o) >= {target:.2f}  <=>  T_S >= {k:.2f}*T_o",
             f"    A) this machine (full model):     n >= {k:.2f}*alpha_p / (c - {k:.2f}*beta_p)",
             f"    B) fixed overhead only (beta = 0): n >= {k:.2f}*alpha_p / c   (classic W = K*T_o)",
             f"  E_max = c/(c + beta_p) is the efficiency limit as n -> infinity at that p.",
             f"  {'p':>4} {'alpha_p (s)':>12} {'beta_p (s/smpl)':>16} {'E_max':>6} "
             f"{'A: n_min':>14} {'B: n_min':>14} {'B growth':>9}"]
    prev = None
    for r in fit.itertuples(index=False):
        a_txt = "unreachable" if math.isinf(r.n_min) else f"{r.n_min:,.0f}"
        growth = f"x{r.n_min_fixed / prev:.2f}" if prev else "-"
        tag = "  (extrapolated)" if r.extrapolated else ""
        lines.append(f"  {r.p:>4} {r.alpha:>12.4f} {r.beta:>16.3e} {r.e_max:>6.2f} "
                     f"{a_txt:>14} {r.n_min_fixed:>14,.0f} {growth:>9}{tag}")
        prev = r.n_min_fixed if r.n_min_fixed > 0 else None
    if measured_max_n:
        lines.append(f"  (largest measured n = {measured_max_n:,}; larger n_min values are extrapolations)")
    lines.append(f"  'unreachable': c <= {k:.2f}*beta_p, i.e. E_max < {target:.2f} - the overhead grows as fast "
                 "as the useful work, so no n reaches the target at that p on this machine.")
    return "\n".join(lines)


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

    print()
    fit = isoefficiency(df, extrapolate_to=2 * int(df.p.max()))
    print(format_isoefficiency(fit, measured_max_n=int(df.n.max())))
    return df


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*(Path(a) for a in args[:2]))
