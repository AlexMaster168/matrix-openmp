"""Повний експеримент: послідовна версія, OpenMP, MPI -> графіки + звіт.

Запуск:  python run_all.py
         python run_all.py --sizes 256 512 1024 1536 --procs 1 2 4 8 --threads 1 2 4 8 16
Результати: results/*.json, results/*.png, results/report.md
"""
import argparse
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import omp_matmul  # noqa: E402
from kernels import warmup  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def run_mpi(p, sizes, repeats):
    out = os.path.join(OUT, f"mpi_p{p}.json")
    cmd = ["mpiexec", "-n", str(p), sys.executable,
           os.path.join(HERE, "mpi_matmul.py"),
           "--sizes", *map(str, sizes), "--repeats", str(repeats), "--out", out]
    env = dict(os.environ, NUMBA_NUM_THREADS="1")  # MPI-процеси однопотокові
    subprocess.run(cmd, check=True, cwd=HERE, env=env)
    with open(out, encoding="utf-8") as f:
        return json.load(f)["runs"]


def plot_speedup(omp, mpi, sizes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, data, title in ((axes[0], omp, "OpenMP (потоки)"),
                            (axes[1], mpi, "MPI (процеси)")):
        pmax = max(r["p"] for r in data)
        ax.plot([1, pmax], [1, pmax], "k--", lw=1, label="ідеальне")
        for n in sizes:
            rs = sorted((r for r in data if r["n"] == n), key=lambda r: r["p"])
            ax.plot([r["p"] for r in rs], [r["speedup"] for r in rs], "o-",
                    label=f"N={n}")
        ax.set_title(f"Прискорення: {title}")
        ax.set_xlabel("p")
        ax.grid(alpha=.3)
        ax.legend()
    axes[0].set_ylabel("S = T1 / Tp")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "speedup.png"), dpi=130)
    plt.close(fig)


def plot_overhead_share(omp, mpi, sizes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, data, title in ((axes[0], omp, "OpenMP"), (axes[1], mpi, "MPI")):
        for n in sizes:
            rs = sorted((r for r in data if r["n"] == n and r["p"] > 1),
                        key=lambda r: r["p"])
            ax.plot([r["p"] for r in rs], [r["overhead_pct"] for r in rs], "o-",
                    label=f"N={n}")
        ax.set_title(f"Частка накладних витрат у Tp: {title}")
        ax.set_xlabel("p")
        ax.grid(alpha=.3)
        ax.legend()
    axes[0].set_ylabel("(Tp - T1/p) / Tp, %")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "overhead_share.png"), dpi=130)
    plt.close(fig)


def plot_mpi_breakdown(mpi, sizes):
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 4.5))
    if len(sizes) == 1:
        axes = [axes]
    parts = [("scatter_A", "Scatterv A"), ("bcast_B", "Bcast B"),
             ("ideal_compute", "ідеальні обчислення T1/p"),
             ("contention", "конкуренція за пам'ять"),
             ("imbalance", "дисбаланс"), ("gather_C", "Gatherv C")]
    for ax, n in zip(axes, sizes):
        rs = sorted((r for r in mpi if r["n"] == n), key=lambda r: r["p"])
        xs = [str(r["p"]) for r in rs]
        bottom = [0.0] * len(rs)
        for key, label in parts:
            # від'ємні значення (шум вимірювань) у стеку не малюємо
            vals = [max(r[key], 0.0) * 1e3 for r in rs]
            ax.bar(xs, vals, bottom=bottom, label=label)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_title(f"MPI, N={n}")
        ax.set_xlabel("процеси")
        ax.set_ylabel("час, мс")
        ax.grid(alpha=.3, axis="y")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mpi_breakdown.png"), dpi=130)
    plt.close(fig)


def plot_efficiency(omp, mpi, sizes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, data, title in ((axes[0], omp, "OpenMP"), (axes[1], mpi, "MPI")):
        for n in sizes:
            rs = sorted((r for r in data if r["n"] == n), key=lambda r: r["p"])
            ax.plot([r["p"] for r in rs], [r["efficiency"] for r in rs], "o-",
                    label=f"N={n}")
        ax.axhline(1, color="k", ls="--", lw=1)
        ax.set_title(f"Ефективність: {title}")
        ax.set_xlabel("p")
        ax.grid(alpha=.3)
        ax.legend()
    axes[0].set_ylabel("E = S / p")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "efficiency.png"), dpi=130)
    plt.close(fig)


def plot_omp_vs_mpi(omp, mpi, sizes):
    common = sorted({r["p"] for r in omp} & {r["p"] for r in mpi})
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 4.2))
    if len(sizes) == 1:
        axes = [axes]
    w = 0.38
    for ax, n in zip(axes, sizes):
        o = {r["p"]: r["t_par"] for r in omp if r["n"] == n}
        m = {r["p"]: r["total"] for r in mpi if r["n"] == n}
        xs = range(len(common))
        ax.bar([x - w / 2 for x in xs], [o[p] for p in common], w,
               label="OpenMP")
        ax.bar([x + w / 2 for x in xs], [m[p] for p in common], w, label="MPI")
        ax.set_xticks(list(xs), [str(p) for p in common])
        ax.set_title(f"Час виконання, N={n}")
        ax.set_xlabel("p")
        ax.set_ylabel("Tp, с")
        ax.grid(alpha=.3, axis="y")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "omp_vs_mpi.png"), dpi=130)
    plt.close(fig)


def write_report(omp_res, mpi, sizes):
    L = ["# Паралельне множення матриць: MPI vs OpenMP (Python)", "",
         f"OpenMP: numba prange, шар потоків `{omp_res['layer']}`, "
         f"макс. потоків {omp_res['max_threads']}. MPI: mpi4py.", "",
         "Накладні витрати: `T_ov = Tp - T1/p`, де T1 - час послідовного ядра,",
         "виміряний парно (почергово) з кожною паралельною конфігурацією.", ""]

    L += ["", "## OpenMP", "",
          "| N | p | T1, с | Tp, с | S | E | T_ov, мс | T_ov, % | fork/join, мкс | OK |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in omp_res["runs"]:
        L.append(f"| {r['n']} | {r['p']} | {r['t_seq']:.4f} | {r['t_par']:.4f} | {r['speedup']:.2f} | "
                 f"{r['efficiency']:.2f} | {r['overhead']*1e3:.2f} | "
                 f"{r['overhead_pct']:.1f} | {r['forkjoin']*1e6:.1f} | "
                 f"{'✓' if r['correct'] else '✗'} |")

    L += ["", "## MPI", "",
          "| N | p | T1, с | Tp, с | S | E | Scatterv A, мс | Bcast B, мс | Gatherv C, мс "
          "| конкуренція за пам'ять, мс | дисбаланс, мс | T_ov, мс | T_ov, % | OK |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in mpi:
        L.append(f"| {r['n']} | {r['p']} | {r['t_seq']:.4f} | {r['total']:.4f} | {r['speedup']:.2f} | "
                 f"{r['efficiency']:.2f} | {r['scatter_A']*1e3:.2f} | "
                 f"{r['bcast_B']*1e3:.2f} | {r['gather_C']*1e3:.2f} | "
                 f"{r['contention']*1e3:.2f} | "
                 f"{r['imbalance']*1e3:.2f} | {r['overhead']*1e3:.2f} | "
                 f"{r['overhead_pct']:.1f} | {'✓' if r['correct'] else '✗'} |")

    L += ["", "## Графіки", "", "![](speedup.png)", "", "![](efficiency.png)",
          "", "![](omp_vs_mpi.png)", "", "![](overhead_share.png)",
          "", "![](mpi_breakdown.png)", ""]
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    warmup()  # компіляція + кеш numba, щоб MPI-процеси не компілювали паралельно
    print("== OpenMP ==")
    omp_res = omp_matmul.run(args.sizes, args.threads, args.repeats)

    print("== MPI ==")
    mpi = []
    for p in args.procs:
        for r in run_mpi(p, args.sizes, args.repeats):
            t1 = r["t_seq"]  # парний замір на rank 0
            r["speedup"] = t1 / r["total"]
            r["efficiency"] = r["speedup"] / p
            r["overhead"] = r["total"] - t1 / p
            r["overhead_pct"] = r["overhead"] / r["total"] * 100
            # обчислення понад ідеальні T1/p: кожен процес тримає власну копію B,
            # копії конкурують за кеш L3 і пропускну здатність пам'яті
            r["ideal_compute"] = t1 / p
            r["contention"] = r["compute_mean"] - t1 / p
            mpi.append(r)

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"omp": omp_res, "mpi": mpi}, f, indent=2)
    plot_speedup(omp_res["runs"], mpi, args.sizes)
    plot_overhead_share(omp_res["runs"], mpi, args.sizes)
    plot_mpi_breakdown(mpi, args.sizes)
    plot_efficiency(omp_res["runs"], mpi, args.sizes)
    plot_omp_vs_mpi(omp_res["runs"], mpi, args.sizes)
    write_report(omp_res, mpi, args.sizes)
    print(f"Готово: {OUT}")


if __name__ == "__main__":
    main()
